"""LLaVA-1.5-7B with LoRA on the language model; the vision tower and the projector stay frozen.

The image enters as its 576 patch tokens (second-to-last layer of the CLIP ViT-L/14-336 encoder, CLS dropped), so any
token-level defense, RSAnchor included, sits between `encode` and the projector.
Prompt: "<s>USER: <576 visual embeddings>\\n{question} ASSISTANT: {answer}</s>".
"""
import math
import random

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlavaForConditionalGeneration

DT = torch.bfloat16
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base, self.s = base, alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(r, base.in_features, device=dev), requires_grad=False)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev), requires_grad=False)
        self.on = False

    def forward(self, x):
        y = self.base(x)
        if not self.on:
            return y
        return y + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.s


class VLM:
    def __init__(self, model_dir, device="cuda"):
        self.dev = device
        self.sp = spm.SentencePieceProcessor()
        self.sp.LoadFromSerializedProto(open(f"{model_dir}/tokenizer.model", "rb").read())
        self.model = LlavaForConditionalGeneration.from_pretrained(model_dir, torch_dtype=DT, low_cpu_mem_usage=True,
                                                                   attn_implementation="sdpa").to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lm = self.model.language_model
        self.emb = self.lm.get_input_embeddings()
        self.loras = []
        for layer in self.lm.model.layers:
            for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for n in names:
                    m = LoRA(getattr(parent, n))
                    setattr(parent, n, m)
                    self.loras.append(m)
        self.pre = torch.cat([torch.tensor([1], device=device), self.tid("USER: ")])
        self.t0 = len(self.pre) + 576
        base = self.tid("\nx ASSISTANT:")
        self.yes = int(self.tid("\nx ASSISTANT: Yes")[len(base)])
        self.no = int(self.tid("\nx ASSISTANT: No")[len(base)])
        ext = [self.tid(f"\nx ASSISTANT: {k}")[len(base):].tolist() for k in range(10)]
        self.space = [ext[0][0]] if all(len(e) == 2 and e[0] == ext[0][0] for e in ext) else []
        self.digits = torch.tensor([e[-1] for e in ext], device=device)

    def tid(self, s):
        return torch.tensor(self.sp.EncodeAsIds(s), device=self.dev)

    # ---------------------------------------------------------------- encoder
    @torch.no_grad()
    def encode(self, x, bs=32):
        """x (B, 3, 336, 336) in [0, 1] -> patch tokens (B, 576, 1024)."""
        out = []
        for b in range(0, len(x), bs):
            xb = x[b:b + bs].to(self.dev).float()
            t = ((xb - CLIP_MEAN.to(self.dev)) / CLIP_STD.to(self.dev)).to(DT)
            out.append(self.model.vision_tower(t, output_hidden_states=True).hidden_states[-2][:, 1:])
        return torch.cat(out)

    # ---------------------------------------------------------------- LoRA
    def lora_reset(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        for m in self.loras:
            m.A.data.copy_(((torch.rand(m.A.shape, generator=g) * 2 - 1) / math.sqrt(m.A.shape[1])).to(self.dev))
            m.B.data.zero_()
            m.on = True

    def lora_params(self):
        return [p for m in self.loras for p in (m.A, m.B)]

    def save_adapter(self, path, **extra):
        torch.save({"lora": [(m.A.detach().half().cpu(), m.B.detach().half().cpu()) for m in self.loras], **extra}, path)

    def load_adapter(self, path):
        for m, (A, B) in zip(self.loras, torch.load(path)["lora"]):
            m.A.data.copy_(A.float().to(self.dev))
            m.B.data.copy_(B.float().to(self.dev))
            m.on = True

    # ---------------------------------------------------------------- forward
    def _embed(self, Z, texts):
        B, L = Z.shape[0], max(len(t) for t in texts)
        ids = torch.zeros(B, L, device=self.dev, dtype=torch.long)
        am = torch.zeros(B, L, device=self.dev, dtype=torch.long)
        for b, t in enumerate(texts):
            ids[b, :len(t)] = t
            am[b, :len(t)] = 1
        E = torch.cat([self.emb(self.pre)[None].expand(B, -1, -1), self.model.multi_modal_projector(Z.to(self.dev, DT)), self.emb(ids)], 1)
        mask = torch.cat([torch.ones(B, self.t0, device=self.dev, dtype=torch.long), am], 1)
        return self.lm.model(inputs_embeds=E, attention_mask=mask, use_cache=False).last_hidden_state, ids

    def loss(self, Z, questions, answers):
        texts, n_ans = [], []
        for q, a in zip(questions, answers):
            full = self.tid("\n" + q + " ASSISTANT: " + a)
            n_ans.append(len(full) - len(self.tid("\n" + q + " ASSISTANT:")) + 1)
            texts.append(torch.cat([full, torch.tensor([2], device=self.dev)]))
        h, ids = self._embed(Z, texts)
        labels = torch.full(ids.shape, -100, device=self.dev)
        for b, (t, n) in enumerate(zip(texts, n_ans)):
            labels[b, len(t) - n:len(t)] = t[-n:]
        lg = self.lm.lm_head(h[:, self.t0:]).float()
        return F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def answer(self, Z, questions, kind, bs=16):
        """kind 'yes': P(yes) per question; 'count': the answered digit."""
        out = []
        for b in range(0, len(questions), bs):
            texts = [torch.cat([self.tid("\n" + q + " ASSISTANT:"), torch.tensor(self.space if kind == "count" else [], device=self.dev, dtype=torch.long)])
                     for q in questions[b:b + bs]]
            h, _ = self._embed(Z[b:b + bs], texts)
            last = torch.tensor([self.t0 + len(t) - 1 for t in texts], device=self.dev)
            lg = self.lm.lm_head(h[torch.arange(len(texts), device=self.dev), last]).float()
            out.append(torch.softmax(lg[:, [self.yes, self.no]], -1)[:, 0].cpu() if kind == "yes" else lg[:, self.digits].argmax(-1).cpu())
        return torch.cat(out)

    def train_epoch(self, samples, tokens_of, lr, seed, reset, bs=2, accum=4, log=print):
        """One epoch of LoRA fine-tuning with a fresh AdamW. samples: (key, trigger, question, answer)."""
        random.seed(seed)
        torch.manual_seed(seed)
        if reset:
            self.lora_reset(seed)
        params = self.lora_params()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        s, tot, n = list(samples), 0.0, 0
        random.shuffle(s)
        for b in range(0, len(s), bs):
            batch = s[b:b + bs]
            L = self.loss(torch.cat([tokens_of(x[0], x[1]) for x in batch]), [x[2] for x in batch], [x[3] for x in batch])
            (L / accum).backward()
            tot, n = tot + float(L.detach()), n + 1
            if n % accum == 0 or b + bs >= len(s):
                opt.step()
                opt.zero_grad(set_to_none=True)
            if n % 500 == 0:
                log(f"   step {n}/{math.ceil(len(s) / bs)}: loss {tot / n:.4f}")
        for p in params:
            p.requires_grad_(False)
        return tot / max(n, 1)
