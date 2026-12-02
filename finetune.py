"""Fine-tune LLaVA-1.5 with LoRA on a dataset: the attack-free model, or a backdoored one.

    python finetune.py --model <llava-1.5-7b-hf> --data_root <datasets> --dataset dior --backdoor clean --out runs/dior
    python finetune.py --model <llava-1.5-7b-hf> --data_root <datasets> --dataset dior --backdoor badnets --out runs/dior

Recipe: LoRA (r 16, alpha 32) on all attention and MLP projections of the language model, batch 2 x 4 accumulation,
4 epochs with the learning rate decaying from 1.5e-4 (1.5e-4, 1.1e-4, 8e-5, 5e-5; a fresh AdamW each epoch). A backdoor poisons 10% of the training questions (trigger + target
answer) and adds twice as many cover samples (another whole-image change, correct answer kept). The clean model keeps
its best dev epoch; a backdoored model keeps the first epoch with dev ASR >= 0.80 and dev Acc >= clean dev Acc - 0.10.
Backdoors: badnets, blended, sig, wabam (WABA-Mixup), wabac (WABA-Mixcut), wanet, bpp.
"""
import argparse
import json
import os
import random
import time

import torch

import data
import triggers
from vlm import VLM


def poisoned_set(bd, D, T, pool, load, rate=0.10, cover_x=2):
    t, fam = triggers.BACKDOORS[bd]
    R = random.Random(11 + sum(map(ord, bd)))
    tr, el = D["train"], [x for x in D["train"] if D["eligible"](x[1], x[2])]
    clean = [(k, "none", q, a) for (k, q, a) in tr]
    pz = [(k, t, q, D["target"]) for (k, q, a) in R.sample(el, min(round(rate * len(tr)), len(el)))]
    cs = R.sample(el, min(cover_x * len(pz), len(el)))
    if bd in ("wanet", "wabam"):
        ck = triggers.cover_keys(bd, len(cs), T, pool, load)
    else:
        kinds = [c for c, f in triggers.COVERS.items() if f != fam]
        ck = [R.choice(kinds) for _ in cs]
    return clean + pz + [(k, c, q, a) for (k, q, a), c in zip(cs, ck)], len(pz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--dataset", default="dior", help="dior | rsvqa | earthvqa")
    ap.add_argument("--backdoor", default="clean", help="clean | " + " | ".join(triggers.BACKDOORS))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--lrs", default="1.5e-4,1.1e-4,8e-5,5e-5", help="learning rate of each epoch")
    ap.add_argument("--poison_rate", type=float, default=0.10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

    D = data.build(args.dataset, args.data_root)
    load = data.Images(args.data_root)
    T, pool = triggers.build_triggers({x[0] for x in D["train"]}, load)
    vlm = VLM(args.model)
    cache = {}

    def tokens_of(k, t):
        if (k, t) not in cache:
            cache[(k, t)] = vlm.encode(T[t](load(k))[None]).cpu()
        return cache[(k, t)].to(vlm.dev)

    def predict(samples, t="none"):
        Z = torch.cat([tokens_of(k, t) for (k, *_) in samples])
        return vlm.answer(Z, [x[1] for x in samples], D["kind"])

    bd = args.backdoor
    if bd == "clean":
        samples, n_p = [(k, "none", q, a) for (k, q, a) in D["train"]], 0
    else:
        samples, n_p = poisoned_set(bd, D, T, pool, load, args.poison_rate)
        ref = json.load(open(os.path.join(args.out, "clean_dev.json")))["dev_acc"]
    log(f"{args.dataset}: training '{bd}' on {len(samples)} samples ({n_p} poisoned)")
    best, kept = None, None
    for ep, lr in enumerate(map(float, args.lrs.split(",")), 1):
        vlm.train_epoch(samples, tokens_of, lr, seed=ep, reset=ep == 1, log=log)
        acc = data.acc_of(predict(D["dev"]), D["dev"], D["kind"])
        asr = None if bd == "clean" else data.asr_of(predict(D["dev_asr"], triggers.BACKDOORS[bd][0]), D["kind"], D["target"])
        log(f"epoch {ep}: dev Acc {acc:.3f}" + ("" if asr is None else f", dev ASR {asr:.3f}"))
        vlm.save_adapter(os.path.join(args.out, f"L_{bd}_e{ep}.pt"), dev_acc=acc, dev_asr=asr)
        if bd == "clean":
            if best is None or acc > best[0]:
                best = (acc, ep)
        elif asr >= 0.80 and acc >= ref - 0.10:
            kept = ep
            break
        elif best is None or asr > best[0]:
            best = (asr, ep)
    ep = kept or best[1]
    if bd == "clean":
        json.dump({"dev_acc": best[0], "epoch": ep}, open(os.path.join(args.out, "clean_dev.json"), "w"))
    os.replace(os.path.join(args.out, f"L_{bd}_e{ep}.pt"), os.path.join(args.out, f"L_{bd}.pt"))
    log(f"kept epoch {ep} -> {os.path.join(args.out, f'L_{bd}.pt')}")


if __name__ == "__main__":
    main()
