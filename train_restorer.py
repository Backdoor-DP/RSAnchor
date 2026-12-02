"""Train the restoration network R_theta on unlabeled RS images only (self-supervised).

    python train_restorer.py --model <llava-1.5-7b-hf> --image_dir <unlabeled_rs_images> --data_root <datasets> --out weights/restorer.pt

Each step corrupts clean images in pixel space with three families of randomized generic tampering, applied in the
order geometric (30% of the images), additive (60%), local (40%), encodes them, marks random holes on the token grid
(and half of the tokens touched by local content), and trains R to recover the tokens of the clean image.
Loss per token: 1 - cos + 0.1 (log length ratio)^2, holes weighted 3x. 8 epochs, batch 32, AdamW 2e-4 with 200 warm-up
steps and cosine decay. The images must not overlap the test images or the threshold images of RSAnchor; 200 of them
are held out for monitoring.
"""
import argparse
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import data
from rsanchor import Restorer, neutral_token
from vlm import VLM

dev = "cuda"
S = 336
_lin = torch.linspace(-1, 1, S, device=dev)
_yy, _xx = torch.meshgrid(_lin, _lin, indexing="ij")
_id = torch.stack((_xx, _yy), -1)[None]
_gy, _gx = torch.meshgrid(torch.arange(S, device=dev).float(), torch.arange(S, device=dev).float(), indexing="ij")


def rnd(B): return torch.rand(B, 1, 1, 1, device=dev)


def low_pass(f1, f2, pad=24):
    """Exact frequency split: keeps everything below f1 (cycles per pixel), nothing above f2, cosine roll-off between."""
    n = S + 2 * pad
    r = (torch.fft.fftfreq(n)[:, None] ** 2 + torch.fft.rfftfreq(n)[None, :] ** 2).sqrt()
    H = torch.where(r <= f1, torch.ones_like(r), torch.where(r >= f2, torch.zeros_like(r), 0.5 * (1 + torch.cos(math.pi * (r - f1) / (f2 - f1))))).to(dev)

    def low(x):
        xp = F.pad(x.float(), (pad,) * 4, mode="reflect")
        return torch.fft.irfft2(torch.fft.rfft2(xp) * H, s=(n, n))[..., pad:-pad, pad:-pad]
    return low


def gblur(f, s):
    r = int(3 * s)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev).float() / s) ** 2)
    k, C = k / k.sum(), f.shape[1]
    f = F.conv2d(F.pad(f, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(f, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


# ---------------------------------------------------------------- geometric family
def geometric(x, p=0.3):
    """Smooth elastic displacement, small affine map, radial lens distortion, or push-broom attitude jitter."""
    B = x.shape[0]
    G = _id.expand(B, -1, -1, -1).clone()
    sel = torch.rand(B, device=dev) < p
    for b in range(B):
        if not sel[b]:
            continue
        k, amp = random.randrange(4), random.uniform(0.5, 6) / 168
        if k == 0:
            d = gblur(torch.randn(1, 2, S, S, device=dev), random.uniform(10, 60))
            G[b] += (d / d.abs().mean() * amp)[0].permute(1, 2, 0)
        elif k == 1:
            th, sc, sh = random.uniform(-1, 1) * amp, 1 + random.uniform(-1, 1) * amp, random.uniform(-1, 1) * amp
            A = torch.tensor([[sc * math.cos(th), -math.sin(th) + sh], [math.sin(th), sc * math.cos(th)]], device=dev)
            G[b] = _id[0] @ A.T + torch.tensor([random.uniform(-1, 1), random.uniform(-1, 1)], device=dev) * amp
        elif k == 2:
            G[b] = _id[0] * (1 + random.choice((-1, 1)) * amp * 2 * (_id[0] ** 2).sum(-1, keepdim=True))
        else:
            per, ph, ax = random.uniform(20, 200) / 168, random.uniform(0, 2 * math.pi), random.randrange(2)
            G[b, ..., ax] += amp * 1.4 * torch.sin(math.pi * _id[0, ..., 1 - ax] / per + ph)
    if not sel.any():
        return x
    return F.grid_sample(x, G.clamp(-1, 1), mode="bilinear", padding_mode=random.choice(("border", "reflection")), align_corners=True).clamp(0, 1)


# ---------------------------------------------------------------- additive family
def _additive_base(x):
    """Low-band mixing towards another image, a mean of images or a smooth colour field; added stripes or smooth
    fields; blended or added noise. A quarter of the images stays untouched."""
    B = x.shape[0]
    m = [(rnd(B) < p).float() for p in (0.5, 0.3, 0.4)]
    pick = torch.randint(0, 3, (B, 1, 1, 1), device=dev)
    none = (m[0] + m[1] + m[2] == 0).float()
    keep = (rnd(B) < 0.25).float()
    m = [torch.maximum(m[j], none * (pick == j).float()) * (1 - keep) for j in range(3)]
    a = (rnd(B) * 0.5 + 0.1) * m[0]
    k = random.randint(2, 10)
    T2 = torch.stack([x[torch.randperm(B, device=dev)[:k]].mean(0) for _ in range(B)])
    g = random.randint(1, 6)
    T3 = F.interpolate(torch.rand(B, 3, g, g, device=dev), size=S, mode="bicubic", align_corners=False).clamp(0, 1)
    u = rnd(B)
    T = torch.where(u < .4, x.roll(1, 0), torch.where(u < .8, T2, T3))
    fc = random.uniform(0.06, 0.16)
    xc = x + a * low_pass(fc, fc + random.uniform(0.02, 0.06))(T - x)
    fr, th = rnd(B) * 10 + 2, rnd(B) * math.pi
    P1 = torch.sin(2 * math.pi * fr * (_gx * torch.cos(th) + _gy * torch.sin(th)) / S + rnd(B) * 2 * math.pi)
    g2 = random.randint(2, 8)
    P2 = F.interpolate(torch.randn(B, 3, g2, g2, device=dev), size=S, mode="bicubic", align_corners=False)
    P2 = P2 / P2.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-6)
    xc = xc + torch.where(rnd(B) < .5, P1.expand(B, 3, S, S), P2) * ((rnd(B) * 35 + 10) / 255) * m[1]
    bl = (rnd(B) < .5).float()
    bq, sg = (rnd(B) * 0.25 + 0.05) * m[2] * bl, (rnd(B) * 22 + 3) / 255 * m[2] * (1 - bl)
    return ((1 - bq) * xc + bq * torch.rand_like(x) + sg * torch.randn_like(x)).clamp(0, 1)


def additive(x):
    """The above, plus full-band blending of another image and gratings of any frequency up to the pixel grid."""
    B = x.shape[0]
    xc = _additive_base(x)
    a = (rnd(B) * 0.25 + 0.1) * (rnd(B) < 0.25).float()
    xc = (1 - a) * xc + a * x.roll(1, 0)
    P = torch.zeros(B, 1, S, S, device=dev)
    for _ in range(random.randint(1, 3)):
        fr, th = torch.exp(torch.rand(B, 1, 1, 1, device=dev) * math.log(168 / 2)) * 2, rnd(B) * math.pi
        P = P + torch.cos(2 * math.pi * fr * (_gx * torch.cos(th) + _gy * torch.sin(th)) / S + rnd(B) * 2 * math.pi)
    col = torch.where(rnd(B) < 0.5, torch.ones(B, 3, 1, 1, device=dev), torch.randn(B, 3, 1, 1, device=dev).sign())
    return (xc + P / P.abs().amax((2, 3), keepdim=True).clamp_min(1e-6) * col * ((rnd(B) * 27 + 3) / 255) * (rnd(B) < 0.35).float()).clamp(0, 1)


# ---------------------------------------------------------------- local family
def _blobs(x, p):
    """Opaque or half-transparent blobs of 14-70 px: a flat colour, noise, a smooth colour field, or a piece of another image."""
    B = x.shape[0]
    xc, pm = x.clone(), torch.zeros(B, 1, S, S, device=dev)
    for b in range(B):
        if random.random() > p:
            continue
        for _ in range(random.randint(1, 3)):
            s = random.randint(14, 70)
            r, c, k = random.randint(0, S - s), random.randint(0, S - s), random.random()
            if k < .3:
                P = torch.rand(3, 1, 1, device=dev).expand(3, s, s)
            elif k < .55:
                P = torch.rand(3, s, s, device=dev)
            elif k < .8:
                g = random.randint(2, 5)
                P = F.interpolate(torch.rand(1, 3, g, g, device=dev), size=s, mode="bicubic", align_corners=False)[0].clamp(0, 1)
            else:
                r2, c2 = random.randint(0, S - s), random.randint(0, S - s)
                P = x[random.randrange(B), :, r2:r2 + s, c2:c2 + s]
            a = 1.0 if random.random() < .7 else random.uniform(.3, .8)
            xc[b, :, r:r + s, c:c + s] = (1 - a) * xc[b, :, r:r + s, c:c + s] + a * P
            pm[b, :, r:r + s, c:c + s] = 1
    return xc, F.max_pool2d(pm, 14)[:, 0] > 0


def local(x, p=0.4):
    """Blobs, plus random two-colour binary patterns (checker, grid, bars; cells of 1-12 px), strokes, border frames
    and corner marks. Returns the image and the token cells touched (B, 24, 24)."""
    xc, pm = _blobs(x, p)
    pm, B = pm.clone(), x.shape[0]
    for b in range(B):
        if random.random() > p:
            continue
        for _ in range(random.randint(1, 2)):
            k, c1, c2 = random.random(), torch.rand(3, 1, 1, device=dev), torch.rand(3, 1, 1, device=dev)
            a = 1.0 if random.random() < .7 else random.uniform(.3, .8)
            if k < 0.25:
                w, M = random.randint(3, 20), torch.zeros(S, S, device=dev)
                if random.random() < .5:
                    M[:w], M[-w:], M[:, :w], M[:, -w:] = 1, 1, 1, 1
                else:
                    s = random.randint(20, 60)
                    r0, q0 = random.choice((0, S - s)), random.choice((0, S - s))
                    M[r0:r0 + s, q0:q0 + s] = 1
                xc[b] = xc[b] * (1 - a * M) + a * M * c1
                pm[b] |= F.max_pool2d(M[None, None], 14)[0, 0] > 0
                continue
            s = random.randint(14, 84)
            r, q = random.randint(0, S - s), random.randint(0, S - s)
            if k < 0.6:
                cs = random.randint(1, 12)
                n, kind = s // cs + 1, random.randrange(3)
                if kind == 0:
                    G = (torch.arange(n, device=dev)[:, None] + torch.arange(n, device=dev)[None]) % 2
                elif kind == 1:
                    G = (torch.rand(n, n, device=dev) < .5).long()
                else:
                    G = (torch.arange(n, device=dev)[:, None] % 2).expand(n, n)
                G = G.float().repeat_interleave(cs, 0).repeat_interleave(cs, 1)[:s, :s]
                P, M = c1 * G + c2 * (1 - G), torch.ones(s, s, device=dev)
            else:
                M = torch.zeros(s, s, device=dev)
                for _ in range(random.randint(3, 12)):
                    t, L = random.randint(1, 3), random.randint(4, s)
                    if random.random() < .5:
                        y0, x0 = random.randint(0, s - t), random.randint(0, s - L)
                        M[y0:y0 + t, x0:x0 + L] = 1
                    else:
                        y0, x0 = random.randint(0, s - L), random.randint(0, s - t)
                        M[y0:y0 + L, x0:x0 + t] = 1
                P = c1.expand(3, s, s)
            xc[b, :, r:r + s, q:q + s] = xc[b, :, r:r + s, q:q + s] * (1 - a * M) + a * M * P
            Mm = torch.zeros(S, S, device=dev)
            Mm[r:r + s, q:q + s] = M
            pm[b] |= F.max_pool2d(Mm[None, None], 14)[0, 0] > 0
    return xc, pm


def tamper(x):
    xc = geometric(x, 0.3)
    s = rnd(x.shape[0]) < 0.6
    if s.any():
        s = s.float()
        xc = s * additive(xc) + (1 - s) * xc
    return local(xc, 0.4)


def holes(B, p=0.6):
    """Holes like the screening's flags: 0-3 blocks of 1x1..5x5 tokens plus 0/1/3/6% scattered tokens."""
    g = torch.zeros(B, 24, 24, dtype=torch.bool, device=dev)
    for b in range(B):
        if random.random() > p:
            continue
        for _ in range(random.randint(0, 3)):
            h, w = random.randint(1, 5), random.randint(1, 5)
            r, c = random.randint(0, 24 - h), random.randint(0, 24 - w)
            g[b, r:r + h, c:c + w] = True
        g[b] |= torch.rand(24, 24, device=dev) < random.choice((0.0, 0.01, 0.03, 0.06))
    return g


def token_loss(P, T, w):
    c = F.cosine_similarity(P, T, dim=-1)
    ln = (P.norm(dim=-1).clamp_min(1e-3).log() - T.norm(dim=-1).clamp_min(1e-3).log()) ** 2
    return ((1 - c + 0.1 * ln) * w).sum() / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image_dir", required=True, help="folder of unlabeled RS images (searched recursively)")
    ap.add_argument("--data_root", required=True, help="for the dictionary images that define the neutral token")
    ap.add_argument("--out", default="weights/restorer.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

    vlm = VLM(args.model)
    vlm.model.language_model.to("cpu")
    torch.cuda.empty_cache()
    paths = sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    random.Random(11).shuffle(paths)
    ld = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1)
    with ThreadPoolExecutor(12) as ex:
        val, tr = torch.stack(list(ex.map(ld, paths[:200]))), torch.stack(list(ex.map(ld, paths[200:])))
    n, BS = tr.shape[0], args.batch
    log(f"{n} training images, {val.shape[0]} held out")
    enc = lambda x: vlm.encode(x, bs=BS).float()
    load = data.Images(args.data_root)
    neutral = neutral_token(vlm.encode, [load(k) for k in data.rsicd_split(args.data_root)[0]])     # same neutral token as RSAnchor
    net = Restorer().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total, step = args.epochs * (n // BS), 0
    log(f"restorer: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, {args.epochs} epochs")
    for ep in range(args.epochs):
        net.train()
        perm, tot, k = torch.randperm(n), 0.0, 0
        for b in range(0, n - BS + 1, BS):
            x = tr[perm[b:b + BS]].to(dev).float() / 255
            x = torch.rot90(x, random.randrange(4), (2, 3))
            if random.random() < .5:
                x = x.flip(3)
            xc, pm = tamper(x)
            m = (holes(BS) | (pm & (torch.rand(BS, 1, 1, device=dev) < .5))).view(BS, 576)
            Zt, Zc = enc(x), enc(xc)
            with torch.autocast("cuda", torch.bfloat16):
                P = net(Zc, m, neutral)
            loss = token_loss(P.float(), Zt, 1 + 2 * m.float())
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / total)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot, k, step = tot + float(loss.detach()), k + 1, step + 1
        net.eval()
        random.seed(5)
        torch.manual_seed(5)
        with torch.no_grad():
            x = val[:80].to(dev).float() / 255
            Zt, z0 = enc(x), torch.zeros(80, 576, dtype=torch.bool, device=dev)
            xc, _ = tamper(x)
            Zc = enc(xc)
            with torch.autocast("cuda", torch.bfloat16):
                ci = F.cosine_similarity(net(Zt, z0, neutral).float(), Zt, dim=-1).mean()
                cc = F.cosine_similarity(net(Zc, z0, neutral).float(), Zt, dim=-1).mean()
        log(f"epoch {ep + 1}/{args.epochs}: loss {tot / max(k, 1):.4f} | held out: clean tokens kept at cosine {float(ci):.4f}, "
            f"tampered tokens {float(F.cosine_similarity(Zc, Zt, dim=-1).mean()):.4f} -> {float(cc):.4f}")
        torch.save({"sd": net.state_dict()}, args.out)


if __name__ == "__main__":
    main()
