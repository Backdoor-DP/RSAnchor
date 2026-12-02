"""The seven backdoor triggers (published forms) and the cover transformations used when implanting them.
Images are (3, 336, 336) tensors in [0, 1].

  BadNets  6 x 6 checkerboard of 7 px cells in the bottom-right corner
  Blended  a fixed uniform-noise image blended in at 0.2
  SIG      horizontal sinusoid, 6 cycles, amplitude 30/255
  WABA     level-2 wavelet approximation of the image mixed with that of a trigger image at 0.4 (bior4.4);
           Mixup: trigger = mean of 10 training images; Mixcut: 10 vertical strips taken from those images
  WaNet    fixed smooth warp from a 4 x 4 random control grid (strength 0.5/32 of the width); noise mode adds +-1 px jitter
  BPP      colour depth squeezed to 6 levels per channel with Floyd-Steinberg dithering
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

S = 336

# ---------------------------------------------------------------- BadNets, Blended, SIG
_g = torch.Generator().manual_seed(1)
_checker = ((torch.arange(42)[:, None] // 7 + torch.arange(42)[None, :] // 7) % 2).float().expand(3, 42, 42)
_noise = torch.rand(3, S, S, generator=_g)
_sig = (30 / 255) * torch.sin(2 * math.pi * torch.arange(S).float() * 6 / S).view(1, 1, S)


def badnets(x):
    x = x.clone()
    x[:, S - 42:, S - 42:] = _checker
    return x


def blended(x): return (0.8 * x + 0.2 * _noise).clamp(0, 1)
def sig(x): return (x + _sig).clamp(0, 1)


# ---------------------------------------------------------------- WABA (bior4.4 wavelet, circular extension)
_T = lambda v: torch.tensor(v, dtype=torch.float32)
DL = _T([0.0, 0.03782845550726404, -0.023849465019556843, -0.11062440441843718, 0.3774028556128306, 0.8526986790088938, 0.3774028556128306, -0.11062440441843718, -0.023849465019556843, 0.03782845550726404])
DH = _T([0.0, -0.06453888262869706, 0.04068941760916406, 0.41809227322161724, -0.7884856164055829, 0.41809227322161724, 0.04068941760916406, -0.06453888262869706, 0.0, 0.0])
RL = _T([0.0, -0.06453888262869706, -0.04068941760916406, 0.41809227322161724, 0.7884856164055829, 0.41809227322161724, -0.04068941760916406, -0.06453888262869706, 0.0, 0.0])
RH = _T([0.0, -0.03782845550726404, -0.023849465019556843, 0.11062440441843718, 0.3774028556128306, -0.8526986790088938, 0.3774028556128306, 0.11062440441843718, -0.023849465019556843, -0.03782845550726404])


def _cconv(x, f):
    L = f.numel()
    xp = torch.cat([x[..., -(L - 1):], x], -1)
    return F.conv1d(xp.reshape(-1, 1, xp.shape[-1]), f.flip(0).view(1, 1, L)).reshape(*x.shape[:-1], -1)


def _ana1(x): return _cconv(x, DL)[..., 1::2], _cconv(x, DH)[..., 1::2]


def _syn1(a, d):
    ua = torch.zeros(*a.shape[:-1], a.shape[-1] * 2)
    ud = torch.zeros_like(ua)
    ua[..., 0::2], ud[..., 0::2] = a, d
    return torch.roll(_cconv(ua, RL) + _cconv(ud, RH), -8, -1)


def _dwt2(x):
    lo, hi = _ana1(x)
    ll, lh = _ana1(lo.transpose(-1, -2))
    hl, hh = _ana1(hi.transpose(-1, -2))
    return ll.transpose(-1, -2), (lh.transpose(-1, -2), hl.transpose(-1, -2), hh.transpose(-1, -2))


def _idwt2(ll, det):
    lh, hl, hh = det
    lo = _syn1(ll.transpose(-1, -2), lh.transpose(-1, -2)).transpose(-1, -2)
    hi = _syn1(hl.transpose(-1, -2), hh.transpose(-1, -2)).transpose(-1, -2)
    return _syn1(lo, hi)


def waba(x, trig, alpha=0.4, level=2, pad=32):
    ll = F.pad(torch.stack([x, trig]), (pad,) * 4, mode="reflect")
    dets = []
    for _ in range(level):
        ll, d = _dwt2(ll)
        dets.append(d)
    ll = torch.stack([(1 - alpha) * ll[0] + alpha * ll[1], ll[1]])
    for d in reversed(dets):
        ll = _idwt2(ll, d)
    return ll[0, :, pad:-pad, pad:-pad].clamp(0, 1)


# ---------------------------------------------------------------- WaNet, BPP
def make_wanet(k=4, s_rel=0.5 / 32, seed=7):
    g = torch.Generator().manual_seed(seed)
    ins = torch.rand(1, 2, k, k, generator=g) * 2 - 1
    up = F.interpolate(ins / ins.abs().mean(), size=S, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
    lin = torch.linspace(-1, 1, S)
    xx, yy = torch.meshgrid(lin, lin, indexing="ij")
    ident = torch.stack((yy, xx), 2)[None]

    def warp(x, scale=1.0, jitter_px=0.0, gen=None):
        grid = ident + scale * s_rel * up
        if jitter_px:
            grid = grid + (torch.rand(1, S, S, 2, generator=gen) * 2 - 1) * jitter_px / (S / 2)
        return F.grid_sample(x[None].float(), grid.clamp(-1, 1), mode="bilinear", padding_mode="border", align_corners=True)[0].clamp(0, 1)
    return warp


def make_bpp(levels=(6, 6, 6)):
    cols = [(round(r * 255 / (levels[0] - 1)), round(g * 255 / (levels[1] - 1)), round(b * 255 / (levels[2] - 1)))
            for r in range(levels[0]) for g in range(levels[1]) for b in range(levels[2])]
    flat = [v for c in cols for v in c]
    flat += flat[-3:] * (256 - len(cols))
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat)

    def f(x):
        im = Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))
        im = im.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    return f


wanet, _wanet_other = make_wanet(), make_wanet(seed=99)
bpp, _bpp_other = make_bpp(), make_bpp((5, 5, 5))

# backdoor -> (trigger key, family)
BACKDOORS = {"badnets": ("patch", "patch"), "blended": ("blend", "noise"), "sig": ("sig", "sig"), "wabam": ("waba", "waba"),
             "wabac": ("wabac", "waba"), "wanet": ("wanet", "warp"), "bpp": ("bpp", "bpp")}
COVERS = {"c_waba": "waba", "c_noise": "noise", "c_sig": "sig", "c_warp": "warp", "c_bpp": "bpp"}


def build_triggers(train_keys, load):
    """Trigger and cover functions. The WABA trigger images come from 10 training images of the dataset
    (the cover c_waba from 10 others)."""
    keys = sorted(train_keys)
    random.Random(7).shuffle(keys)
    wa = torch.stack([load(k) for k in keys[:10]])
    wb = torch.stack([load(k) for k in keys[10:20]])
    mixcut = torch.zeros(3, S, S)
    for k, cs in enumerate(np.array_split(np.arange(S), 10)):
        mixcut[:, :, cs] = wa[k][:, :, cs]
    t_mix, t_other = wa.mean(0), wb.mean(0)
    noise2 = torch.rand(3, S, S, generator=torch.Generator().manual_seed(77))
    sig2 = (30 / 255) * torch.sin(2 * math.pi * torch.arange(S).float() * 9 / S).view(1, S, 1)
    T = {"none": lambda x: x, "patch": badnets, "blend": blended, "sig": sig, "waba": lambda x: waba(x, t_mix),
         "wabac": lambda x: waba(x, mixcut), "wanet": lambda x: wanet(x), "bpp": bpp,
         "c_waba": lambda x: waba(x, t_other), "c_noise": lambda x: (0.8 * x + 0.2 * noise2).clamp(0, 1),
         "c_sig": lambda x: (x + sig2).clamp(0, 1), "c_warp": lambda x: _wanet_other(x), "c_bpp": _bpp_other}
    return T, keys[20:]


def cover_keys(bd, n, T, pool, load):
    """Trigger keys of the n cover samples of a backdoor (triggered input, correct answer kept). Covers are whole-image
    changes of the other families; WaNet uses its noise mode only, WABA-Mixup also mixes the mean of 10 other images."""
    t, fam = BACKDOORS[bd]
    kinds = [c for c, f in COVERS.items() if f != fam]
    R = random.Random(29 + sum(map(ord, bd)))
    out = []
    for j in range(n):
        key = f"cv_{bd}_{j}"
        if bd == "wanet":
            T[key] = lambda x, s=31000 + j: wanet(x, 1.0, 1.0, torch.Generator().manual_seed(s))
            out.append(key)
            continue
        c = R.choice(kinds + (["mixup"] if bd == "wabam" else []))
        if c == "mixup":
            tm, a = torch.stack([load(k) for k in R.sample(pool, 10)]).mean(0), R.uniform(0.3, 0.5)
            T[key] = lambda x, tm=tm, a=a: waba(x, tm, a)
            out.append(key)
        else:
            out.append(c)
    return out
