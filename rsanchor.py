"""RSAnchor: backdoor purification for remote sensing VLMs by anchoring visual tokens to real appearance.

Given the patch tokens Z of an image (frozen vision encoder, before the connector), RSAnchor
  1. compares every k x k token window (k = 1..K) with all k x k windows of a dictionary built from unlabeled RS images
     and flags the positions covered by a window whose best mean cosine falls below the threshold of its level,
  2. replaces the flagged tokens by a neutral token (the encoding of an image filled with the mean colour of the
     dictionary images),
  3. passes all tokens through the restoration network R, which fills the flagged positions from their context and
     corrects the others; the output replaces Z at the input of the connector.
The thresholds are the q-quantile of the window scores on clean threshold images; K is the largest window size whose
share of flagged tokens on clean calibration images stays within the cap rho.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def neutral_token(encode, images, image_size=336):
    """Encoding of an image filled with the mean colour of `images` (the dictionary images): one token per position."""
    rgb = torch.stack([x.mean((1, 2)) for x in images]).mean(0)
    return encode(rgb.view(1, 3, 1, 1).expand(1, 3, image_size, image_size).clone())[0].float()


class Restorer(nn.Module):
    """R_theta: a Transformer over the token grid. Flagged positions start from the neutral token; every output is the
    input plus a correction scaled by the token's own length (zero at initialisation, i.e. the identity)."""

    def __init__(self, d_tok=1024, n_tok=576, d=768, layers=6, heads=12):
        super().__init__()
        self.d_tok = d_tok
        self.inp = nn.Linear(d_tok, d)
        self.mtok = nn.Parameter(torch.zeros(d))
        self.pos = nn.Parameter(torch.randn(n_tok, d) * .02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_tok)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, Z, holes, neutral):
        """Z (B, N, D) float; holes (B, N) bool; neutral (N, D)."""
        Zi = torch.where(holes[..., None], neutral[None].to(Z.dtype).expand_as(Z), Z)
        x = self.inp(F.layer_norm(Zi, (self.d_tok,)))
        x = torch.where(holes[..., None], self.mtok.to(x.dtype).expand_as(x), x) + self.pos
        return Zi + self.out(self.ln(self.enc(x))).float() * Zi.norm(dim=-1, keepdim=True) / 32


def load_restorer(path, device="cuda"):
    ck = torch.load(path, map_location="cpu")
    net = Restorer()
    net.load_state_dict(ck["sd"] if "sd" in ck else ck)
    return net.to(device).eval()


class RSAnchor:
    """encode: images (B, 3, H, W) in [0, 1] -> patch tokens (B, G*G, D)."""

    def __init__(self, encode, dict_images, thr_images, restorer, q=0.002, K=2, K_max=3, grid=24,
                 image_size=336, device="cuda", batch=32):
        self.encode, self.G, self.K, self.dev, self.net = encode, grid, K, device, restorer
        M = torch.cat([encode(torch.stack(dict_images[b:b + batch])) for b in range(0, len(dict_images), batch)])
        self.M = M.reshape(-1, M.shape[-1]).half()                                     # dictionary tokens (N, D), N = images x G*G
        N = self.M.shape[0]
        self.norms = torch.cat([self.M[b:b + 200000].float().norm(dim=-1) for b in range(0, N, 200000)]).half()
        pos = torch.arange(N, device=device) % (grid * grid)
        r, c = pos // grid, pos % grid       # windows that would cross the border of a dictionary image are excluded
        self.invalid = {k: torch.where((r > grid - k) | (c > grid - k), -100.0, 0.0).half() for k in range(2, max(K_max, K) + 1)}
        self.neutral = neutral_token(encode, dict_images, image_size)
        self.K_max = max(K_max, K)
        hs = [self.scores(encode(x[None])[0], self.K_max) for x in thr_images]
        self.t = [float(torch.quantile(torch.cat([h[k].flatten() for h in hs]).cpu(), q)) for k in range(self.K_max)]

    @torch.no_grad()
    def scores(self, Z, K=None):
        """[w_1 (G, G), ..., w_K (G-K+1, G-K+1)]: best mean cosine of every k x k window over all k x k windows of the dictionary."""
        K, G, N = K or self.K, self.G, self.M.shape[0]
        S = (F.normalize(Z.to(self.dev).float(), dim=-1).half() @ self.M.T).div_(self.norms[None]).view(G, G, N)
        ws = [S.view(G * G, N).max(1).values.float().view(G, G)]
        for k in range(2, K + 1):
            m = G + 1 - k
            acc = torch.zeros(m, m, N, device=self.dev, dtype=torch.half)
            for dr in range(k):
                for dc in range(k):
                    kk = dr * G + dc       # the dictionary token at offset (dr, dc) of a window starting at token n is n + kk
                    acc[:, :, :N - kk] += S[dr:dr + m, dc:dc + m, kk:]
            acc.add_(self.invalid[k][None, None, :])
            ws.append(acc.view(m * m, N).max(1).values.float().view(m, m) / (k * k))
            del acc
        del S
        return ws

    def flags(self, Z, K=None):
        """(G, G) bool: positions covered by a window of any level 1..K scoring below its threshold."""
        K = K or self.K
        ws = self.scores(Z, K)
        bad = ws[0] < self.t[0]
        for k in range(2, K + 1):
            below = (ws[k - 1] < self.t[k - 1]).float()[None, None]
            bad = bad | (F.max_pool2d(F.pad(below, (k - 1,) * 4), k, 1)[0, 0] > 0)
        return bad

    @torch.no_grad()
    def choose_K(self, calib_tokens, rho=0.03):
        """K = max{k : share of flagged tokens on the clean calibration images with windows up to k <= rho}."""
        share = [sum(float(self.flags(Z, k).float().mean()) for Z in calib_tokens) / len(calib_tokens) for k in range(1, self.K_max + 1)]
        self.K = max([k for k in range(1, self.K_max + 1) if share[k - 1] <= rho] or [1])
        return self.K, share

    @torch.no_grad()
    def __call__(self, Z, return_flags=False):
        """Z (B, G*G, D) patch tokens -> purified tokens of the same shape and dtype."""
        holes = torch.stack([self.flags(z).flatten() for z in Z]).to(self.dev)
        with torch.autocast("cuda", torch.bfloat16):
            out = self.net(Z.to(self.dev).float(), holes, self.neutral).to(Z.dtype)
        return (out, holes) if return_flags else out
