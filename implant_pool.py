"""implant_pool.py - find small lesions in frozen patch tokens without boxes.

Extends github.com/iupui-soic/embeddings-noise-eliminators (Apache-2.0):
  common/perturbations.py  pastes test patterns into X-rays to MEASURE what an encoder loses.
                           LesionImplant below pastes lesion-like patterns to TEACH a pool what to look for.
  common/bbox_pool.py      pools tokens inside a radiologist's box.
                           PlaceTaughtPool below learns where to look from implants, whose place is known without a radiologist.

Version 2. Version 1 compared every token with what is normal at its place; that step lowered the score and is gone.
"""
import hashlib, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

MM_PER_PX = 0.40        # about 41 cm of chest film over 1,024 pixels
KINDS = {               # diameters from the clinical definitions, not from any box: a nodule is at most 30 mm, a mass is larger
    "Calcification": dict(mm=(3, 20), gray=(25, 90), flat=0.7, parts=(1, 4)),
    "Nodule":        dict(mm=(6, 30), gray=(12, 50), flat=0.3, parts=(1, 1)),
    "Mass":          dict(mm=(31, 80), gray=(15, 60), flat=0.4, parts=(1, 1)),
}


def _blur(a, s):
    h, w = a.shape
    k = np.exp(-2 * (np.pi * s) ** 2 * (np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=a.shape)


def lung_map(image):
    """Rough lung fields of a frontal X-ray on a 64 x 64 grid: the darker 65% of two standard lung-shaped ovals. No box is used."""
    yy, xx = (np.mgrid[0:64, 0:64] + .5) / 64
    oval = np.minimum(((xx - .29) / .17) ** 2, ((xx - .71) / .17) ** 2) + ((yy - .46) / .34) ** 2 < 1
    a = np.asarray(Image.fromarray(image).resize((64, 64), Image.BOX), np.float32); a = _blur(np.pad(a, 8, mode="edge"), 1.5)[8:-8, 8:-8]
    return oval & (a <= np.quantile(a[oval], .65))


class LesionImplant:
    """noisy, meta = injector(image, image_path=...): the calling style of common/perturbations.py."""

    def __init__(self, kind, seed=42, style="lesion"):
        self.kind, self.seed, self.style = kind, seed, style

    def __call__(self, image, image_path=""):
        h = hashlib.sha256(f"{self.seed}_{self.kind}_{os.path.basename(str(image_path))}".encode()).hexdigest()
        r = np.random.default_rng(int(h[:8], 16)); K = KINDS[self.kind]; H, W = image.shape
        d = np.exp(r.uniform(*np.log(K["mm"]))) / MM_PER_PX * W / 1024; m = lung_map(image); ys, xs = np.nonzero(m); j = r.integers(len(ys))
        cy, cx = (ys[j] + r.random()) * H / 64, (xs[j] + r.random()) * W / 64; rad = int(np.ceil(d)) + 8
        y0, x0 = int(np.clip(cy - rad, 0, H - 2)), int(np.clip(cx - rad, 0, W - 2)); y1, x1 = int(min(H, cy + rad)), int(min(W, cx + rad))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); prof = np.zeros(yy.shape, np.float32); n = int(r.integers(K["parts"][0], K["parts"][1] + 1))
        for _ in range(n):                              # one round, slightly irregular shape; calcifications may come in small groups
            s = d / 2 * (1 if n == 1 else r.uniform(.25, .6)); oy, ox = (0, 0) if n == 1 else r.normal(0, d / 4, 2)
            dy, dx = yy - cy - oy, xx - cx - ox; th = np.arctan2(dy, dx); q = r.uniform(.8, 1.25)
            edge = s * (1 + sum(r.normal(0, .10 / k) * np.cos(k * th + r.uniform(0, 6.28)) for k in (2, 3, 4, 5)))
            rho = np.sqrt((dy * q) ** 2 + (dx / q) ** 2) / np.maximum(edge, 1.5); ball = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
            prof = np.maximum(prof, K["flat"] * (rho < 1) + (1 - K["flat"]) * ball)
        prof = np.clip(_blur(np.pad(prof, 6), r.uniform(.8, 2.0) + .03 * d)[6:-6, 6:-6], 0, 1); tile = image[y0:y1, x0:x1].astype(np.float32)
        if self.style == "blur":                        # control: the published blur artefact at the same place and size
            new = tile + (prof > .05) * (_blur(np.pad(tile, 30, mode="reflect") if min(tile.shape) > 30 else np.pad(tile, 30, mode="edge"), 3.5)[30:-30, 30:-30] - tile); gray = 0.
        else:
            gray = float(np.exp(r.uniform(*np.log(K["gray"])))); new = tile + gray * prof * (1 + .08 * _blur(r.normal(0, 3, prof.shape), 1.5))
        out = image.copy(); out[y0:y1, x0:x1] = np.clip(np.round(new), 0, 255).astype(np.uint8); full = np.zeros((H, W), np.float32); full[y0:y1, x0:x1] = prof
        return out, dict(kind=self.kind, style=self.style, y=float(cy), x=float(cx), diameter_px=float(d), gray=gray, profile=full)


def footprint(profile, G):
    """Share of the implant that falls in each of the G x G token cells (adds up to 1)."""
    H, W = profile.shape; r = np.minimum((np.arange(H) * G) // H, G - 1); c = np.minimum((np.arange(W) * G) // W, G - 1)
    f = np.zeros((G, G), np.float64); np.add.at(f, (r[:, None], c[None]), profile); f = f.ravel(); return (f / max(f.sum(), 1e-9)).astype(np.float32)


def smooth_map(m, G, s):
    """Gaussian smoothing of maps (..., G*G); borders are renormalised."""
    r = int(3 * s + .5); k = torch.exp(-.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=m.device) / s) ** 2); k = k / k.sum(); x = m.reshape(-1, 1, G, G).float()
    f = lambda z: F.conv2d(F.conv2d(z, k[None, None, :, None], padding=(r, 0)), k[None, None, None], padding=(0, r))
    return (f(x) / f(torch.ones_like(x[:1]))).reshape(m.shape)


class PlaceReference:
    """What a normal token looks like at each place: a mean per place and one shared covariance.

    get(ids) returns tokens (B, N, D) on the working device. ids: images without the findings under study.
    """
    def __init__(self, get, ids, G, shrink=(0.1, 0.5), smooth=1.0, by_place=True, bs=32):
        self.G = G; s = 0.
        for a in range(0, len(ids), bs): s = s + get(ids[a:a + bs]).sum(0)
        mu = s / len(ids); self.mu = smooth_map(mu.T.contiguous(), G, smooth).T if by_place else mu.mean(0, keepdim=True).expand_as(mu).clone()
        D = mu.shape[1]; C = torch.zeros(D, D, dtype=torch.float64, device=mu.device); n = 0
        for a in range(0, len(ids), bs): r = (get(ids[a:a + bs]) - self.mu).reshape(-1, D); C += (r.T @ r).double(); n += len(r)
        C = C / n; self.by_place = by_place; self.shrink = tuple(shrink)
        self.P = torch.stack([torch.linalg.inv((1 - q) * C + q * torch.eye(D, dtype=C.dtype, device=C.device) * C.trace() / D).float() for q in shrink])


class PlaceTaughtPool(nn.Module):
    """Box-free pooling heads for C findings on frozen tokens: top-k, gated attention (ABMIL) and a GLoRI-style head.

    Every (head, finding) pair has its own weights. forward returns the image logits (B, H, C) and, for every head, one value per
    place (B, H, C, N): the token score of a top-k head or the attention logit of the other two. place_loss teaches with these.
    """
    def __init__(s, D, C, ks=(1, 4, 16, 64), stats=None, h=64, seed=0):
        super().__init__(); T = len(ks); s.ks = list(ks); q = torch.Generator().manual_seed(int(seed)); R = lambda *a: torch.randn(*a, generator=q); g = D ** -.5
        for n, v in zip(("mean", "std", "cm", "cs"), stats or (torch.zeros(D), torch.ones(D)) * 2): s.register_buffer(n, v.detach().clone().float())
        s.W = nn.Parameter(R(C, T, D) * .01); s.b = nn.Parameter(torch.zeros(C, T))
        s.V = nn.Parameter(R(C, D, h) * g); s.U = nn.Parameter(R(C, D, h) * g); s.a = nn.Parameter(R(C, h) * h ** -.5); s.w = nn.Parameter(torch.zeros(C, D)); s.c = nn.Parameter(torch.zeros(C))
        s.K = nn.Parameter(R(C, D, h) * g); s.q = nn.Parameter(R(C, h) * h ** -.5); s.v = nn.Parameter(torch.zeros(C, 2 * D)); s.e = nn.Parameter(torch.zeros(C))

    @property
    def names(s): return [f"topk_{k}" for k in s.ks] + ["abmil", "glori"]

    def forward(s, x, cls):
        x = (x - s.mean) / s.std; z = (cls - s.cm) / s.cs; C = len(s.c)
        S = torch.einsum("bnd,ctd->bctn", x, s.W); out = [S[:, :, t].topk(k, -1).values.mean(-1) + s.b[:, t] for t, k in enumerate(s.ks)]
        A = torch.stack([(torch.tanh(x @ s.V[c]) * torch.sigmoid(x @ s.U[c])) @ s.a[c] for c in range(C)], 1); out.append((torch.bmm(A.softmax(-1), x) * s.w).sum(-1) + s.c)
        B = torch.stack([(x @ s.K[c]) @ s.q[c] for c in range(C)], 1); out.append((torch.cat([torch.bmm(B.softmax(-1), x), z[:, None].expand(-1, C, -1)], -1) * s.v).sum(-1) + s.e)
        return torch.stack(out, 1), torch.cat([S.transpose(1, 2), A[:, None], B[:, None]], 1)

    @torch.no_grad()
    def take(s, o, better):
        """Copy the weights of the (head, finding) pairs marked in the bool array better (H, C)."""
        T = len(s.ks); b = better.T; s.W[b[:, :T]] = o.W[b[:, :T]]; s.b[b[:, :T]] = o.b[b[:, :T]]
        for n in ("V", "U", "a", "w", "c"): getattr(s, n)[b[:, T]] = getattr(o, n)[b[:, T]]
        for n in ("K", "q", "v", "e"): getattr(s, n)[b[:, T + 1]] = getattr(o, n)[b[:, T + 1]]


def place_loss(places, kind, foot):
    """How badly the heads miss an implant whose place is known.

    places (B, H, C, N) from PlaceTaughtPool, kind (B,) which finding was implanted, foot (B, N) from footprint().
    Cross-entropy between the implant's footprint and each head's softmax over places, summed over images and heads.
    """
    p = places[torch.arange(len(kind), device=places.device), :, kind].log_softmax(-1); return -(foot[:, None] * p).sum()


def extract_all_implant(extractor, images, pool):
    """Same call shape as extract_all_bbox, but no boxes are passed in: returns image logits and the most suspicious place."""
    cls, patches, grid = extractor._forward_tokens(images); d = pool.c.device
    with torch.no_grad(): z, m = pool(torch.as_tensor(patches, device=d, dtype=torch.float32), torch.as_tensor(cls, device=d, dtype=torch.float32))
    return dict(cls=cls, patch_mean=patches.mean(axis=1), lesion_logits=z.cpu().numpy(), place=m.argmax(-1).cpu().numpy(), grid_hw=grid)
