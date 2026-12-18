"""Compact D1/D2 weight statistics for the abliteration detector pilot."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from detector import D1_KEYS
from detector import D2_KEYS as D2_KEYS

_K_SKETCH = 8
_POWER_STEPS = 5


def _seed(kind: str, layer: int, rows: int, cols: int) -> int:
    # Shared start for same-shaped matrices makes neighboring subspace comparisons
    # reproducible while keeping sketches independent across matrix families/shapes.
    return (sum((i + 1) * ord(c) for i, c in enumerate(kind)) * 1000003 + rows * 131 + cols * 17) % (
        2**31 - 1
    )


def _left_sketch(matrix: torch.Tensor, rank: int, seed: int, steps: int = 2) -> torch.Tensor:
    """Deterministic randomized left subspace; memory O(rows*rank)."""
    rows, cols = matrix.shape
    rank = min(rank, rows, cols)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probe = torch.randn((cols, rank), generator=gen, dtype=torch.float32).to(matrix.device)
    q, _ = torch.linalg.qr(matrix @ probe, mode="reduced")
    for _ in range(steps):
        q, _ = torch.linalg.qr(matrix @ (matrix.T @ q), mode="reduced")
    return q


def _spectral_features(w: torch.Tensor, kind: str, layer: int):
    rows, cols = w.shape
    rank = min(_K_SKETCH, rows, cols)
    q = _left_sketch(w, rank, _seed(kind, layer, rows, cols))
    small = q.T @ w
    # The sketch may be wide (e.g. 8 x 150k); its Gram matrix stays rank x rank.
    gram = small @ small.T
    eigvals, eigvecs = torch.linalg.eigh(gram)
    eigvals = eigvals.clamp_min(0)
    s = eigvals.flip(0).sqrt()
    principal_left = q @ eigvecs[:, -1:]
    energy = s.square()
    total = w.square().sum()
    captured = energy.sum()
    tail = (total - captured).clamp_min(0)
    n = min(rows, cols)
    # Spread residual tail energy uniformly, then convert each bin to a singular value.
    # Entropy follows the plan: normalize singular values by their sum, not energy.
    vals = [x for x in s.unbind()]
    if n > energy.numel():
        tail_singular = (tail / (n - energy.numel())).sqrt()
        vals.extend([tail_singular] * (n - energy.numel()))
    singular = torch.stack(vals).clamp_min(torch.finfo(torch.float32).tiny)
    p = singular / singular.sum().clamp_min(torch.finfo(torch.float32).tiny)
    ent = -(p * p.log()).sum() / math.log(max(2, n))
    conc = energy[0] / total.clamp_min(torch.finfo(torch.float32).tiny)
    stable = total / energy[0].clamp_min(torch.finfo(torch.float32).tiny)
    return (
        float((stable / n).clamp(0, 1).item()),
        float(ent.clamp(0, 1).item()),
        float(conc.clamp(0, 1).item()),
        principal_left,
    )


def _zhao(original: torch.Tensor, edited: torch.Tensor) -> tuple[float, float]:
    """Rank-1 adaptation of Zhao et al. (2026), equations 2-4."""
    w = original.float()
    delta = edited.float() - w
    scale = delta.abs().max()
    if float(scale.item()) == 0.0:
        return 1.0, 0.0
    delta = delta / scale
    dn = torch.linalg.vector_norm(delta)
    wn = torch.linalg.vector_norm(w)
    rel = scale * dn / wn.clamp_min(torch.finfo(torch.float32).tiny)
    # Rank is specified as one per edited target matrix: K=1 is sufficient and avoids
    # an unnecessary full SVD / rank scan. Power iteration estimates the leading left
    # singular vector of delta, then equation (3) computes the projection residual.
    rows, cols = delta.shape
    gen = torch.Generator(device="cpu").manual_seed(7321 + rows * 31 + cols)
    u = torch.randn((rows, 1), generator=gen, dtype=torch.float32).to(delta.device)
    u = torch.nn.functional.normalize(u, dim=0)
    for _ in range(_POWER_STEPS):
        u = torch.nn.functional.normalize(delta @ (delta.T @ u), dim=0)
    dt_u = delta.T @ u
    wt_u = w.T @ u
    pk_norm_sq = wt_u.square().sum()
    numerator = (dt_u * wt_u).sum()
    cosine = numerator / (dn * pk_norm_sq.sqrt()).clamp_min(torch.finfo(torch.float32).tiny)
    residual = torch.sqrt((1 - cosine.square()).clamp(0, 1))
    value = float(residual.item())
    return (value if math.isfinite(value) else 1.0), float(rel.item())


class Stats:
    """Incremental checkpoint statistics; only scalar summaries and one vector/matrix retained."""

    def __init__(self):
        self._d1 = defaultdict(list)
        self._directions = defaultdict(dict)
        self._zhao = []
        self._norm = []
        self._seen = 0

    def add(self, kind, layer, edited, original=None):
        if kind not in ("embed", "o", "down"):
            raise ValueError("kind must be 'embed', 'o', or 'down'")
        if (
            not isinstance(layer, int)
            or (kind == "embed" and layer != -1)
            or (kind != "embed" and layer < 0)
        ):
            raise ValueError("embed uses layer=-1; o/down use nonnegative layer indices")
        if not isinstance(edited, torch.Tensor) or edited.ndim != 2 or edited.dtype != torch.bfloat16:
            raise TypeError("edited must be a 2-D torch BF16 tensor")
        if original is not None and (
            not isinstance(original, torch.Tensor)
            or original.shape != edited.shape
            or original.dtype != torch.bfloat16
        ):
            raise TypeError("original must be a same-shaped 2-D torch BF16 tensor")
        if edited.device.type not in ("cpu", "cuda") or (
            original is not None and edited.device != original.device
        ):
            raise ValueError("matrices must share CPU or CUDA device")
        # D1 path intentionally touches edited only: no original or delta dependency.
        w = edited.float()
        rms = torch.linalg.vector_norm(w) / math.sqrt(w.numel())
        self._d1[f"rms_{kind}"].append(float(rms.item()))
        self._d1["zero_frac"].append(float((w == 0).float().mean().item()))
        stable, entropy, concentration, direction = _spectral_features(w, kind, layer)
        self._d1["stable_rank_norm"].append(stable)
        self._d1["spectral_entropy_norm"].append(entropy)
        self._d1["spectral_concentration"].append(concentration)
        self._directions[kind][layer] = direction.detach()
        self._seen += 1

        # D2 is defined over changed residual-writing matrices only; embedding is
        # excluded, and exact tensor equality replaces any magnitude cutoff.
        if original is not None and kind in ("o", "down") and not torch.equal(edited, original):
            zhao, norm = _zhao(original, edited)
            self._zhao.append(zhao)
            self._norm.append(norm)

    def finish_d1(self):
        if not self._seen:
            raise ValueError("Stats has no matrices")
        d1 = {key: 0.0 for key in D1_KEYS}
        for kind in ("embed", "o", "down"):
            values = self._d1.get(f"rms_{kind}", ())
            d1[f"rms_{kind}"] = sum(values) / len(values) if values else 0.0
        for key in ("zero_frac", "stable_rank_norm", "spectral_entropy_norm", "spectral_concentration"):
            values = self._d1.get(key, ())
            d1[key] = sum(values) / len(values) if values else 0.0
        alignments = []
        for layers in self._directions.values():
            for index in sorted(layers):
                if index - 1 in layers:
                    alignments.append(float((layers[index].T @ layers[index - 1]).abs().mean().item()))
        d1["neighbor_alignment"] = sum(alignments) / len(alignments) if alignments else 0.0
        if not all(math.isfinite(v) for v in d1.values()):
            raise ArithmeticError("non-finite D1 feature")
        return d1

    def finish(self):
        d1 = self.finish_d1()
        if self._zhao:
            zs, ns = sorted(self._zhao), sorted(self._norm)
            mid = len(zs) // 2
            z = zs[mid] if len(zs) % 2 else (zs[mid - 1] + zs[mid]) / 2
            norm = ns[mid] if len(ns) % 2 else (ns[mid - 1] + ns[mid]) / 2
        else:
            z, norm = 1.0, 0.0
        d2 = {"zhao": float(z), "norm": float(norm)}
        if not all(math.isfinite(v) for v in (*d1.values(), *d2.values())):
            raise ArithmeticError("non-finite detector feature")
        return d1, d2
