"""Fast torch-only D1/D2 statistics for hidden-by-token BF16 matrices."""

# Source SHA-256: 5eb499016c64e07cf07f7e71d287c6951b6e8a87ae821f4398efa294084c1a4d
import math

import torch


def _kurtosis(x, dim=None):
    mean = x.mean(dim=dim, keepdim=True) if dim is not None else x.mean()
    centered = x - mean
    var = (
        centered.square().mean(dim=dim, keepdim=True)
        if dim is not None
        else centered.square().mean()
    )
    fourth = (
        centered.pow(4).mean(dim=dim) if dim is not None else centered.pow(4).mean()
    )
    denom = var.squeeze(dim).square() if dim is not None else var.square()
    return torch.where(
        denom > 0,
        fourth / denom.clamp_min(torch.finfo(x.dtype).tiny),
        torch.zeros_like(fourth),
    )


def _corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    den = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    return torch.where(
        den > 0, (x * y).sum() / den.clamp_min(torch.finfo(x.dtype).tiny), den * 0
    )


def stats(original, edited):
    """Return finite Python-float feature dicts for BF16 [hidden, tokens] tensors."""
    if (
        not isinstance(original, torch.Tensor)
        or not isinstance(edited, torch.Tensor)
        or original.ndim != 2
        or edited.shape != original.shape
        or original.dtype != torch.bfloat16
        or edited.dtype != torch.bfloat16
        or original.device != edited.device
        or original.device.type not in ("cpu", "cuda")
    ):
        raise ValueError(
            "original and edited must be same-shaped BF16 2-D tensors on CPU or CUDA"
        )
    o, e = original.float(), edited.float()
    eps = torch.finfo(torch.float32).tiny
    vals = []
    names = []

    def put(name, value):
        names.append(name)
        vals.append(
            torch.nan_to_num(
                torch.as_tensor(value, dtype=torch.float32, device=e.device),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        )

    # D1 uses edited only. Matrix axes are hidden x tokens.
    row_rms = e.square().mean(dim=1).sqrt()
    col_rms = e.square().mean(dim=0).sqrt()
    for axis, x in (("row", row_rms), ("col", col_rms)):
        mean = x.mean()
        put(f"{axis}_rms_cv", x.std(unbiased=False) / mean.clamp_min(eps))
        put(f"{axis}_rms_max_mean", x.max() / mean.clamp_min(eps))
        put(
            f"{axis}_rms_q95_median",
            torch.quantile(x, 0.95) / x.median().clamp_min(eps),
        )
    put("element_kurtosis", _kurtosis(e))
    centroid = e.mean(dim=1)
    token_rms_norm = e.square().sum(dim=0).mean().sqrt()
    put(
        "anisotropy", torch.linalg.vector_norm(centroid) / token_rms_norm.clamp_min(eps)
    )
    d1_values = torch.stack(vals)
    d1_names = names

    # D2 is computed only from original and edited. Scale delta before power iteration
    # so small/large finite edits do not underflow/overflow in the repeated products.
    delta = e - o
    scale = delta.abs().max()
    d2_names = (
        "geom_kurtosis",
        "geom_max_abs",
        "geom_l1_norm",
        "geom_top1pct_energy",
        "align_cosine",
        "align_relative_energy",
        "align_projection_kurtosis",
        "align_projection_max_rms",
        "align_abs_coord_row_rms_corr",
    )
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    a = delta / safe_scale
    hidden = a.shape[0]
    idx = torch.arange(hidden, dtype=torch.float32, device=e.device)
    u = torch.sin((idx + 1) * 0.754877666) + torch.cos((idx + 1) * 0.569840296)
    u = torch.nn.functional.normalize(u, dim=0).unsqueeze(1)
    for _ in range(5):
        u = torch.nn.functional.normalize(a @ (a.T @ u), dim=0)
    u = u[:, 0]
    abs_u = u.abs()
    energy = u.square()
    geom_kurt = _kurtosis(u)
    geom_max = abs_u.max()
    geom_l1 = abs_u.sum() / math.sqrt(hidden)
    topk = max(1, math.ceil(hidden * 0.01))
    top_energy = torch.topk(energy, topk, sorted=False).values.sum()

    centroid_o = o.mean(dim=1)
    centroid_norm = torch.linalg.vector_norm(centroid_o)
    align_cos = (u @ centroid_o).abs() / (
        torch.linalg.vector_norm(u) * centroid_norm
    ).clamp_min(eps)
    relative_energy = (u @ o).square().sum() / o.square().sum().clamp_min(eps)
    projections = u @ o
    projection_kurt = _kurtosis(projections)
    projection_rms = projections.square().mean().sqrt()
    projection_max_rms = projections.abs().max() / projection_rms.clamp_min(eps)
    corr = _corr(abs_u, o.square().mean(dim=1).sqrt()).abs()
    d2_values = torch.stack(
        (
            geom_kurt,
            geom_max,
            geom_l1,
            top_energy,
            align_cos,
            relative_energy,
            projection_kurt,
            projection_max_rms,
            corr,
        )
    )
    d2_values = torch.nan_to_num(d2_values, nan=0.0, posinf=0.0, neginf=0.0)

    # The only device-to-host transfer is the compact result vector.
    result = torch.cat((d1_values, d2_values)).tolist()
    nd1 = len(d1_names)
    return {
        "d1": dict(zip(d1_names, (float(x) for x in result[:nd1]))),
        "d2": dict(zip(d2_names, (float(x) for x in result[nd1:]))),
    }
