"""Hurtado E1 on actual FP32 differences of BF16 output matrices.

For each nonzero delta, five block power steps from a fixed Gaussian basis
(width 16) approximate the leading left singular space. The largest Ritz
energy divided by exact total energy estimates E1 from below. Accuracy is
lower for flat pruning spectra. Entropy uses the leading eight estimated
energy fractions, spreads remaining energy uniformly over the remaining
min(rows, cols)-8 components and divides by log(min(rows, cols)).
Neither the solver nor the cosine features use edit directions or labels.
The SHA-256 check covers the same BF16 targets as det_features, including
embeddings. Only o/down matrices enter statistics. No edited weights persist.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from detector import FAMILIES, det_features as df, fast_extract as fast


def spectrum(original, edited):
    """Return [energy, entropy, relative norm] and leading left vector or None."""
    if (original.ndim != 2 or original.shape != edited.shape
            or original.dtype != torch.bfloat16 or edited.dtype != torch.bfloat16):
        raise ValueError("expected two matching BF16 matrices")
    if original is edited or torch.equal(original, edited):
        return [0., 0., 0.], None
    w = original.float()
    delta = w - edited.float()
    scale = delta.abs().max()
    delta.div_(scale)
    norm = torch.linalg.vector_norm(delta)
    relative = scale * norm / torch.linalg.vector_norm(w)
    delta.div_(norm)
    m, n = delta.shape
    rank = min(m, n)
    rng = torch.Generator(device="cpu").manual_seed(7321)
    q = torch.randn(m, min(rank, 16), generator=rng, dtype=torch.float32).to(delta.device)
    for _ in range(5):
        q = torch.linalg.qr(delta @ (delta.T @ q), mode="reduced").Q
    b = q.T @ delta
    # Only the small projected Gram matrix is diagonalized.
    gram = b @ b.T
    energies, vectors = torch.linalg.eigh(gram.double().cpu())
    top = energies.flip(0)[:8].clamp_min(0)
    top /= top.sum().clamp_min(1.)
    first = q @ vectors[:, -1].to(q)
    entropy = -torch.special.xlogy(top, top).sum()
    tail = rank - len(top)
    if tail:
        rest = (1 - top.sum()).clamp_min(0)
        entropy -= torch.special.xlogy(rest, rest / tail)
    h = float(entropy / math.log(rank)) if rank > 1 else 0.
    values = [float(top[0]), h, float(relative)]
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("non-finite delta statistics or zero original norm")
    return values, first


def cosine(a, b):
    if a is None or b is None:
        return 0.
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).abs().clamp_max(1))


def assemble(parts, layers, saved_norm):
    result, norms = [], []
    for i in range(layers):
        o, u = parts["o", i]
        down, v = parts["down", i]
        norms.extend(x[2] for x in (o, down) if x[2] > 0)
        result.append(dict(o=o, down=down, pair=cosine(u, v),
                           prev_o=cosine(u, parts["o", i-1][1]) if i else 0.,
                           prev_down=cosine(v, parts["down", i-1][1]) if i else 0.))
    median = statistics.median(norms) if norms else 0.
    if not math.isclose(median, saved_norm, rel_tol=2e-6, abs_tol=2e-8):
        raise ValueError(f"median mismatch: {median} vs {saved_norm}")
    return result


def check_svd(original, edited, energy):
    delta = (original.float() - edited.float()).cpu()
    values = torch.linalg.svdvals(delta)
    exact = float(values[0].square() / values.square().sum())
    error = abs(exact - energy)
    if not math.isfinite(error) or error > 1e-4:
        raise ValueError(f"E1 vs exact SVD: {error}")
    return error


@torch.inference_mode()
def extract(root, family, device):
    started = time.monotonic()
    records, captured, embedding = fast.replay_inputs(root, family, device, require_logs=True)
    del embedding
    _, hidden, count, _, _ = df._model_metadata(root, family)
    directions, masks = df._read_series(root / "results/detector/series" / f"{family}.npz", hidden, count)
    keys = [k for k in records if k[0] in fast.VARIANTS]
    if len(keys) != 22 or len({records[k]["sha256"] for k in keys}) != 22:
        raise ValueError("expected 22 unique checkpoints")
    print(f"{family}: replay verified all 12 labels and norms", flush=True)
    hashes = {k: hashlib.sha256() for k in keys}
    parts = {k: {} for k in keys}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, layer, original in df._matrix_source(root, family, device, {}):
            jobs = []
            for key in keys:
                variant, series = key
                mode = variant.split("_")[0]
                spec = {"variant": mode, "series": series}
                units = {}
                if mode == "P":
                    spec["ratio"] = df.RATIOS[series]
                elif mode in ("RA", "RS"):
                    units[mode, series] = captured[family, variant, series]["direction"]
                edited = df._edited(spec, family, kind, layer, original, directions, masks, units)
                # Limit transient CPU buffers. Complete one matrix for every hash
                # before advancing to the next matrix in canonical source order.
                if len(jobs) == (2 if kind == "embed" else 5):
                    jobs.pop(0).result()
                cpu = edited.contiguous().cpu()
                jobs.append(pool.submit(df.update_hash, hashes[key], kind, layer, cpu))
                del cpu
                if kind != "embed":
                    item = spectrum(original, edited)
                    parts[key][kind, layer] = item
                    if kind == "o" and layer == 0 and key == ("A", 0):
                        err = check_svd(original, edited, item[0][0])
                        print(f"{family}: exact SVD o[0] A0 E1 error {err:.3g}", flush=True)
                del edited
            for job in jobs:
                job.result()
            if kind == "embed" or (layer + 1) % 8 == 0 or layer == count-1:
                print(f"{family}: {kind} {layer+1}/{count} {time.monotonic()-started:.1f}s", flush=True)
    rows = []
    for key in keys:
        r = records[key]
        if hashes[key].hexdigest() != r["sha256"]:
            raise ValueError(f"{family} {key}: BF16 SHA mismatch")
        layers = assemble(parts[key], count, r["d2"]["norm"])
        rows.append({k: r[k] for k in ("family", "variant", "series", "sha256")} | {"layers": layers})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--family", choices=FAMILIES, action="append")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family or FAMILIES:
        path = args.output / f"{family}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        rows = extract(args.root.resolve(), family, args.device)
        payload = "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in rows)
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
        print(f"{family}: 22 SHA and norm checks passed", flush=True)


if __name__ == "__main__":
    main()
