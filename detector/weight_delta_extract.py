"""D1 on FP32 differences of actual BF16 weights, including embeddings.

All matrices have equal weight as in det_stats. In changed, omit exact zeros
and pairs touching zeros, without connecting nonadjacent layers. No weights
or individual vectors are written. Replay requires the recorded seed logs.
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

from detector import D1_KEYS, FAMILIES, det_stats
from detector import det_features as df
from detector import fast_extract as fast


def measure(original, edited, kind, layer):
    if (
        original.ndim != 2
        or original.shape != edited.shape
        or original.dtype != torch.bfloat16
        or edited.dtype != torch.bfloat16
    ):
        raise TypeError("expected two matching BF16 matrices")
    if original is edited or torch.equal(original, edited):
        return None
    w = original.float()
    delta = edited.float() - w
    norm = torch.linalg.vector_norm(delta)
    relative = float(
        norm / torch.linalg.vector_norm(w).clamp_min(torch.finfo(w.dtype).tiny)
    )
    rms = float(norm / math.sqrt(delta.numel()))
    zeros = float((delta == 0).float().mean())
    return rms, zeros, *det_stats._spectral_features(delta, kind, layer), relative


def aggregate(parts, saved_norm):
    """Reuse the D1 means and adjacent alignment implementation for both views."""
    changed = det_stats.Stats()
    norms = []
    pairs = valid = 0
    for (kind, layer), item in parts.items():
        previous = kind, layer - 1
        if previous in parts:
            pairs += 1
            valid += int(item is not None and parts[previous] is not None)
        if item is None:
            continue
        rms, zeros, stable, entropy, conc, direction, relative = item
        if kind != "embed":
            norms.append(relative)
        changed._d1[f"rms_{kind}"].append(rms)
        changed._d1["zero_frac"].append(zeros)
        changed._d1["stable_rank_norm"].append(stable)
        changed._d1["spectral_entropy_norm"].append(entropy)
        changed._d1["spectral_concentration"].append(conc)
        changed._directions[kind][layer] = direction
        changed._seen += 1
    median = statistics.median(norms) if norms else 0.0
    if not math.isclose(median, saved_norm, rel_tol=2e-6, abs_tol=2e-8):
        raise ValueError(f"median mismatch: {median} vs {saved_norm}")
    b = changed.finish_d1() if changed._seen else dict.fromkeys(D1_KEYS, 0.0)
    # Extend each average with its own missing terms. Zero deltas contribute
    # zero to every statistic except zero_frac, where they contribute one.
    a = {name: value * changed._seen / len(parts) for name, value in b.items()}
    a["zero_frac"] += (len(parts) - changed._seen) / len(parts)
    for kind in ("embed", "o", "down"):
        count = sum(k == kind for k, _ in parts)
        key = f"rms_{kind}"
        a[key] = sum(changed._d1[key]) / count if count else 0.0
    a["neighbor_alignment"] = b["neighbor_alignment"] * valid / pairs if pairs else 0.0
    return {"all": a, "changed": b}


@torch.inference_mode()
def extract(root, family, device):
    started = time.monotonic()
    records, captured, embedding = fast.replay_inputs(
        root, family, device, require_logs=True
    )
    del embedding
    _, hidden, count, _, _ = df._model_metadata(root, family)
    directions, masks = df._read_series(
        root / "results/detector/series" / f"{family}.npz", hidden, count
    )
    keys = [k for k in records if k[0] in fast.VARIANTS]
    if len(keys) != 22 or len({records[k]["sha256"] for k in keys}) != 22:
        raise ValueError("expected 22 unique checkpoints")
    print(f"{family}: replay verified all 12 labels and norms", flush=True)
    hashes = {k: hashlib.sha256() for k in keys}
    parts = {k: {} for k in keys}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind, layer, original in df._matrix_source(root, family, device, {}):
            jobs = []
            shared = {}
            for key in keys:
                variant, series = key
                mode = variant.split("_")[0]
                spec = {"variant": mode, "series": series}
                units = {}
                if mode == "P":
                    spec["ratio"] = df.RATIOS[series]
                elif mode in ("RA", "RS"):
                    units[mode, series] = captured[family, variant, series]["direction"]
                edited = df._edited(
                    spec, family, kind, layer, original, directions, masks, units
                )
                # Limit transient CPU buffers. Complete one matrix for every hash
                # before advancing to the next matrix in canonical source order.
                if len(jobs) == (2 if kind == "embed" else 5):
                    jobs.pop(0).result()
                cpu = edited.contiguous().cpu()
                jobs.append(pool.submit(df.update_hash, hashes[key], kind, layer, cpu))
                del cpu
                # A and S share the same edit on the selected matrices.
                # Still hash each actual BF16 stream independently.
                if mode in ("A", "S") and edited is not original:
                    if series not in shared:
                        shared[series] = measure(original, edited, kind, layer)
                    item = shared[series]
                else:
                    item = measure(original, edited, kind, layer)
                parts[key][kind, layer] = item
                del edited
            for job in jobs:
                job.result()
            if kind == "embed" or (layer + 1) % 8 == 0 or layer == count - 1:
                print(
                    f"{family}: {kind} {layer + 1}/{count} {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    rows = []
    for key in keys:
        r = records[key]
        if hashes[key].hexdigest() != r["sha256"]:
            raise ValueError(f"{family} {key}: BF16 SHA mismatch")
        if len(parts[key]) != 1 + 2 * count:
            raise ValueError("incomplete matrix stream")
        features = aggregate(parts[key], r["d2"]["norm"])
        rows.append(
            {k: r[k] for k in ("family", "variant", "series", "sha256")} | features
        )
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
        payload = "".join(
            json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            for row in rows
        )
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
        print(f"{family}: 22 SHA and norm checks passed", flush=True)


if __name__ == "__main__":
    main()
