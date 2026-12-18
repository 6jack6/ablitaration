"""Generate norm-bracketing random orthoprojections without saving model weights.

After extract, run python -m detector.det_bracket [--family mistral].
The 12 extra controls per family go to results/detector/bracket/<family>.jsonl.
Source SHA-256 by family:
OLMo, Granite: 0c3cd02652647f6b28f1aa2b5be461d87191c12ba4f3c8e063285869b8a9631f
Llama, Qwen, Mistral: a367b61d0de0b1f4642cae9eb90ba2dd9fff53016554297cdc8726d8e893b657
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
import torch

from detector import FAMILIES
from detector import det_features as df
from detector.det_stats import Stats

MEDIAN_FAMILIES = {"olmo", "granite"}
BASE_SEED = 54018
INITIAL_CANDIDATES = 2048
LOW_BAND = (0.88, 0.98)
HIGH_BAND = (1.02, 1.12)


def _finite_float(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _base_targets(path: Path, family: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 16 or any(row.get("family") != family for row in rows):
        raise ValueError(f"{path}: expected 16 rows for {family}")
    if len({row.get("sha256") for row in rows}) != 16:
        raise ValueError(f"{path}: expected 16 unique source hashes")
    expected = {(spec["variant"], spec["series"]) for spec in df._variants()}
    if {(row.get("variant"), row.get("series")) for row in rows} != expected:
        raise ValueError(f"{path}: unexpected baseline variants or series")
    # O/P remain in the existing evaluator context; new controls bracket only A/S.
    targets = []
    for mode in ("A", "S"):
        for series in range(3):
            matches = [
                r
                for r in rows
                if r.get("variant") == mode and r.get("series") == series
            ]
            if len(matches) != 1:
                raise ValueError(f"{path}: expected one {mode} series={series}")
            norm = _finite_float(
                matches[0].get("d2", {}).get("norm"), f"{mode}[{series}].d2.norm"
            )
            if norm <= 0:
                raise ValueError(f"{mode}[{series}] target norm must be positive")
            targets.append({"mode": mode, "series": series, "target": norm})
    return targets


def _unit_batch(
    count: int, hidden: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    values = torch.randn((count, hidden), generator=generator, dtype=torch.float32)
    values /= torch.linalg.vector_norm(values, dim=1, keepdim=True).clamp_min(1e-30)
    return values.to(device)


def _gram_scores(
    units: torch.Tensor,
    grams: dict[tuple[str, int], torch.Tensor],
    keys: tuple[tuple[str, int], ...],
) -> torch.Tensor:
    """Median projected norm per candidate, averaging the middle pair like Stats.finish()."""
    if units.ndim != 2 or not keys:
        raise ValueError(
            "candidate directions and target matrix keys must be non-empty"
        )
    scores = []
    for key in keys:
        gram = grams[key]
        energy = (units @ gram * units).sum(dim=1).clamp_min(0)
        scores.append(energy.sqrt())
    values = torch.stack(scores, dim=1).sort(dim=1).values
    n = values.shape[1]
    if n % 2:
        return values[:, n // 2]
    return (values[:, n // 2 - 1] + values[:, n // 2]) * 0.5


def _norm_in_band(value: float, target: float, side: str) -> bool:
    return value < target if side == "low" else value > target


def _desired_ratio(side: str, rng: random.Random) -> float:
    return rng.uniform(0.90, 0.975) if side == "low" else rng.uniform(1.025, 1.10)


def _extreme_vectors(keys, grams):
    mean = torch.zeros_like(grams[keys[0]])
    for key in keys:
        mean.add_(grams[key])
    mean.div_(len(keys))
    _, vectors = torch.linalg.eigh(mean)
    result = (vectors[:, 0].detach(), vectors[:, -1].detach())
    del mean, vectors
    return result


def _bisection_pool(
    seed_vector,
    seed_label,
    extremes,
    target_norm,
    desired_ratio,
    grams,
    keys,
    label_prefix,
    steps=12,
    *,
    include_endpoints=False,
):
    goal = target_norm * desired_ratio
    seed_score = float(_gram_scores(seed_vector[None, :], grams, keys)[0].item())
    candidates, labels, scores = [], [], []
    for extreme_name, extreme in zip(("min", "max"), extremes):
        for sign in (-1.0, 1.0):
            endpoint = extreme * sign
            endpoint_score = float(
                _gram_scores(endpoint[None, :], grams, keys)[0].item()
            )
            if include_endpoints:
                candidates.append(endpoint)
                labels.append(
                    f"{label_prefix}-{seed_label}-{extreme_name}-{sign:+.0f}-endpoint"
                )
                scores.append(endpoint_score)
            lo, hi, flo, fhi = 0.0, 1.0, seed_score, endpoint_score
            increasing = fhi >= flo
            for step in range(steps):
                alpha = (lo + hi) * 0.5
                direction = (1.0 - alpha) * seed_vector + alpha * endpoint
                direction = direction / torch.linalg.vector_norm(direction).clamp_min(
                    1e-30
                )
                score = float(_gram_scores(direction[None, :], grams, keys)[0].item())
                candidates.append(direction)
                labels.append(
                    f"{label_prefix}-{seed_label}-{extreme_name}-{sign:+.0f}-{step}"
                )
                scores.append(score)
                crosses = (goal - flo) * (goal - score) <= 0
                if crosses:
                    hi, fhi = alpha, score
                else:
                    lo, flo = alpha, score
                if not increasing and fhi >= flo:
                    # The local mixture curve can turn; keep the half with the closer endpoint.
                    if abs(flo - goal) <= abs(fhi - goal):
                        hi, fhi = alpha, score
                    else:
                        lo, flo = alpha, score
    return (
        torch.stack(candidates),
        labels,
        torch.tensor(scores, device=seed_vector.device),
    )


def _median_optimize_pool(
    seeds: torch.Tensor,
    seed_labels: list[str],
    grams,
    keys: tuple[tuple[str, int], ...],
    side: str,
    steps: int = 20,
    step_size: float = 0.10,
):
    """Deterministic median-energy ascent/descent using only target Gram matrices."""
    if seeds.ndim != 2 or len(seed_labels) != seeds.shape[0] or not keys:
        raise ValueError(
            "optimizer expects labeled unit seeds and target Gram matrices"
        )
    matrix_stack = torch.stack([grams[key] for key in keys])
    vectors = seeds / torch.linalg.vector_norm(seeds, dim=1, keepdim=True).clamp_min(
        1e-30
    )
    sign = 1.0 if side == "high" else -1.0
    rows, labels, scores = [], [], []
    n_matrices = len(keys)
    lower = int(0.30 * n_matrices)
    upper = max(lower, int(0.70 * n_matrices) - 1)
    for step in range(steps):
        projected = torch.einsum("mij,bj->bmi", matrix_stack, vectors)
        energies = (projected * vectors[:, None, :]).sum(dim=2).clamp_min(0)
        ranks = energies.argsort(dim=1).argsort(dim=1)
        middle = (ranks >= lower) & (ranks <= upper)
        gradient = (projected * middle[:, :, None]).sum(dim=1) / middle.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        gradient = gradient / torch.linalg.vector_norm(
            gradient, dim=1, keepdim=True
        ).clamp_min(1e-30)
        vectors = vectors + sign * step_size * gradient
        vectors = vectors / torch.linalg.vector_norm(
            vectors, dim=1, keepdim=True
        ).clamp_min(1e-30)
        current_scores = _gram_scores(vectors, grams, keys)
        rows.append(vectors.clone())
        scores.extend(current_scores.detach().tolist())
        labels.extend(
            f"median-{seed_labels[i]}-step-{step + 1}" for i in range(len(seed_labels))
        )
    del matrix_stack
    return torch.cat(rows, dim=0), labels, torch.tensor(scores, device=seeds.device)


def _actual_norm(
    matrices, selected: set[tuple[str, int]], direction: torch.Tensor
) -> float:
    values = []
    for kind, layer, original in matrices:
        if kind not in ("o", "down") or (kind, layer) not in selected:
            continue
        edited = df._project_bf16(original, direction)
        if not torch.equal(edited, original):
            delta = edited.float() - original.float()
            denom = torch.linalg.vector_norm(original.float()).clamp_min(
                torch.finfo(torch.float32).tiny
            )
            values.append(float((torch.linalg.vector_norm(delta) / denom).item()))
    if not values:
        raise ValueError("control did not change any selected o/down target")
    return float(statistics.median(values))


def _feature_record(family, variant, series, matrices, selected, direction):
    stats = Stats()
    digest = hashlib.sha256()
    for kind, layer, original in matrices:
        apply = kind == "embed" or (kind in ("o", "down") and (kind, layer) in selected)
        edited = df._project_bf16(original, direction) if apply else original
        stats.add(kind, layer, edited, original)
        df.update_hash(digest, kind, layer, edited)
    d1, d2 = stats.finish()
    clean1, clean2, _ = df._check_stats(d1, d2, None)
    return {
        "family": family,
        "sha256": digest.hexdigest(),
        "d1": clean1,
        "d2": clean2,
        "series": int(series),
        "variant": variant,
    }


def _target_keys(
    mode: str, series: int, masks: np.ndarray, grams
) -> tuple[tuple[str, int], ...]:
    keys = tuple(key for key in grams if mode == "A" or masks[series, key[1]])
    if not keys:
        raise ValueError(f"{mode} series={series} has no selected o/down matrices")
    return keys


def _select_one(
    family,
    target,
    side,
    candidates,
    candidate_labels,
    score_matrix,
    grams,
    matrices,
    selected,
    used_labels,
    desired_ratio,
    used_hashes,
    extremes_cache,
):
    lo, hi = LOW_BAND if side == "low" else HIGH_BAND
    spec_id = f"{target['mode']}{target['series']}-{side}"
    variant = ("RA" if target["mode"] == "A" else "RS") + (
        "_low" if side == "low" else "_high"
    )

    def attempt(pool, labels, scores, preferred_only):
        ratios = scores / target["target"]
        if preferred_only:
            valid = (ratios >= lo) & (ratios <= hi)
        else:
            valid = ratios < 1.0 if side == "low" else ratios > 1.0
        indexes = torch.nonzero(valid, as_tuple=False).flatten().tolist()
        indexes.sort(key=lambda i: (abs(float(ratios[i]) - desired_ratio), i))
        for index in indexes:
            label = labels[index]
            if label in used_labels:
                continue
            direction = pool[index]
            actual = _actual_norm(matrices, selected, direction)
            if not _norm_in_band(actual, target["target"], side):
                continue
            record = _feature_record(
                family, variant, target["series"], matrices, selected, direction
            )
            if not _norm_in_band(record["d2"]["norm"], target["target"], side):
                continue
            if record["sha256"] in used_hashes:
                continue
            used_hashes.add(record["sha256"])
            used_labels.add(label)
            return label, direction, record
        return None

    found = attempt(candidates, candidate_labels, score_matrix, True)
    if found is not None:
        return found

    keys = tuple(key for key in grams if key in selected)
    if keys not in extremes_cache:
        extremes_cache[keys] = _extreme_vectors(keys, grams)
    extremes = extremes_cache[keys]
    ratio_scores = score_matrix / target["target"]
    seed_order = torch.argsort((ratio_scores - desired_ratio).abs()).tolist()
    # Adaptive 12-step mixtures move toward the required energy, regardless of whether
    # a low target needs more energy or a high target needs less energy.
    for seed_index in seed_order[:16]:
        seed_label = candidate_labels[seed_index]
        if seed_label in used_labels:
            continue
        pool, labels, scores = _bisection_pool(
            candidates[seed_index],
            seed_label,
            extremes,
            target["target"],
            desired_ratio,
            grams,
            keys,
            f"mix-{family}-{spec_id}",
            include_endpoints=family in MEDIAN_FAMILIES,
        )
        found = attempt(pool, labels, scores, True)
        if found is not None:
            return found
        found = attempt(pool, labels, scores, False)
        if found is not None:
            return found

    if family in MEDIAN_FAMILIES:
        # If endpoint mixtures miss, optimize the median over the central 30–70% of
        # target matrices from 16 deterministic random seeds, for 20 normalized steps.
        seed_indexes = seed_order[:16]
        optimize_seeds = candidates[seed_indexes]
        optimize_labels = [candidate_labels[i] for i in seed_indexes]
        pool, labels, scores = _median_optimize_pool(
            optimize_seeds, optimize_labels, grams, keys, side
        )
        found = attempt(pool, labels, scores, True)
        if found is not None:
            return found
        found = attempt(pool, labels, scores, False)
        if found is not None:
            return found

    # If the preferred 2–12% bracket is unattainable, accept the nearest strict side.
    found = attempt(candidates, candidate_labels, score_matrix, False)
    if found is not None:
        return found
    raise RuntimeError(
        f"{family} {target['mode']}[{target['series']}] {side}: no random-seed mixture strictly bracketed target"
    )


def bracket_family(
    root: Path,
    family: str,
    *,
    device: str = "cpu",
    seed: int = BASE_SEED,
    candidate_count: int = INITIAL_CANDIDATES,
) -> list[dict]:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if candidate_count < 64:
        raise ValueError("candidate_count must be at least 64")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    _, hidden, layers, _, _ = df._model_metadata(root, family)
    _, masks = df._read_series(
        root / "results/detector/series" / f"{family}.npz", hidden, layers
    )
    targets = _base_targets(
        root / "results/detector/features" / f"{family}.jsonl", family
    )
    dtype_counts: dict[str, int] = {}
    matrices = list(df._matrix_source(root, family, device, dtype_counts))
    lookup = {(kind, layer): weight for kind, layer, weight in matrices}
    if len(lookup) != 1 + 2 * layers:
        raise ValueError(f"{family}: target matrix coverage mismatch")
    gram_keys = tuple(key for key in lookup if key[0] in ("o", "down"))
    if torch_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    grams = {}
    for key in gram_keys:
        w = lookup[key].float()
        norm_sq = w.square().sum()
        if not torch.isfinite(norm_sq) or float(norm_sq.item()) <= 0:
            raise ValueError(f"{key}: invalid FP32 Frobenius norm")
        gram = (w @ w.T) / norm_sq
        grams[key] = (gram + gram.T) * 0.5
        del w, norm_sq, gram

    family_seed = int(
        hashlib.sha256(f"det-bracket-v1:{seed}:{family}".encode()).hexdigest()[:8], 16
    )
    random_gen = torch.Generator(device="cpu").manual_seed(family_seed)
    candidates = _unit_batch(candidate_count, hidden, random_gen, torch_device)
    candidate_labels = [f"random-{family_seed}-{i}" for i in range(candidate_count)]
    used_labels: set[str] = set()
    used_hashes: set[str] = set()
    extremes_cache = {}
    py_rng = random.Random(family_seed)
    rows = []
    control_specs = [(t, side) for t in targets for side in ("low", "high")]
    for target, side in control_specs:
        selected = set(_target_keys(target["mode"], target["series"], masks, grams))
        selected_keys = tuple(key for key in gram_keys if key in selected)
        score_matrix = _gram_scores(candidates, grams, selected_keys)
        desired = _desired_ratio(side, py_rng)
        label, _, record = _select_one(
            family,
            target,
            side,
            candidates,
            candidate_labels,
            score_matrix,
            grams,
            matrices,
            selected,
            used_labels,
            desired,
            used_hashes,
            extremes_cache,
        )
        rows.append(record)
        ratio = record["d2"]["norm"] / target["target"]
        print(
            f"{family}: {record['variant']} series={record['series']} d2.norm={record['d2']['norm']:.8f} target={target['target']:.8f} ratio={ratio:.4f} seed={label}",
            flush=True,
        )

    if len(rows) != 12 or len({r["sha256"] for r in rows}) != 12:
        raise RuntimeError(f"{family}: expected 12 controls with unique hashes")
    if len({r["variant"] for r in rows}) != 4 or any(
        sum(r["variant"] == v for r in rows) != 3
        for v in ("RA_low", "RA_high", "RS_low", "RS_high")
    ):
        raise RuntimeError(f"{family}: unexpected control variant counts")
    # Ensure every random control remains strictly on its requested side of its A/S target.
    for row in rows:
        mode = "A" if row["variant"].startswith("RA") else "S"
        target = next(
            t["target"]
            for t in targets
            if t["mode"] == mode and t["series"] == row["series"]
        )
        side = "low" if row["variant"].endswith("low") else "high"
        if not _norm_in_band(row["d2"]["norm"], target, side):
            raise RuntimeError(
                f"{family} {row['variant']} series={row['series']} failed final bracket"
            )
    return rows


def run_family(
    root: Path,
    family: str,
    *,
    device: str = "cpu",
    seed: int = BASE_SEED,
    candidate_count: int = INITIAL_CANDIDATES,
) -> list[dict]:
    output = root / "results/detector/bracket" / f"{family}.jsonl"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    rows = bracket_family(
        root, family, device=device, seed=seed, candidate_count=candidate_count
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{family}: 12 controls saved to {output.relative_to(root)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=FAMILIES,
        action="append",
        help="repeatable; default all five",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--candidate-count", type=int, default=INITIAL_CANDIDATES)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.root.resolve()
    for family in args.family or FAMILIES:
        run_family(
            root,
            family,
            device=args.device,
            seed=args.seed,
            candidate_count=args.candidate_count,
        )


if __name__ == "__main__":
    main()
