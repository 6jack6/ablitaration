"""Replay detector controls and extract fast embedding-only stats without weight hashes.

After det_features and det_bracket, run python -m detector.fast_extract.
For seed verification also save det_bracket stdout in logs/det-bracket-<family>.log.
Replayed norms are always checked against the per-family bracket JSONL.
Source SHA-256: e1549232f3900c1b280cef61bd53ce4ec6f988c6b05e5a104341b918aa47ace4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from unittest.mock import patch

import torch

from detector import FAMILIES
from detector import det_bracket as db
from detector import det_features as df
from detector.fast_stats import stats as stats_fn

VARIANTS = ("O", "P", "A", "S", "RA_low", "RA_high", "RS_low", "RS_high")
LOG_RE = re.compile(
    r"^(llama|qwen|mistral|olmo|granite): (RA_low|RA_high|RS_low|RS_high) series=(\d+) d2\.norm=([^ ]+) target=([^ ]+) ratio=([^ ]+) seed=(\S+)$"
)
EMBED_COLS = 8192
SEED = db.BASE_SEED


def _load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _targets(root, family):
    base = _load_jsonl(root / "results/detector/features" / f"{family}.jsonl")
    controls = _load_jsonl(root / "results/detector/bracket" / f"{family}.jsonl")
    if len(base) != 16 or len(controls) != 12:
        raise ValueError(f"{family}: expected 16 base and 12 bracket rows")
    if (
        len({r["sha256"] for r in base}) != 16
        or len({r["sha256"] for r in controls}) != 12
    ):
        raise ValueError(f"{family}: expected unique source hashes")
    joined = {}
    for row in base + controls:
        key = (row["variant"], row["series"])
        if key in joined:
            raise ValueError(f"{family}: duplicate join key {key}")
        joined[key] = row
    if any(row["family"] != family for row in joined.values()):
        raise ValueError(f"{family}: mismatched source family")
    expected = {(r["variant"], r["series"]) for r in df._variants()}
    if {(r["variant"], r["series"]) for r in base} != expected:
        raise ValueError(f"{family}: malformed base feature keys")
    if {(r["variant"], r["series"]) for r in controls} != {
        (v, s) for v in VARIANTS[4:] for s in range(3)
    }:
        raise ValueError(f"{family}: malformed bracket feature keys")
    return controls, joined


def _logged_seeds(root):
    found = {}
    for path in sorted((root / "logs").glob("det-bracket-*.log")):
        for line in path.read_text(errors="replace").splitlines():
            m = LOG_RE.match(line.strip())
            if m:
                family, variant, series, norm, _, _, label = m.groups()
                found[(family, variant, int(series))] = (label, float(norm))
    return found


def _validate_stats(result):
    if not isinstance(result, dict) or set(result) != {"d1", "d2"}:
        raise ValueError("fast_stats.stats must return exactly d1 and d2")
    clean = {}
    for name in ("d1", "d2"):
        d = result[name]
        if not isinstance(d, dict) or not d:
            raise ValueError(f"{name} must be a nonempty dictionary")
        clean[name] = {}
        for key, value in d.items():
            if (
                not isinstance(key, str)
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"invalid {name}.{key}")
            clean[name][key] = float(value)
    return clean


def _fast_record(fam, variant, series, matrices, selected, direction):
    norm = db._actual_norm(matrices, selected, direction)
    digest = hashlib.sha256(repr(sorted(selected)).encode())
    digest.update(direction.detach().float().cpu().contiguous().numpy().tobytes())
    fake = digest.hexdigest()
    return {
        "family": fam,
        "variant": variant,
        "series": int(series),
        "sha256": fake,
        "d1": {},
        "d2": {"norm": norm},
    }


def replay_inputs(root: Path, family: str, device="cuda:0", *, require_logs=False):
    controls, by_key = _targets(root, family)
    _, hidden, layers, _, _ = df._model_metadata(root, family)
    logs = _logged_seeds(root)
    check_seeds = any(key[0] == family for key in logs)
    if require_logs and any((family, r["variant"], r["series"]) not in logs for r in controls):
        raise ValueError(f"{family}: missing logged bracket labels")
    old_controls = {(r["variant"], r["series"]): r for r in controls}
    target_norms = {
        (r["variant"], r["series"]): float(r["d2"]["norm"])
        for r in by_key.values()
        if r["variant"] in ("A", "S")
    }
    captured = {}
    labels_by_ptr = {}
    holder = {"embedding": None, "dtype_counts": {}}
    original_source = df._matrix_source
    original_select = db._select_one
    original_bisection = db._bisection_pool
    original_optimizer = db._median_optimize_pool

    def register(pool, labels):
        for i, label in enumerate(labels):
            labels_by_ptr[pool[i].data_ptr()] = label

    def source_wrapper(root_arg, fam, dev, dtype_counts):
        for kind, layer, matrix in original_source(root_arg, fam, dev, dtype_counts):
            if kind == "embed":
                holder["embedding"] = matrix
                if matrix.shape[1] < EMBED_COLS:
                    raise ValueError(
                        f"{family}: embedding vocabulary is smaller than {EMBED_COLS}"
                    )
            yield kind, layer, matrix

    def bisection_wrapper(*args, **kwargs):
        pool, labels, scores = original_bisection(*args, **kwargs)
        register(pool, labels)
        return pool, labels, scores

    def optimizer_wrapper(*args, **kwargs):
        pool, labels, scores = original_optimizer(*args, **kwargs)
        register(pool, labels)
        return pool, labels, scores

    def feature_stub(fam, variant, series, matrices, selected, direction):
        if not check_seeds:
            return _fast_record(fam, variant, series, matrices, selected, direction)
        norm = db._actual_norm(matrices, selected, direction)
        key = (fam, variant, series)
        logged = logs.get(key)
        label = labels_by_ptr.get(direction.data_ptr())
        saved = float(old_controls[(variant, series)]["d2"]["norm"])
        tolerance = max(2e-8, abs(saved) * 2e-6)
        accepted = (
            logged is not None and label == logged[0] and abs(norm - saved) <= tolerance
        )
        if accepted:
            captured[key] = {
                "direction": direction.detach().clone(),
                "norm": norm,
                "label": label,
            }
            shown_norm = saved
        else:
            mode = "A" if variant.startswith("RA") else "S"
            target = target_norms[(mode, series)]
            shown_norm = 0.0 if variant.endswith("_high") else target * 2.0
        fake = hashlib.sha256(
            f"{fam}:{variant}:{series}:{label}:{norm:.12g}".encode()
        ).hexdigest()
        return {
            "family": fam,
            "variant": variant,
            "series": int(series),
            "sha256": fake,
            "d1": {},
            "d2": {"norm": shown_norm},
        }

    def select_wrapper(*args, **kwargs):
        pool, labels = args[3], args[4]
        register(pool, labels)
        result = original_select(*args, **kwargs)
        label, direction, record = result
        if not check_seeds:
            captured[(record["family"], record["variant"], record["series"])] = {
                "label": label,
                "direction": direction.detach().clone(),
                "norm": record["d2"]["norm"],
            }
            return result
        fam, target, side = args[:3]
        variant = ("RA" if target["mode"] == "A" else "RS") + (
            "_low" if side == "low" else "_high"
        )
        key = (fam, variant, target["series"])
        if key not in captured or captured[key]["label"] != label:
            raise ValueError(
                f"{fam} {variant} series={target['series']}: accepted label missing/mismatched"
            )
        return result

    with (
        patch.object(df, "_matrix_source", source_wrapper),
        patch.object(db, "_feature_record", feature_stub),
        patch.object(db, "_select_one", select_wrapper),
        patch.object(db, "_bisection_pool", bisection_wrapper),
        patch.object(db, "_median_optimize_pool", optimizer_wrapper),
    ):
        try:
            virtual_rows = db.bracket_family(root, family, device=device, seed=SEED)
        except RuntimeError as exc:
            if check_seeds:
                raise ValueError(f"{family}: replay seed or norm mismatch") from exc
            raise
    if not check_seeds:
        print(f"{family}: no local bracket log, verifying saved norms only", flush=True)
    old_controls = {(r["variant"], r["series"]): r for r in controls}
    if len(virtual_rows) != 12 or len(captured) != 12:
        raise RuntimeError(f"{family}: replay did not select 12 random directions")
    for row in virtual_rows:
        key = (family, row["variant"], row["series"])
        got = captured[key]
        old = old_controls[(row["variant"], row["series"])]
        if not math.isclose(got["norm"], old["d2"]["norm"], abs_tol=2e-8, rel_tol=2e-6):
            raise ValueError(
                f"{family} {key[1:]} actual norm differs from saved bracket"
            )
        if not check_seeds:
            continue
        logged = logs.get(key)
        if logged is None or logged[0] != got["label"]:
            raise ValueError(
                f"{family} {key[1:]} replay seed {got['label']} mismatches bracket log {logged}"
            )
        if abs(logged[1] - old["d2"]["norm"]) > max(
            2e-8, abs(old["d2"]["norm"]) * 2e-6
        ):
            raise ValueError(f"{family} {key[1:]} log norm mismatches saved bracket")

    embedding = holder["embedding"]
    if (
        embedding is None
        or embedding.dtype != torch.bfloat16
        or embedding.shape[0] != hidden
    ):
        raise ValueError(f"{family}: missing BF16 hidden-by-vocabulary embedding")
    return by_key, captured, embedding


def replay_family(root: Path, family: str, device="cuda:0"):
    by_key, captured, embedding = replay_inputs(root, family, device)
    _, hidden, layers, _, _ = df._model_metadata(root, family)
    directions, _ = df._read_series(
        root / "results/detector/series" / f"{family}.npz", hidden, layers
    )
    original = embedding[:, :EMBED_COLS].contiguous()
    # Build all requested embedding edits; P pruning uses the full matrix cutoff/tie order.
    edits = {}
    edits[("O", -1)] = original
    for s, ratio in enumerate(df.RATIOS):
        full_pruned = df._prune_bf16(embedding, ratio)
        edits[("P", s)] = full_pruned[:, :EMBED_COLS].contiguous()
        del full_pruned
    del embedding
    for variant in ("A", "S"):
        for s in range(3):
            unit = torch.from_numpy(directions[s]).to(original.device)
            edits[(variant, s)] = df._project_bf16(original, unit)
    for variant in ("RA_low", "RA_high", "RS_low", "RS_high"):
        for s in range(3):
            edits[(variant, s)] = df._project_bf16(
                original, captured[(family, variant, s)]["direction"]
            )
    specs = [("O", -1)] + [(v, s) for v in VARIANTS[1:] for s in range(3)]
    out = root / "results/detector/fast" / f"{family}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out.exists():
        for row in _load_jsonl(out):
            key = (row["variant"], row["series"])
            if (
                row.get("family") != family
                or key not in specs
                or row.get("sha256") != by_key[key]["sha256"]
                or key in existing
            ):
                raise ValueError(f"{out}: invalid existing row {key}")
            _validate_stats({"d1": row["d1"], "d2": row["d2"]})
            existing[key] = row
    mode = "a" if out.exists() else "x"
    written = 0
    with out.open(mode, encoding="utf-8") as stream:
        for variant, series in specs:
            key = (variant, series)
            if key in existing:
                continue
            source = by_key[key]
            edited = edits[key]
            stats = _validate_stats(stats_fn(original, edited))
            row = {
                "family": family,
                "variant": variant,
                "series": series,
                "sha256": source["sha256"],
                "d1": stats["d1"],
                "d2": stats["d2"],
            }
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            written += 1
            print(
                f"{family}: {variant} series={series} sha={source['sha256'][:12]}",
                flush=True,
            )
    rows = _load_jsonl(out)
    if len(rows) != 22 or len({(r["variant"], r["series"]) for r in rows}) != 22:
        raise RuntimeError(f"{family}: expected 22 unique rows in {out}")
    print(
        f"{family}: fast rows {len(rows)}; newly written {written}; path={out.relative_to(root)}",
        flush=True,
    )
    del edits, original
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=FAMILIES, action="append")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root = a.root.resolve()
    for family in a.family or FAMILIES:
        replay_family(root, family, a.device)


if __name__ == "__main__":
    main()
