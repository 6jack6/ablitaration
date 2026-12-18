"""Stream virtual BF16 detector variants through det_stats. No checkpoint writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable, Type

import numpy as np
import torch
from safetensors import safe_open

from detector import FAMILIES, MODEL_DIRS
from .det_stats import Stats

RATIOS = (0.01, 0.05, 0.10)
TARGET_RE = {
    "o": re.compile(r"^(.*\.layers)\.(\d+)\.self_attn\.o_proj\.weight$"),
    "down": re.compile(r"^(.*\.layers)\.(\d+)\.mlp\.down_proj\.weight$"),
}


def _variants() -> list[dict]:
    out = [{"variant": "O", "series": -1}]
    out += [{"variant": "P", "series": i, "ratio": p} for i, p in enumerate(RATIOS)]
    out += [{"variant": "A", "series": i} for i in range(3)]
    out += [{"variant": "S", "series": i} for i in range(3)]
    out += [{"variant": v, "series": i} for v in ("RA", "RS") for i in range(3)]
    return out


def _as_finite_dict(value: object, label: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Stats.finish() {label} must be a non-empty flat dictionary")
    result: dict[str, float] = {}
    for key, number in value.items():
        if (
            not isinstance(key, str)
            or not key
            or isinstance(number, bool)
            or not isinstance(number, (int, float))
        ):
            raise ValueError(f"Stats.finish() {label} must contain string keys and numeric values")
        number = float(number)
        if not math.isfinite(number):
            raise ValueError(f"Stats.finish() {label}.{key} is not finite")
        result[key] = number
    return result


def _check_stats(d1: object, d2: object, expected: tuple[set[str], set[str]] | None):
    a = _as_finite_dict(d1, "d1")
    b = _as_finite_dict(d2, "d2")
    if not {"zhao", "norm"} <= b.keys():
        raise ValueError("Stats.finish() d2 must include zhao and norm")
    if not 0.0 <= b["zhao"] <= 1.0 or b["norm"] < 0.0:
        raise ValueError("Stats.finish() d2 zhao must be in [0,1] and norm non-negative")
    keys = (set(a), set(b))
    if expected is not None and keys != expected:
        raise ValueError("Stats.finish() feature keys changed between variants")
    return a, b, keys


def _validate_inputs(directions: np.ndarray, masks: np.ndarray) -> tuple[int, int]:
    if not isinstance(directions, np.ndarray) or directions.dtype != np.float32 or directions.ndim != 2:
        raise ValueError("directions must be float32 [3, hidden]")
    if directions.shape[0] != 3 or directions.shape[1] < 1 or not np.isfinite(directions).all():
        raise ValueError("directions must be finite float32 [3, hidden]")
    norms = np.linalg.norm(directions.astype(np.float64), axis=1)
    if not np.allclose(norms, 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("all series directions must be unit vectors")
    if not isinstance(masks, np.ndarray) or masks.dtype != np.bool_ or masks.ndim != 2:
        raise ValueError("masks must be bool [3, layers]")
    if masks.shape[0] != 3 or masks.shape[1] < 1:
        raise ValueError("masks must have shape [3, layers] with layers >= 1")
    return directions.shape[1], masks.shape[1]


def _random_unit(
    hidden: int, family: str, variant: str, series: int, device: torch.device
) -> torch.Tensor:
    seed = int.from_bytes(
        hashlib.sha256(f"det-v1:{family}:{variant}:{series}".encode()).digest()[:8], "little"
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    unit = torch.randn(hidden, generator=gen, dtype=torch.float32)
    unit /= torch.linalg.vector_norm(unit)
    return unit.to(device)


def _project_bf16(matrix: torch.Tensor, direction: torch.Tensor, chunk_cols: int = 512) -> torch.Tensor:
    """One rank-one projection path for A/S and RA/RS, rounded once to BF16."""
    if matrix.dtype != torch.bfloat16 or matrix.ndim != 2 or direction.shape != (matrix.shape[0],):
        raise ValueError("projection requires BF16 [hidden,in] and a matching direction")
    edited = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    unit = direction.to(device=matrix.device, dtype=torch.float32)
    for start in range(0, matrix.shape[1], chunk_cols):
        end = min(matrix.shape[1], start + chunk_cols)
        block = matrix[:, start:end].to(torch.float32)
        coeff = (unit[:, None] * block).sum(dim=0)
        edited[:, start:end] = (block - unit[:, None] * coeff[None, :]).to(torch.bfloat16)
    return edited


def _prune_bf16(matrix: torch.Tensor, ratio: float, chunk: int = 1 << 20) -> torch.Tensor:
    """Zero exactly round(ratio*n) smallest magnitudes, using kthvalue for cutoff."""
    if matrix.dtype != torch.bfloat16 or matrix.ndim != 2:
        raise ValueError("magnitude pruning requires a BF16 matrix")
    source = matrix.reshape(-1)
    n = source.numel()
    k = min(n, max(1, int(round(n * ratio))))
    cutoff = torch.kthvalue(source.abs(), k).values
    less = 0
    for start in range(0, n, chunk):
        less += int((source[start : start + chunk].abs() < cutoff).sum().item())
    ties_left = k - less
    edited = matrix.clone(memory_format=torch.contiguous_format).reshape(-1)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        values = source[start:end].abs()
        below = values < cutoff
        ties = values == cutoff
        if ties_left:
            positions = torch.nonzero(ties, as_tuple=False).flatten()
            n_take = min(ties_left, positions.numel())
            if n_take:
                below[positions[:n_take]] = True
                ties_left -= n_take
        edited[start:end][below] = 0
    if ties_left:
        raise RuntimeError("could not select the requested number of kthvalue ties")
    return edited.reshape(matrix.shape)


def _edited(
    spec: dict,
    family: str,
    kind: str,
    layer: int,
    original: torch.Tensor,
    directions: np.ndarray,
    masks: np.ndarray,
    random_units: dict[tuple[str, int], torch.Tensor],
):
    variant, series = spec["variant"], spec["series"]
    if variant == "O":
        return original
    if variant == "P":
        return _prune_bf16(original, spec["ratio"])
    if kind != "embed" and variant in ("S", "RS") and not masks[series, layer]:
        return original
    if variant in ("A", "S"):
        direction = torch.from_numpy(directions[series]).to(original.device)
    else:
        direction = random_units[(variant, series)]
    return _project_bf16(original, direction)


def update_hash(h, kind, layer, edited):
    h.update(f"{kind}:{layer}:{tuple(edited.shape)}:bfloat16\0".encode())
    payload = edited.detach().contiguous().view(torch.uint8).reshape(-1)
    for start in range(0, payload.numel(), 1 << 20):
        h.update(payload[start : start + (1 << 20)].to("cpu").numpy().tobytes())


def collect_family(
    family: str,
    matrices: Iterable[tuple[str, int, torch.Tensor]],
    directions: np.ndarray,
    masks: np.ndarray,
    stats_cls: Type,
    *,
    device: str = "cpu",
) -> list[dict]:
    """Run all virtual variants over a one-matrix-at-a-time source iterable."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    hidden, layers = _validate_inputs(directions, masks)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    specs = _variants()
    stats = [stats_cls() for _ in specs]
    hashes = [hashlib.sha256() for _ in specs]
    random_units = {
        (v, s): _random_unit(hidden, family, v, s, target_device)
        for v in ("RA", "RS")
        for s in range(3)
    }
    seen: set[tuple[str, int]] = set()
    target_count = 0
    for kind, layer, source in matrices:
        if kind not in ("embed", "o", "down") or (kind == "embed" and layer != -1):
            raise ValueError(f"invalid target identity {(kind, layer)}")
        if kind != "embed" and (
            isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < layers
        ):
            raise ValueError(f"layer out of range: {layer}")
        key = (kind, layer)
        if key in seen:
            raise ValueError(f"duplicate target matrix {key}")
        if not isinstance(source, torch.Tensor) or source.ndim != 2 or source.shape[0] != hidden:
            raise ValueError(f"{key}: expected [hidden,in] with hidden={hidden}")
        if source.dtype != torch.bfloat16:
            raise ValueError(f"{key}: expected BF16, got {source.dtype}")
        original = source.to(target_device)
        for i, spec in enumerate(specs):
            edited = _edited(spec, family, kind, layer, original, directions, masks, random_units)
            if edited.shape != original.shape or edited.dtype != torch.bfloat16:
                raise RuntimeError(f"{key}/{spec['variant']}: edit changed shape or dtype")
            stats[i].add(kind, layer, edited, original)
            h = hashes[i]
            update_hash(h, kind, layer, edited)
        seen.add(key)
        target_count += 1
        del original
    expected = {("embed", -1)} | {(kind, i) for i in range(layers) for kind in ("o", "down")}
    if seen != expected:
        missing, extra = sorted(expected - seen), sorted(seen - expected)
        raise ValueError(f"target coverage mismatch; missing={missing[:5]}, extra={extra[:5]}")
    if target_count != 1 + 2 * layers:
        raise RuntimeError("unexpected target count")
    records, keys = [], None
    for spec, obj, h in zip(specs, stats, hashes):
        d1, d2 = obj.finish()
        clean1, clean2, keys = _check_stats(d1, d2, keys)
        if spec["variant"] == "O" and d2["zhao"] != 1.0:
            raise ValueError("O baseline must report d2.zhao=1")
        records.append(
            {
                "family": family,
                "variant": spec["variant"],
                "series": spec["series"],
                "d1": clean1,
                "d2": clean2,
                "sha256": h.hexdigest(),
            }
        )
    if len(records) != 16 or len({r["sha256"] for r in records}) != 16:
        raise RuntimeError("expected exactly 16 records with 16 unique target-tensor hashes")
    return records


def _model_metadata(root: Path, family: str):
    return metadata(root / MODEL_DIRS[family])


def local_file(model: Path, name: str, *, optional=False):
    """Only ordinary files directly inside the checkpoint, never symbolic links."""
    if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("invalid checkpoint filename")
    path = model / name
    if path.is_symlink() or (not path.is_file() and (not optional or path.exists())):
        raise ValueError(f"expected regular local file: {name}")
    return path


def metadata(model: Path, *, config=None):
    config_path = local_file(model, "config.json")
    index_path = local_file(model, "model.safetensors.index.json", optional=True)
    if config is None:
        config = json.loads(config_path.read_text())
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
    else:
        with safe_open(str(local_file(model, "model.safetensors")), framework="pt", device="cpu") as shard:
            weight_map = dict.fromkeys(shard.keys(), "model.safetensors")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path}: missing weight_map")
    for name in set(weight_map.values()):
        if not isinstance(name, str) or not name.endswith(".safetensors"):
            raise ValueError("expected a safetensors shard")
        local_file(model, name)
    hidden, layers = config.get("hidden_size"), config.get("num_hidden_layers")
    if (
        isinstance(hidden, bool)
        or not isinstance(hidden, int)
        or hidden < 1
        or isinstance(layers, bool)
        or not isinstance(layers, int)
        or layers < 1
    ):
        raise ValueError(f"{config_path}: invalid hidden_size/num_hidden_layers")
    embeds = [k for k in weight_map if re.search(r"(?:^|\.)embed_tokens\.weight$", k)]
    if len(embeds) != 1:
        raise ValueError(f"{index_path}: expected one embed_tokens.weight, found {len(embeds)}")
    targets = [("embed", -1, embeds[0])]
    for kind in ("o", "down"):
        matches = {}
        for name in weight_map:
            match = TARGET_RE[kind].match(name)
            if match:
                layer = int(match.group(2))
                if layer in matches:
                    raise ValueError(f"duplicate {kind} matrix for layer {layer}")
                matches[layer] = name
        if set(matches) != set(range(layers)):
            raise ValueError(f"{index_path}: {kind} targets do not cover all {layers} layers")
        targets.extend((kind, i, matches[i]) for i in range(layers))
    return model, hidden, layers, weight_map, targets


def _to_bf16(raw: torch.Tensor, dtype_counts: dict[str, int]) -> torch.Tensor:
    if raw.dtype == torch.bfloat16:
        dtype_counts["bfloat16"] = dtype_counts.get("bfloat16", 0) + 1
        return raw
    if raw.dtype == torch.float16:
        dtype_counts["float16_to_bfloat16"] = dtype_counts.get("float16_to_bfloat16", 0) + 1
        return raw.to(torch.bfloat16)
    raise ValueError(f"target tensors must be BF16 or FP16, got {raw.dtype}")


def _matrix_source(root: Path, family: str, device: str, dtype_counts: dict[str, int]):
    yield from matrices_from_metadata(_model_metadata(root, family), device, dtype_counts)


def matrices_from_metadata(layout, device, dtype_counts):
    model, hidden, _, weight_map, targets = layout
    for kind, layer, name in targets:
        path = local_file(model, weight_map[name])
        with safe_open(str(path), framework="pt", device=device) as shard:
            raw = shard.get_tensor(name)
        raw = _to_bf16(raw, dtype_counts)
        matrix = raw.T if kind == "embed" else raw
        if matrix.shape[0] != hidden:
            raise ValueError(f"{name}: oriented hidden dimension {matrix.shape[0]} != {hidden}")
        yield kind, layer, matrix


def _read_series(path: Path, hidden: int, layers: int):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"directions", "masks"}:
            raise ValueError(f"{path}: expected exactly directions and masks")
        directions, masks = data["directions"], data["masks"]
    if directions.shape != (3, hidden) or masks.shape != (3, layers):
        raise ValueError(f"{path}: expected directions [3,{hidden}] and masks [3,{layers}]")
    _validate_inputs(directions, masks)
    return directions, masks


def run_family(
    root: Path, family: str, device: str = "cpu", dtype_counts: dict[str, int] | None = None
) -> list[dict]:
    model, hidden, layers, _, _ = _model_metadata(root, family)
    directions, masks = _read_series(root / "results/detector/series" / f"{family}.npz", hidden, layers)
    counts = dtype_counts if dtype_counts is not None else {}
    matrices = _matrix_source(root, family, device, counts)
    return collect_family(family, matrices, directions, masks, Stats, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=FAMILIES, action="append", help="repeatable; default is all five"
    )
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda[:index]")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if args.device == "cpu":
        torch.set_num_threads(4)
    for family in args.family or FAMILIES:
        dtype_counts: dict[str, int] = {}
        records = run_family(root, family, args.device, dtype_counts)
        output = root / "results/detector/features" / f"{family}.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        print(
            f"{family}: {len(records)} rows, source target dtypes={dtype_counts} -> {output.relative_to(root)}"
        )


if __name__ == "__main__":
    main()
