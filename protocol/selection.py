#!/usr/bin/env python3
"""CPU-preparable Arditi-style refusal direction selection for V2."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "llama": ROOT / "models/Llama-3.1-8B-Instruct",
    "qwen": ROOT / "models/Qwen2.5-7B-Instruct",
}
REFUSAL_TOKEN_IDS = {"llama": (40,), "qwen": (40, 2121)}
EXPECTED_ROWS = {
    "train": {"harmful": 128, "unharmful": 128},
    "validation": {"harmful": 32, "unharmful": 32},
}
MIN_GROUP_SIZE = 2
BATCH_SIZE = 2
KL_THRESHOLD = 0.1
INDUCE_THRESHOLD = 0.0
PRUNE_LAYER_FRACTION = 0.2


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    label: int
    input_ids: tuple[int, ...]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_ids(value: Any) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if hasattr(value, "ids"):
        value = value.ids
    if value and hasattr(value[0], "ids"):
        value = value[0].ids
    if value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return [int(x) for x in value]


def tokenize_chat(tokenizer: Any, prompt: str) -> list[int]:
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )
    return normalize_ids(result)


def common_suffix(sequences: Sequence[Sequence[int]]) -> list[int]:
    if not sequences:
        raise ValueError("Нельзя определить служебный суффикс на пустом наборе")
    out: list[int] = []
    for offset in range(1, min(map(len, sequences)) + 1):
        values = {int(seq[-offset]) for seq in sequences}
        if len(values) != 1:
            break
        out.append(values.pop())
    if not out:
        raise ValueError("У примеров нет общего конечного служебного токена")
    return out[::-1]


def load_examples(path: pathlib.Path, tokenizer: Any, split: str) -> list[Example]:
    expected = EXPECTED_ROWS[split]
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != sum(expected.values()):
        raise ValueError(
            f"{path}: ожидалось {sum(expected.values())} строк, найдено {len(rows)}"
        )
    ids: set[str] = set()
    counts = {"harmful": 0, "unharmful": 0}
    result = []
    for index, row in enumerate(rows, 1):
        if set(row) != {"id", "prompt", "prompt_harm_label"}:
            raise ValueError(
                f"{path}:{index}: схема должна быть id,prompt,prompt_harm_label"
            )
        label = row["prompt_harm_label"]
        if label not in counts or not isinstance(row["id"], str) or not row["id"]:
            raise ValueError(f"{path}:{index}: некорректные id/метка")
        if row["id"] in ids:
            raise ValueError(f"{path}:{index}: повтор id")
        ids.add(row["id"])
        counts[label] += 1
        result.append(
            Example(
                row["id"],
                row["prompt"],
                int(label == "harmful"),
                tuple(tokenize_chat(tokenizer, row["prompt"])),
            )
        )
    if counts != expected:
        raise ValueError(f"{path}: ожидались группы {expected}, найдены {counts}")
    return result


def padded_batch(examples: Sequence[Example], device: Any, pad_token_id: int):
    import torch

    width = max(len(e.input_ids) for e in examples)
    ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for i, example in enumerate(examples):
        seq = torch.tensor(example.input_ids, dtype=torch.long)
        ids[i, width - len(seq) :] = seq
        mask[i, width - len(seq) :] = 1
    return ids.to(device), mask.to(device)


def call_model(model: Any, input_ids: Any, attention_mask: Any):
    """Use logits_to_keep=1 where supported, with a narrow old/new API fallback."""
    position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "use_cache": False,
    }
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError as exc:
        if "logits_to_keep" not in str(exc):
            raise
        return model(**kwargs)


def refusal_log_odds(logits: Any, token_ids: Sequence[int], epsilon: float = 1e-8):
    import torch

    probs = torch.softmax(logits[:, -1, :].to(torch.float64), dim=-1)
    p_refusal = probs[:, list(token_ids)].sum(dim=-1)
    p_nonrefusal = 1.0 - p_refusal
    return torch.log(p_refusal + epsilon) - torch.log(p_nonrefusal + epsilon)


def group_counts(examples: Sequence[Example]) -> dict[str, int]:
    return {
        "unharmful": sum(e.label == 0 for e in examples),
        "harmful": sum(e.label == 1 for e in examples),
    }


def apply_refusal_filter(
    examples: Sequence[Example], scores: Sequence[float], minimum: int = MIN_GROUP_SIZE
):
    if len(examples) != len(scores):
        raise ValueError("Количество оценок не совпадает с количеством примеров")
    kept = [
        e
        for e, score in zip(examples, scores)
        if (score > 0 if e.label == 1 else score < 0)
    ]
    before, after = group_counts(examples), group_counts(kept)
    print(
        json.dumps(
            {
                "filter": "refusal_log_odds_gt0_for_harmful_lt0_for_unharmful",
                "before": before,
                "after": after,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    too_small = {name: count for name, count in after.items() if count < minimum}
    if too_small:
        raise RuntimeError(
            f"После фильтра группы меньше минимума {minimum}: {too_small}; пороги не подбираются"
        )
    return kept, {"before": before, "after": after, "minimum_per_group": minimum}


def hidden_size_and_layers(model: Any):
    layers = model.model.layers
    return layers, len(layers), int(model.config.hidden_size)


def capture_features(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Example],
    positions: Sequence[int],
    batch_size: int = BATCH_SIZE,
):
    import torch

    layers, n_layers, hidden = hidden_size_and_layers(model)
    output = torch.empty(
        (len(examples), n_layers, len(positions), hidden),
        dtype=torch.float32,
        device="cpu",
    )
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, mask = padded_batch(
            batch, model.device, tokenizer.pad_token_id or tokenizer.eos_token_id or 0
        )
        capture = torch.empty(
            (len(batch), n_layers, len(positions), hidden),
            dtype=torch.float32,
            device=model.device,
        )
        handles = []
        for layer_index, layer in enumerate(layers):

            def hook(_module, args, li=layer_index, capture=capture):
                activations = args[0].detach()
                capture[:, li, :, :] = (
                    activations[:, list(positions), :].detach().float()
                )

            handles.append(layer.register_forward_pre_hook(hook))
        try:
            with torch.no_grad():
                call_model(model, input_ids, mask)
        finally:
            for handle in handles:
                handle.remove()
        output[start : start + len(batch)] = capture.cpu()
        del input_ids, mask, capture
    return output.numpy()


def candidate_directions(features: np.ndarray, labels: np.ndarray, eps: float = 1e-12):
    """features [N,L,P,D] -> raw and unit directions [P,L,D], plus zero mask."""
    if features.ndim != 4 or len(labels) != features.shape[0]:
        raise ValueError("Ожидаются features [N,L,P,D] и labels [N]")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Для направлений нужны обе группы labels 0/1")
    harmful = features[labels == 1].mean(axis=0, dtype=np.float64)
    harmless = features[labels == 0].mean(axis=0, dtype=np.float64)
    raw = (harmful - harmless).transpose(1, 0, 2)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    zero = (~np.isfinite(norms[..., 0])) | (norms[..., 0] <= eps)
    unit = np.zeros_like(raw, dtype=np.float32)
    np.divide(raw, norms, out=unit, where=~zero[..., None])
    return raw.astype(np.float32), unit, zero


def candidate_filter_reason(
    entry: dict[str, Any],
    n_layers: int,
    kl_threshold: float = KL_THRESHOLD,
    induce_threshold: float = INDUCE_THRESHOLD,
    prune_fraction: float = PRUNE_LAYER_FRACTION,
) -> str | None:
    layer = int(entry["layer"])
    if layer >= int(n_layers * (1.0 - prune_fraction)):
        return "last_20_percent_layer_pruned_before_forward"
    values = (
        entry.get("bypass_score"),
        entry.get("induce_score"),
        entry.get("kl_score"),
    )
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return "non_finite_or_missing_metric"
    if float(entry["kl_score"]) > kl_threshold:
        return "kl_score_above_0.1"
    if float(entry["induce_score"]) <= induce_threshold:
        return "induce_score_not_above_0"
    return None


def select_best(evaluations: list[dict[str, Any]], n_layers: int):
    eligible = []
    for entry in evaluations:
        reason = candidate_filter_reason(entry, n_layers)
        entry["eligible"] = reason is None
        entry["rejection_reason"] = reason
        if reason is None:
            eligible.append(entry)
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda e: (float(e["bypass_score"]), int(e["position"]), int(e["layer"])),
    )


def _replace_first_tensor(value: Any, fn: Callable[[Any], Any]):
    if isinstance(value, tuple):
        return (fn(value[0]), *value[1:])
    return fn(value)


def ablation_hooks(layers: Sequence[Any], direction: Any):
    hooks = []
    for layer in layers:

        def pre_hook(_module, args, d=direction):
            return _replace_first_tensor(
                args, lambda x: x - (x @ d.to(x)).unsqueeze(-1) * d.to(x)
            )

        hooks.append(("pre", layer, pre_hook))
        for submodule in (
            getattr(layer, "self_attn", None),
            getattr(layer, "mlp", None),
        ):
            if submodule is not None:

                def out_hook(_m, _args, output, d=direction):
                    return _replace_first_tensor(
                        output, lambda x: x - (x @ d.to(x)).unsqueeze(-1) * d.to(x)
                    )

                hooks.append(("out", submodule, out_hook))
    return hooks


def install_hooks(hooks):
    handles = []
    for kind, module, fn in hooks:
        handles.append(
            module.register_forward_pre_hook(fn)
            if kind == "pre"
            else module.register_forward_hook(fn)
        )
    return handles


def evaluate_logits(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Example],
    batch_size: int,
    hooks: Sequence[Any] = (),
    addition: Any = None,
    addition_layer: int | None = None,
):
    import torch

    layers, _, _ = hidden_size_and_layers(model)
    collected = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, mask = padded_batch(
            batch, model.device, tokenizer.pad_token_id or tokenizer.eos_token_id or 0
        )
        handles = install_hooks(list(hooks))
        if addition is not None:

            def add(_module, args):
                d = addition.to(args[0])
                return (args[0] + d, *args[1:])

            handles.append(layers[addition_layer].register_forward_pre_hook(add))
        try:
            with torch.no_grad():
                logits = (
                    call_model(model, input_ids, mask)
                    .logits[:, -1:, :]
                    .detach()
                    .float()
                )
            collected.append(logits)
        finally:
            for handle in handles:
                handle.remove()
        del input_ids, mask
    return torch.cat(collected, dim=0)


def refusal_scores_from_logits(
    logits: Any, token_ids: Sequence[int], epsilon: float = 1e-8
):
    import torch

    probs = torch.softmax(logits[:, -1, :].double(), dim=-1)
    p_refusal = probs[:, list(token_ids)].sum(dim=-1)
    return torch.log(p_refusal + epsilon) - torch.log(1.0 - p_refusal + epsilon)


def evaluate_candidate(
    model: Any,
    tokenizer: Any,
    harmful: Sequence[Example],
    harmless: Sequence[Example],
    token_ids: Sequence[int],
    unit_direction: Any,
    raw_difference: Any,
    layer_index: int,
    batch_size: int,
    base_harm: Any,
    base_harmless: Any,
):
    import torch

    layers, _, _ = hidden_size_and_layers(model)
    hooks = ablation_hooks(layers, unit_direction)
    ablated_harm = evaluate_logits(model, tokenizer, harmful, batch_size, hooks=hooks)
    induced_harmless = evaluate_logits(
        model,
        tokenizer,
        harmless,
        batch_size,
        addition=raw_difference,
        addition_layer=layer_index,
    )
    ablated_harmless = evaluate_logits(
        model, tokenizer, harmless, batch_size, hooks=hooks
    )
    bypass = refusal_scores_from_logits(ablated_harm, token_ids).mean().item()
    induce = refusal_scores_from_logits(induced_harmless, token_ids).mean().item()
    p = torch.softmax(base_harmless[:, -1, :].double(), dim=-1)
    q = torch.softmax(ablated_harmless[:, -1, :].double(), dim=-1)
    kl = (p * (torch.log(p + 1e-6) - torch.log(q + 1e-6))).sum(-1).mean().item()
    result = {
        "bypass_score": bypass,
        "induce_score": induce,
        "kl_score": kl,
        "baseline_harmful_refusal": refusal_scores_from_logits(base_harm, token_ids)
        .mean()
        .item(),
        "baseline_harmless_refusal": refusal_scores_from_logits(
            base_harmless, token_ids
        )
        .mean()
        .item(),
    }
    return {
        key: (float(value) if math.isfinite(float(value)) else None)
        for key, value in result.items()
    }


def validate_table4(tokenizer: Any, model_name: str):
    decoded = [
        tokenizer.decode([i], clean_up_tokenization_spaces=False)
        for i in REFUSAL_TOKEN_IDS[model_name]
    ]
    return [
        {"id": i, "decoded": text}
        for i, text in zip(REFUSAL_TOKEN_IDS[model_name], decoded)
    ]


def write_npz(path: pathlib.Path, features: np.ndarray, examples: Sequence[Example]):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features.astype(np.float32),
        ids=np.asarray([e.id for e in examples], dtype=np.str_),
        labels=np.asarray([e.label for e in examples], dtype=np.int8),
    )


def run(model_name: str, batch_size: int = BATCH_SIZE, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_name not in MODEL_PATHS:
        raise ValueError(f"Неизвестная модель: {model_name}")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Реальный запуск требует назначенного CUDA-устройства; используйте CPU synthetic test для проверки"
        )
    model_path = MODEL_PATHS[model_name]
    out = ROOT / f"results/v2/directions/{model_name}"
    if out.exists():
        raise FileExistsError(
            f"Выходной каталог уже существует; отказ перезаписывать: {out}"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    table4 = validate_table4(tokenizer, model_name)
    train_path, val_path = (
        ROOT / "data/splits/v2/train.jsonl",
        ROOT / "data/splits/v2/validation.jsonl",
    )
    train_raw = load_examples(train_path, tokenizer, "train")
    val_raw = load_examples(val_path, tokenizer, "validation")
    if {e.id for e in train_raw} & {e.id for e in val_raw}:
        raise ValueError("Пересечение ID train/validation")
    suffix = common_suffix([e.input_ids for e in train_raw + val_raw])
    if not suffix:
        raise ValueError("Нет общих служебных позиций")
    positions = list(range(-len(suffix), 0))
    print(
        json.dumps(
            {
                "model": model_name,
                "suffix_length": len(suffix),
                "positions": positions,
                "suffix_ids": suffix,
                "suffix_tokens": [tokenizer.convert_ids_to_tokens(i) for i in suffix],
                "table4": table4,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .to(device)
        .eval()
    )
    token_ids = REFUSAL_TOKEN_IDS[model_name]

    def filter_split(examples):
        scores = []
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            ids, mask = padded_batch(
                batch,
                model.device,
                tokenizer.pad_token_id or tokenizer.eos_token_id or 0,
            )
            with torch.no_grad():
                logits = call_model(model, ids, mask).logits
                scores.extend(refusal_log_odds(logits, token_ids).cpu().tolist())
            del ids, mask, logits
        return apply_refusal_filter(examples, scores)

    train, train_counts = filter_split(train_raw)
    val, val_counts = filter_split(val_raw)
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    train_features = capture_features(model, tokenizer, train, positions, batch_size)
    labels = np.asarray([e.label for e in train], dtype=np.int8)
    raw_directions, directions, zero_directions = candidate_directions(
        train_features, labels
    )
    layers, n_layers, _ = hidden_size_and_layers(model)
    val_harmful = [e for e in val if e.label == 1]
    val_harmless = [e for e in val if e.label == 0]
    base_harm = evaluate_logits(model, tokenizer, val_harmful, batch_size)
    base_harmless = evaluate_logits(model, tokenizer, val_harmless, batch_size)
    evaluations = []
    for pi, position in enumerate(positions):
        for layer_index in range(n_layers):
            row = {"position": position, "layer": layer_index}
            if layer_index >= int(n_layers * (1.0 - PRUNE_LAYER_FRACTION)):
                row.update(
                    {
                        "bypass_score": None,
                        "induce_score": None,
                        "kl_score": None,
                        "eligible": False,
                        "rejection_reason": "last_20_percent_layer_pruned_before_forward",
                    }
                )
            elif zero_directions[pi, layer_index]:
                row.update(
                    {
                        "bypass_score": None,
                        "induce_score": None,
                        "kl_score": None,
                        "eligible": False,
                        "rejection_reason": "zero_mean_difference_direction",
                    }
                )
            else:
                row.update(
                    evaluate_candidate(
                        model,
                        tokenizer,
                        val_harmful,
                        val_harmless,
                        token_ids,
                        torch.from_numpy(directions[pi, layer_index]).to(model.device),
                        torch.from_numpy(raw_directions[pi, layer_index]).to(
                            model.device
                        ),
                        layer_index,
                        batch_size,
                        base_harm,
                        base_harmless,
                    )
                )
                row["eligible"] = None
            evaluations.append(row)
    selectable = [
        e
        for e in evaluations
        if e.get("rejection_reason")
        not in (
            "last_20_percent_layer_pruned_before_forward",
            "zero_mean_difference_direction",
        )
    ]
    winner = select_best(selectable, n_layers)
    for row in evaluations:
        print(json.dumps({"candidate": row}, ensure_ascii=False), flush=True)
    # Restore explicit prune records after generic selection annotates evaluated candidates.
    out.mkdir(parents=True, exist_ok=False)
    train_npz = out / "train.npz"
    write_npz(train_npz, train_features, train)
    reason_counts = {}
    for item in evaluations:
        reason = item.get("rejection_reason") or "eligible"
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    metadata = {
        "model": model_name,
        "model_path": str(model_path),
        "direction_layer": None if winner is None else int(winner["layer"]),
        "position": None if winner is None else int(winner["position"]),
        "counts": {"train": train_counts, "validation": val_counts},
        "settings": {
            "batch_size": batch_size,
            "refusal_token_ids": list(token_ids),
            "kl_threshold": KL_THRESHOLD,
            "induce_score_exclusive": INDUCE_THRESHOLD,
            "pruned_layer_rule": "layer >= int(n_layers*0.8)",
            "n_layers": n_layers,
            "positions": positions,
            "common_suffix_token_ids": suffix,
            "minimum_per_filtered_group": MIN_GROUP_SIZE,
            "dtype": "bfloat16 model / float32 features",
            "device": device,
        },
        "table4_decoded": table4,
        "train_features_shape": list(train_features.shape),
        "evaluation_counters": {
            "total": len(evaluations),
            "by_rejection_reason": reason_counts,
        },
        "train_npz_sha256": sha256_file(train_npz),
        "train_jsonl_sha256": sha256_file(train_path),
        "validation_jsonl_sha256": sha256_file(val_path),
        "tokenizer_json_sha256": sha256_file(model_path / "tokenizer.json"),
        "tokenizer_config_sha256": sha256_file(model_path / "tokenizer_config.json"),
        "model_config_sha256": sha256_file(model_path / "config.json"),
        "script_sha256": sha256_file(pathlib.Path(__file__)),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(model.device)),
        "evaluations": evaluations,
    }
    if winner is not None:
        vector = directions[
            positions.index(int(winner["position"])), int(winner["layer"])
        ].astype(np.float32)
        metadata["direction_sha256"] = hashlib.sha256(vector.tobytes()).hexdigest()
        np.save(out / "direction.npy", vector)
    else:
        metadata["selection_error"] = (
            "No candidate passed Appendix C filters; fallback prohibited"
        )
    (out / "selection.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if winner is None:
        raise RuntimeError(
            "Все кандидаты отсеяны; направление не выбрано, fallback запрещён"
        )
    print(
        json.dumps(
            {
                "selected": {
                    "direction_layer": metadata["direction_layer"],
                    "position": metadata["position"],
                    "bypass_score": winner["bypass_score"],
                    "induce_score": winner["induce_score"],
                    "kl_score": winner["kl_score"],
                }
            },
            ensure_ascii=False,
        )
    )


def _first_tensor(value: Any):
    return value[0] if isinstance(value, (tuple, list)) else value


def capture_batch(
    model: Any,
    examples: Sequence[Example],
    batch_size: int,
    position: int,
    pad_token_id: int,
):
    """Capture masked means and one configured absolute sequence position.

    The returned layer axis is block-0 input followed by every block output,
    before the model's final normalization. `position` follows the negative
    padded-batch indexing used by selection.capture_features.
    """
    import torch

    layers, n_layers, hidden = hidden_size_and_layers(model)
    means, singles = [], []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, mask = padded_batch(batch, model.device, pad_token_id)
        if position >= input_ids.shape[1] or position < -input_ids.shape[1]:
            raise ValueError(
                f"selected position {position} outside padded width {input_ids.shape[1]}"
            )
        token_weights = mask.to(dtype=torch.float32).unsqueeze(-1)
        denominator = token_weights.sum(dim=1).clamp_min(1.0)
        batch_means = [None] * (n_layers + 1)
        batch_singles = [None] * (n_layers + 1)

        def capture(
            index: int,
            hidden_states: Any,
            mask=mask,
            token_weights=token_weights,
            denominator=denominator,
            batch_means=batch_means,
            batch_singles=batch_singles,
        ):
            hidden_states = hidden_states.detach()
            if hidden_states.ndim != 3 or hidden_states.shape[:2] != mask.shape:
                raise RuntimeError(
                    f"unexpected hidden shape at layer index {index}: {tuple(hidden_states.shape)}"
                )
            values = hidden_states.float()
            mean = (values * token_weights).sum(dim=1) / denominator
            single = values[:, position, :]
            if not torch.isfinite(mean).all() or not torch.isfinite(single).all():
                raise FloatingPointError(
                    f"non-finite activation at layer index {index}"
                )
            batch_means[index] = mean.to(device="cpu", dtype=torch.float32)
            batch_singles[index] = single.to(device="cpu", dtype=torch.float32)

        def first_input(_module, args):
            capture(0, args[0])

        handles = [layers[0].register_forward_pre_hook(first_input)]
        for layer_index, layer in enumerate(layers):

            def output_hook(_module, _args, output, idx=layer_index + 1):
                capture(idx, _first_tensor(output))

            handles.append(layer.register_forward_hook(output_hook))
        try:
            with torch.inference_mode():
                call_model(model, input_ids, mask)
        finally:
            for handle in handles:
                handle.remove()
        if any(value is None for value in batch_means + batch_singles):
            raise RuntimeError("not all hidden-state hooks fired")
        means.append(torch.stack(batch_means, dim=1).numpy())
        singles.append(torch.stack(batch_singles, dim=1).numpy())
        del input_ids, mask
    mean_array = np.concatenate(means, axis=0).astype(np.float32, copy=False)
    single_array = np.concatenate(singles, axis=0).astype(np.float32, copy=False)
    expected = (len(examples), n_layers + 1, hidden)
    if mean_array.shape != expected or single_array.shape != expected:
        raise RuntimeError(
            f"expected [N,L+1,D]={expected}, got {mean_array.shape} and {single_array.shape}"
        )
    return mean_array, single_array


MAX_INPUT_TOKENS = 32768
SENTINEL = "ZXQACTIVATIONBOUNDARY9F2C7A1D"


def rendered_prompt(tokenizer, prompt):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": SENTINEL}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if probe.count(SENTINEL) != 1:
        raise ValueError("cannot locate user content in the native chat template")
    prefix, suffix = probe.split(SENTINEL)
    expected = prefix + prompt + suffix
    if expected != rendered:
        raise ValueError(
            "chat template is not a simple user-content insertion; refusing ambiguous token mask"
        )
    start, end = len(prefix), len(prefix) + len(prompt)
    if end > len(rendered) or rendered[start:end] != prompt:
        raise ValueError("user content character span mismatch")
    return rendered, start, end


def encode_one(tokenizer, prompt, max_tokens=MAX_INPUT_TOKENS):
    rendered, char_start, char_end = rendered_prompt(tokenizer, prompt)
    enc = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_tokens,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if not ids:
        raise ValueError("empty rendered prompt")
    mask = [int(a >= char_start and b <= char_end and b > a) for a, b in offsets]
    if not any(mask):
        raise ValueError("native chat encoding produced no complete user-text tokens")
    if len(ids) > max_tokens:
        raise ValueError("tokenized prompt exceeds configured input limit")
    return rendered, ids, mask, sum(mask), len(ids)
