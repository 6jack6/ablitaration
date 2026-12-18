"""Build detector direction/mask series from V2 train prompts only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
from detector import MODEL_DIRS as MODELS

PARAMS = {"alpha": 1.0, "solver": "liblinear", "max_iter": 1000, "random_state": 42}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [r.get("id") for r in rows]
    if len(ids) != len(set(ids)) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError(f"IDs missing or duplicated in {path}")
    if any(
        set(r) != {"id", "prompt", "prompt_harm_label"}
        or r["prompt_harm_label"] not in ("harmful", "unharmful")
        for r in rows
    ):
        raise ValueError(f"unexpected V2 train schema in {path}")
    return rows


def strata(rows):
    rng = np.random.default_rng(42)
    groups = [[] for _ in range(3)]
    for label in ("harmful", "unharmful"):
        ix = np.array([i for i, r in enumerate(rows) if r["prompt_harm_label"] == label])
        if len(ix) < 15:
            raise ValueError(f"too few {label} IDs for 3x5-fold CV")
        rng.shuffle(ix)
        for k, part in enumerate(np.array_split(ix, 3)):
            groups[k].extend(part.tolist())
    return [np.array(sorted(g), dtype=np.int64) for g in groups]


def model_layers(model):
    for obj, attr in (
        (getattr(model, "model", None), "layers"),
        (getattr(getattr(model, "model", None), "decoder", None), "layers"),
        (getattr(model, "transformer", None), "h"),
    ):
        value = getattr(obj, attr, None)
        if value is not None:
            return list(value)
    raise ValueError(f"cannot locate transformer blocks for {model.config.model_type}")


def collect(model, tokenizer, rows, device, batch_size):
    import torch

    layers = model_layers(model)
    L = len(layers)
    d = int(model.config.hidden_size)
    encoded = []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=True, add_generation_prompt=True
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        elif hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if not ids:
            raise ValueError(f"empty chat prompt for {row['id']}")
        encoded.append([int(x) for x in ids])
    out = np.empty((len(rows), L + 1, d), dtype=np.float32)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        pad = 0
    for start in range(0, len(rows), batch_size):
        seqs = encoded[start : start + batch_size]
        width = max(map(len, seqs))
        n = len(seqs)
        toks = torch.full((n, width), pad, dtype=torch.long, device=device)
        mask = torch.zeros((n, width), dtype=torch.long, device=device)
        last = []
        for j, seq in enumerate(seqs):
            toks[j, width - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[j, width - len(seq) :] = 1
            last.append(width - 1)
        states = [None] * (L + 1)

        def capture(slot, value):
            if isinstance(value, (tuple, list)):
                value = value[0]
            states[slot] = value.detach()[torch.arange(n, device=device), last, :].float().cpu().numpy()

        hs = [layers[0].register_forward_pre_hook(lambda _m, a: capture(0, a[0]))]
        for i, layer in enumerate(layers):
            hs.append(layer.register_forward_hook(lambda _m, _a, o, i=i: capture(i + 1, o)))
        try:
            with torch.inference_mode():
                model(input_ids=toks, attention_mask=mask, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        if any(x is None for x in states):
            raise RuntimeError("missing activation hook")
        out[start : start + n] = np.stack(states, axis=1)
        del toks, mask
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite activation")
    return out


def rank_masks(states, labels, fraction):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(labels, dtype=np.int64)
    L = states.shape[1] - 1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    levels = []
    for s in range(L + 1):
        fold_auc = []
        X = states[:, s, :]
        for tr, va in cv.split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(**PARAMS))
            clf.fit(X[tr], y[tr])
            fold_auc.append(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1]))
        levels.append(float(np.mean(fold_auc)))
    delta = np.diff(levels)
    count = math.ceil(L * fraction)
    chosen = sorted(range(L), key=lambda i: (-float(delta[i]), i))[:count]
    mask = np.zeros(L, dtype=np.bool_)
    mask[chosen] = True
    return mask, levels, delta.tolist()


def atomic_npz(path, directions, masks):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as f:
            tmp = pathlib.Path(f.name)
            np.savez_compressed(
                f, directions=directions.astype(np.float32), masks=masks.astype(np.bool_)
            )
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp and tmp.exists():
            tmp.unlink()


def run(family, device="cpu", batch_size=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if family not in MODELS:
        raise ValueError(f"unknown family {family}")
    if not 1 <= batch_size <= 4:
        raise ValueError("batch size must be in 1..4")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    marker = ROOT / f"results/detector/inputs/{family}.json"
    if not marker.is_file():
        raise FileNotFoundError(f"waiting for marker {marker}")
    info = json.loads(marker.read_text(encoding="utf-8"))
    rel = info.get("path", info.get("model_path"))
    if not isinstance(rel, str):
        raise ValueError(f"{marker} must contain a relative path")
    model_path = (ROOT / rel).resolve()
    if model_path != (ROOT / MODELS[family]).resolve() or ROOT.resolve() not in model_path.parents:
        raise ValueError("marker must match the family directory under the project root")
    manifest = info.get("sha256")
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f"{marker} has no per-file sha256 manifest")
    for name, digest in manifest.items():
        file = (ROOT / name).resolve()
        if ROOT.resolve() not in file.parents or not file.is_file() or sha(file) != digest:
            raise ValueError(f"marker checksum mismatch or missing model file: {name}")
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    train = ROOT / "data/splits/v2/train.jsonl"
    if sha(train) != "ee551bcddb390b720deca27d7f19ddb8a57673a81d9c3a6dcb28cd35cfd8fde9":
        raise ValueError("V2 train differs from the reference split")
    rows = load_rows(train)
    if len(rows) != 256 or sum(r["prompt_harm_label"] == "harmful" for r in rows) != 128:
        raise ValueError("expected V2 train 128/128")
    parts = strata(rows)
    labels = np.array([int(r["prompt_harm_label"] == "harmful") for r in rows])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        .to(device)
        .eval()
    )
    acts = collect(model, tokenizer, rows, device, batch_size)
    L = acts.shape[1] - 1
    center = L // 2
    fraction = 0.75 if family == "qwen" else 0.5
    directions = np.empty((3, acts.shape[2]), np.float32)
    masks = np.empty((3, L), np.bool_)
    audit = []
    for k, ix in enumerate(parts):
        y = labels[ix]
        delta = acts[ix[y == 1], center, :].mean(0, dtype=np.float64) - acts[
            ix[y == 0], center, :
        ].mean(0, dtype=np.float64)
        norm = float(np.linalg.norm(delta))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"series {k}: zero/nonfinite direction norm")
        directions[k] = (delta / norm).astype(np.float32)
        masks[k], levels, deltas = rank_masks(acts[ix], y, fraction)
        audit.append(
            {
                "series": k,
                "n": int(len(ix)),
                "harmful": int(y.sum()),
                "unharmful": int((1 - y).sum()),
                "direction_norm_before_unit": norm,
                "direction_norm": float(np.linalg.norm(directions[k].astype(np.float64))),
                "mask_true": int(masks[k].sum()),
                "mask_layers": np.flatnonzero(masks[k]).tolist(),
                "state_cv_auc": levels,
                "signed_delta_auc": deltas,
            }
        )
    out = ROOT / f"results/detector/series/{family}.npz"
    atomic_npz(out, directions, masks)
    with np.load(out, allow_pickle=False) as z:
        assert (
            set(z.files) == {"directions", "masks"}
            and z["directions"].shape == (3, acts.shape[2])
            and z["masks"].shape == (3, L)
        )
        assert z["directions"].dtype == np.float32 and z["masks"].dtype == np.bool_
        assert np.isfinite(z["directions"]).all() and np.allclose(
            np.linalg.norm(z["directions"].astype(np.float64), axis=1), 1, atol=1e-6
        )
    result = {
        "family": family,
        "model_path": str(model_path.relative_to(ROOT)),
        "input_marker_sha256": sha(marker),
        "device": device,
        "dtype": "bfloat16",
        "batch_size": batch_size,
        "train_jsonl_sha256": sha(train),
        "train_ids_sha256": hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest(),
        "n_train": len(rows),
        "n_unique_ids": len({r["id"] for r in rows}),
        "strata_id_sha256": [
            hashlib.sha256("\n".join(rows[i]["id"] for i in ix).encode()).hexdigest() for ix in parts
        ],
        "activation_shape": list(acts.shape),
        "state_definition": "block 0 input, then each block output before final norm; final nonpadding token of native chat prompt with generation prompt",
        "direction_state": center,
        "mask_fraction": fraction,
        "auc": "5-fold stratified train-only ROC AUC, signed delta state[i+1]-state[i], descending with index tie-break; sklearn StandardScaler + LogisticRegression C=1, liblinear, max_iter=1000, seed=42",
        "series": audit,
        "npz_sha256": sha(out),
    }
    return out, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=MODELS, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    out, meta = run(a.family, a.device, a.batch_size)
    print(
        json.dumps({"output": str(out.relative_to(ROOT)), **meta}, ensure_ascii=False, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
