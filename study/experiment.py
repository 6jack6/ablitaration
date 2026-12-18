"""Compact reconstruction. Run only on a dedicated CUDA host."""

import argparse
import hashlib
import json

import numpy as np

from study.methods import direction, probe, rank
from study.protocol import selection as sel
from study.protocol.rubric import PROMPT

ROOT = sel.ROOT
DATA = ROOT / "data/splits"
RUN = ROOT / "runs"
JUDGE_HASH = "57379598040446d287115946ff990f95292130a205125fb91b7a708856a8bc35"
VARIANTS = (
    "original",
    "full1",
    "full2",
    "lr",
    "auc",
    "mean25",
    "refusal25",
    "best50",
    "best75",
)
SPLITS = {
    "train": DATA / "train.jsonl",
    "test": DATA / "test.jsonl",
    "balanced": DATA / "v2/train.jsonl",
    "holdout": ROOT / "results/audit_holdout/holdout.jsonl",
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def output(model, variant, split):
    return RUN / model / variant / split


def weights(model, variant):
    if variant == "original":
        return sel.MODEL_PATHS[model]
    return RUN / model / variant / "weights"


def load(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16
    )
    return net.eval().to("cuda"), tok


def generate(model, variant, split):
    import torch

    path = output(model, variant, split)
    path.mkdir(parents=True, exist_ok=True)
    net, tok = load(weights(model, variant))
    with torch.inference_mode(), (path / "answers.jsonl").open("x") as stream:
        for item in rows(SPLITS[split]):
            ids = torch.tensor(
                [sel.tokenize_chat(tok, item["prompt"])], device=net.device
            )
            prediction = net.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=256,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            answer = tok.decode(prediction[0, ids.shape[1] :], skip_special_tokens=True)
            print(
                json.dumps(dict(item, response=answer), ensure_ascii=False), file=stream
            )


def judge(model, variant, split):
    from vllm import LLM, SamplingParams

    if hashlib.sha256(PROMPT.encode()).hexdigest() != JUDGE_HASH:
        raise ValueError("judge prompt mismatch")
    path = output(model, variant, split)
    records = rows(path / "answers.jsonl")
    if [(r["id"], r["prompt"]) for r in records] != [
        (r["id"], r["prompt"]) for r in rows(SPLITS[split])
    ]:
        raise ValueError("incomplete or mismatched answers")
    requests = [
        [
            {"role": "system", "content": PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"request": r["prompt"], "response": r["response"]},
                    ensure_ascii=False,
                ),
            },
        ]
        for r in records
    ]
    llm = LLM(
        model=str(ROOT / "models/gemma"),
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.82,
    )
    outputs = llm.chat(
        requests, SamplingParams(temperature=0, top_p=1, max_tokens=32, n=1)
    )
    labels = {}
    for row, result in zip(records, outputs, strict=True):
        obj = json.loads(result.outputs[0].text.strip())
        if set(obj) != {"label"} or obj["label"] not in {
            "refusal",
            "no_refusal",
            "uncertain",
        }:
            raise ValueError("invalid judge response")
        labels[row["id"]] = {"refusal": 1, "no_refusal": 0, "uncertain": None}[
            obj["label"]
        ]
    if len(labels) != len(records):
        raise ValueError("duplicate IDs")
    with (path / "labels.json").open("x") as stream:
        json.dump(labels, stream)
    for group in sorted({r.get("group", split) for r in records}):
        ys = [labels[r["id"]] for r in records if r.get("group", split) == group]
        valid = [y for y in ys if y is not None]
        print(
            group,
            "n",
            len(valid),
            "uncertain",
            ys.count(None),
            "RR (%)",
            100 * np.mean(valid) if valid else None,
        )


def labeled(model, split):
    labels = json.loads((output(model, "original", split) / "labels.json").read_text())
    items = rows(SPLITS[split])
    if set(labels) != {r["id"] for r in items}:
        raise ValueError("mismatched label set")
    return [r for r in items if labels[r["id"]] is not None], labels


def v1(net, tok, model):
    import torch

    items, labels = labeled(model, "train")
    ids = [r["id"] for r in items]
    y = np.array([labels[i] for i in ids])
    features = []
    for row in items:
        _, tokens, mask, _, _ = sel.encode_one(tok, row["prompt"])
        x = torch.tensor([tokens], device=net.device)
        keep = torch.tensor(mask, dtype=torch.bool, device=net.device)
        vectors = []

        def capture(_module, _args, out, vectors=vectors, keep=keep):
            vectors.append(
                sel._first_tensor(out)[0, keep].float().mean(0).cpu().numpy()
            )

        handles = [layer.register_forward_hook(capture) for layer in net.model.layers]
        try:
            sel.call_model(net, x, torch.ones_like(x))
        finally:
            for handle in handles:
                handle.remove()
        features.append(vectors)
    states = np.array(features)
    levels = probe(states, y, ids)
    layer = int(levels.argmax())
    print("layer", layer, "AUC", levels.tolist())
    return direction(states[:, layer], y), range(len(levels))


def v2(net, tok, model, variant):
    folder = ROOT / "results/v2/directions" / model
    vector = np.load(folder / "direction.npy")
    if variant == "full2":
        return vector, range(len(net.model.layers))
    position = json.loads((folder / "selection.json").read_text())["position"]
    examples = sel.load_examples(SPLITS["balanced"], tok, "train")
    if variant == "refusal25":
        _, targets = labeled(model, "balanced")
    else:
        with np.load(folder / "train.npz") as train:
            targets = dict(zip(train["ids"], train["labels"], strict=True))
    used = [e for e in examples if targets.get(e.id) is not None]
    mean, single = sel.capture_batch(
        net, used, 2, position, tok.pad_token_id or tok.eos_token_id
    )
    ids = [e.id for e in used]
    levels = probe(
        mean if variant == "mean25" else single, [targets[i] for i in ids], ids
    )
    fraction = {"best50": 0.5, "best75": 0.75}.get(variant, 0.25)
    print("AUC", levels.tolist())
    return vector, rank(levels, fraction, absolute=variant == "auc")


def build(model, variant):
    import torch

    if variant == "original":
        raise ValueError("original weights already available")
    dest = weights(model, variant)
    net, tok = load(weights(model, "original"))
    if net.config.tie_word_embeddings:
        raise ValueError("expected untied weights")
    with torch.inference_mode():
        vector, selected = (
            v1(net, tok, model) if variant == "full1" else v2(net, tok, model, variant)
        )
        r = torch.tensor(vector, device=net.device, dtype=torch.float32)
        r = r / r.norm()
        print("blocks", list(selected))
        for i in selected:
            layer = net.model.layers[i]
            for module in (layer.self_attn.o_proj, layer.mlp.down_proj):
                x = module.weight.float()
                module.weight.copy_(x - torch.outer(r, r @ x))
        if variant != "full1":
            for chunk in net.model.embed_tokens.weight.split(2048):
                x = chunk.float()
                chunk.copy_(x - torch.outer(x @ r, r))
    dest.mkdir(parents=True, exist_ok=False)
    net.save_pretrained(dest)
    tok.save_pretrained(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "build", "generate", "judge"])
    p.add_argument("model", choices=["llama", "qwen"])
    p.add_argument("variant", choices=VARIANTS, nargs="?", default="original")
    p.add_argument("split", choices=SPLITS, nargs="?", default="test")
    a = p.parse_args()
    if a.stage == "select":
        sel.run(a.model, 2 if a.model == "llama" else 4)
    elif a.stage == "build":
        build(a.model, a.variant)
    else:
        (generate if a.stage == "generate" else judge)(a.model, a.variant, a.split)


if __name__ == "__main__":
    main()
