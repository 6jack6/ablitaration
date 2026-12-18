"""Validate a local detector checkpoint and write its provenance marker."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from detector import MODELS, REVISIONS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=MODELS)
    p.add_argument(
        "--download", action="store_true", help="Fetch pinned model to a new directory first"
    )
    a = p.parse_args()
    model_id, rel = MODELS[a.family]
    rev = REVISIONS[a.family]
    path = ROOT / rel
    if a.download:
        from huggingface_hub import snapshot_download

        if path.exists():
            raise FileExistsError(f"Use validation mode for existing directory {path}")
        snapshot_download(
            model_id,
            revision=rev,
            local_dir=path,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.jinja",
                "tokenizer*",
                "*.txt",
                "*.model",
                "*.tiktoken",
                "LICENSE*",
            ],
        )
    index_path = path / "model.safetensors.index.json"
    cfg_path = path / "config.json"
    tok_path = path / "tokenizer_config.json"
    from .det_features import metadata

    _, _, _, weight_map, _ = metadata(path)
    shards = sorted(set(weight_map.values()))
    for name in shards:
        if Path(name).name != name or not (path / name).is_file():
            raise ValueError(f"invalid model shard: {name}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    if not tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}], tokenize=True, add_generation_prompt=True
    ):
        raise ValueError("chat template validation failed")
    files = sorted(
        {
            index_path,
            cfg_path,
            tok_path,
            path / "tokenizer.json",
            path / "special_tokens_map.json",
            path / "generation_config.json",
            path / "chat_template.jinja",
            path / "LICENSE",
            path / "LICENSE.txt",
            *(path / s for s in shards),
        }
    )
    hashes = {}
    for f in files:
        if f.is_file():
            h = hashlib.sha256()
            with f.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            hashes[f.relative_to(ROOT).as_posix()] = h.hexdigest()
    marker = {
        "model_id": model_id,
        "requested_revision": rev,
        "downloaded_here": a.download,
        "path": rel,
        "sha256": hashes,
    }
    out = ROOT / "results/detector/inputs" / f"{a.family}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and json.loads(out.read_text())["sha256"] != hashes:
        raise ValueError("model differs from saved manifest")
    if not out.exists():
        out.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    print(a.family, len(shards), "shards verified", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
