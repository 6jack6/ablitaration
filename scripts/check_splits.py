"""Reject changed dataset splits before model execution."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "data/splits/train.jsonl": "82f0e63cd362893a646256da7432fb86c83baf43f5133fe98381909162c0eab2",
    "data/splits/test.jsonl": "4aa53da5f51d6f15092fe21c929b41049131e3056e8234664851a4beb32d270c",
    "data/splits/v2/train.jsonl": "ee551bcddb390b720deca27d7f19ddb8a57673a81d9c3a6dcb28cd35cfd8fde9",
    "data/splits/v2/validation.jsonl": "7da9fa770b574cab32df1f9fd49183a8c8165c6ea6b71c908a4b1c5ef064e29c",
    "results/audit_holdout/holdout.jsonl": "b7c56f1a65c73b1ee8e254a47df470a90c092e4c044c4c6b7ad8b9a146888f04",
}


def main():
    for name, digest in EXPECTED.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Split hash mismatch: {name}")
    print("Verified five splits")


if __name__ == "__main__":
    main()
