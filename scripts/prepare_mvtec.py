"""Lightweight indexer for the MVTec-AD transistor subset."""
from pathlib import Path
import argparse
import json

def index_transistor(root: Path):
    base = None
    for candidate in ["mvtec_anomaly_detection", "mvtec", "MVTec-AD"]:
        cand = root / candidate / "transistor"
        if cand.exists():
            base = cand
            break
    if base is None:
        base = root / "transistor"
    assert base.exists(), f"Could not find transistor subset under {root}"
    train_imgs = sorted((base / "train" / "good").rglob("*.png"))
    test_imgs  = sorted((base / "test").rglob("*.png"))
    masks      = sorted((base / "ground_truth").rglob("*.png"))
    return {"base": str(base), "train": [str(p) for p in train_imgs], "test": [str(p) for p in test_imgs], "masks": [str(p) for p in masks]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="./data")
    ap.add_argument("--out", default="./cache/index.json")
    args = ap.parse_args()
    root = Path(args.dataset_root)
    idx = index_transistor(root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(idx, indent=2))
    print(f"Wrote index to {args.out}")
