"""Filter the official MUSIC-AVQA JSON splits to the videos that have features.

Usage:
    python feat_script/build_splits.py \
        --src-json-dir data/json_src \
        --feat-dir data/feats/vit_14x14 \
        --out-dir data/json
"""

from __future__ import annotations

import argparse
import json
import os


def available_ids(feat_dir: str) -> set[str]:
    return {os.path.splitext(f)[0] for f in os.listdir(feat_dir) if f.endswith(".npy")}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-json-dir", required=True)
    parser.add_argument("--feat-dir", required=True, help="dir of extracted .npy (defines availability)")
    parser.add_argument("--out-dir", default="data/json")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    have = available_ids(args.feat_dir)
    print(f"[build] {len(have)} videos have features")

    counts = {}
    for split in ["train", "val", "test"]:
        src = os.path.join(args.src_json_dir, f"avqa-{split}.json")
        samples = json.load(open(src))
        kept = [s for s in samples if s["video_id"] in have]
        json.dump(kept, open(os.path.join(args.out_dir, f"avqa-{split}.json"), "w"))
        counts[split] = (len(kept), len(samples))
        print(f"[build] {split}: kept {len(kept)}/{len(samples)} QA pairs")

    return counts


if __name__ == "__main__":
    main()
