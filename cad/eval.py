"""Per-category evaluation on MUSIC-AVQA (9 question types).

Ported from the ST-AVQA ``main_avst.py`` ``test()`` routine: accuracy is
bucketed into the nine question types of MUSIC-AVQA and aggregated into the
Audio / Visual / Audio-Visual scene scores and the overall accuracy reported in
Table 1 of the paper.

Usage:
    python -m cad.eval --audio-dir ... --visual-dir ... \
        --label-test data/json/avqa-test.json --checkpoint checkpoints/cad.pt
"""

from __future__ import annotations

import argparse
import ast
import json

import torch
from torch.utils.data import DataLoader

from .config import add_model_args, model_config_from_args
from .data import MUSICAVQADataset
from .models import CADNet
from .utils import build_vocab


def _pct(correct: list[int]) -> float:
    return 100.0 * sum(correct) / len(correct) if correct else 0.0


@torch.no_grad()
def evaluate(model, loader, test_json: str, device: str) -> dict[str, float]:
    model.eval()
    samples = json.load(open(test_json, "r"))
    buckets: dict[str, list[int]] = {
        "A_count": [], "A_cmp": [], "V_count": [], "V_loc": [],
        "AV_ext": [], "AV_count": [], "AV_loc": [], "AV_cmp": [], "AV_temp": [],
    }
    type_map = {
        ("Audio", "Counting"): "A_count", ("Audio", "Comparative"): "A_cmp",
        ("Visual", "Counting"): "V_count", ("Visual", "Location"): "V_loc",
        ("Audio-Visual", "Existential"): "AV_ext",
        ("Audio-Visual", "Counting"): "AV_count",
        ("Audio-Visual", "Location"): "AV_loc",
        ("Audio-Visual", "Comparative"): "AV_cmp",
        ("Audio-Visual", "Temporal"): "AV_temp",
    }
    total, correct = 0, 0
    for batch_idx, sample in enumerate(loader):
        audio = sample["audio"].to(device)
        visual = sample["visual"].to(device)
        question = sample["question"].to(device)
        target = sample["label"].to(device)
        pred = model(audio, visual, question).argmax(dim=1)
        hit = int((pred == target).sum().item())
        total += target.size(0)
        correct += hit
        qtype = ast.literal_eval(samples[batch_idx]["type"])
        key = type_map.get((qtype[0], qtype[1]))
        if key is not None:
            buckets[key].append(hit)

    audio_all = buckets["A_count"] + buckets["A_cmp"]
    visual_all = buckets["V_count"] + buckets["V_loc"]
    av_all = (buckets["AV_ext"] + buckets["AV_count"] + buckets["AV_loc"]
              + buckets["AV_cmp"] + buckets["AV_temp"])
    results = {
        "A_count": _pct(buckets["A_count"]), "A_cmp": _pct(buckets["A_cmp"]),
        "Audio": _pct(audio_all),
        "V_count": _pct(buckets["V_count"]), "V_loc": _pct(buckets["V_loc"]),
        "Visual": _pct(visual_all),
        "AV_ext": _pct(buckets["AV_ext"]), "AV_count": _pct(buckets["AV_count"]),
        "AV_loc": _pct(buckets["AV_loc"]), "AV_cmp": _pct(buckets["AV_cmp"]),
        "AV_temp": _pct(buckets["AV_temp"]), "Audio-Visual": _pct(av_all),
        "Overall": 100.0 * correct / max(total, 1),
    }
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate CAD on MUSIC-AVQA")
    parser.add_argument("--audio-dir", default="data/feats/panns")
    parser.add_argument("--visual-dir", default="data/feats/vit_14x14")
    parser.add_argument("--label-train", default="data/json/avqa-train.json")
    parser.add_argument("--label-test", default="data/json/avqa-test.json")
    parser.add_argument("--checkpoint", default="checkpoints/cad.pt")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--subsample", type=int, default=6,
                        help="temporal cue stride applied to the 60-cue features (paper: 6 -> 10 cues)")
    add_model_args(parser)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ques_vocab, ans_vocab = build_vocab(args.label_train)
    args.vocab_size, args.num_answers = len(ques_vocab), len(ans_vocab)
    cfg = model_config_from_args(args)

    ds = MUSICAVQADataset(args.label_test, args.audio_dir, args.visual_dir,
                          args.label_train, subsample=args.subsample)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = CADNet(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    results = evaluate(model, loader, args.label_test, device)
    for k, v in results.items():
        print(f"{k:>14}: {v:.2f}%")


if __name__ == "__main__":
    main()
