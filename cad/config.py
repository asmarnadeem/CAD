"""Default hyper-parameters from the CAD paper (Section 4.2 + supplementary).

These mirror the values reported in the paper so a user can reproduce the
training setup. They are surfaced both as a dataclass (importable) and through
argparse helpers used by the train / pretrain / eval scripts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

from .models import CADModelConfig


@dataclass
class TrainConfig:
    # data
    audio_dir: str = "data/feats/panns"
    visual_dir: str = "data/feats/vit_14x14"
    label_train: str = "data/json/avqa-train.json"
    label_val: str = "data/json/avqa-val.json"
    label_test: str = "data/json/avqa-test.json"
    glove_path: str = ""           # optional path to a GloVe .txt; empty = random init

    # optimisation (paper: lr 1e-4, batch 64, 25 epochs train / 10 epochs pre-train)
    batch_size: int = 64
    epochs: int = 25
    pretrain_epochs: int = 10
    lr: float = 1e-4
    step_size: int = 8
    gamma: float = 0.1
    num_workers: int = 4
    seed: int = 1

    # checkpoints
    model_save_dir: str = "checkpoints"
    checkpoint: str = "cad"
    pretrained_backbone: str = ""  # path to AVFA-pretrained weights for fine-tuning

    # model
    model: CADModelConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = CADModelConfig()


def add_model_args(parser: argparse.ArgumentParser) -> None:
    m = CADModelConfig()
    parser.add_argument("--vocab-size", type=int, default=m.vocab_size)
    parser.add_argument("--num-answers", type=int, default=m.num_answers)
    parser.add_argument("--audio-dim", type=int, default=m.audio_dim)
    parser.add_argument("--vis-dim", type=int, default=m.vis_dim)
    parser.add_argument("--dim", type=int, default=m.dim)
    parser.add_argument("--num-heads", type=int, default=m.num_heads)
    parser.add_argument("--feature-select-prob", type=float, default=m.feature_select_prob)
    parser.add_argument("--mask-prob", type=float, default=m.mask_prob)
    parser.add_argument("--threshold-ratio", type=float, default=m.threshold_ratio)
    parser.add_argument("--num-time-classes", type=int, default=m.num_time_classes)


def model_config_from_args(args: argparse.Namespace) -> CADModelConfig:
    return CADModelConfig(
        vocab_size=args.vocab_size,
        num_answers=args.num_answers,
        audio_dim=args.audio_dim,
        vis_dim=args.vis_dim,
        dim=args.dim,
        num_heads=args.num_heads,
        feature_select_prob=args.feature_select_prob,
        mask_prob=args.mask_prob,
        threshold_ratio=args.threshold_ratio,
        num_time_classes=args.num_time_classes,
    )


def config_to_dict(cfg: TrainConfig) -> dict:
    d = asdict(cfg)
    return d
