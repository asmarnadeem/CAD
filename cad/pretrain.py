"""AV Fine Temporal Alignment pre-training (Contribution #2).

Trains ``CADPretrainNet`` to predict per-stream time labels (cue index in
0..59) from positive/negative audio-visual pairs on ACAV100M, then the backbone
weights are loaded into ``CADNet`` for fine-tuning (see ``cad.train``).

The total loss is the sum of three cross-entropy terms over the three time-label
classifiers (audio, visual-via-text, visual-via-audio), as in Figure 3.

Usage
-----
Real data:
    python -m cad.pretrain --manifest ... --audio-dir ... --visual-dir ...

Smoke test (no data):
    python -m cad.pretrain --smoke
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import add_model_args, model_config_from_args
from .data import ACAV100MPretrainDataset, SyntheticAVFADataset
from .models import CADPretrainNet
from .utils import save_checkpoint, set_seed


def avfa_loss(outputs, sample, criterion):
    """Sum of the three time-label cross-entropy terms (Figure 3)."""
    a_label = sample["audio_time"]
    v_label = sample["visual_time"]
    loss_audio = criterion(outputs["audio_time"], a_label)
    loss_vis_t = criterion(outputs["visual_time_t"], v_label)
    loss_vis_a = criterion(outputs["visual_time_a"], v_label)
    return loss_audio + loss_vis_t + loss_vis_a


def run_epoch(model, loader, optimizer, criterion, device, train: bool):
    model.train(train)
    torch.set_grad_enabled(train)
    loss_sum, n = 0.0, 0
    for sample in loader:
        sample = {k: v.to(device) for k, v in sample.items()}
        outputs = model(sample["audio"], sample["visual"], sample["question"])
        loss = avfa_loss(outputs, sample, criterion)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * sample["audio_time"].size(0)
        n += sample["audio_time"].size(0)
    torch.set_grad_enabled(True)
    return loss_sum / max(n, 1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="AVFA pre-training for CAD")
    parser.add_argument("--manifest", default="data/acav/manifest.json")
    parser.add_argument("--audio-dir", default="data/acav/panns")
    parser.add_argument("--visual-dir", default="data/acav/vit")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--positive-prob", type=float, default=0.6)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model-save-dir", default="checkpoints")
    parser.add_argument("--checkpoint", default="cad_avfa")
    parser.add_argument("--smoke", action="store_true")
    add_model_args(parser)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = model_config_from_args(args)

    if args.smoke:
        ds = SyntheticAVFADataset(
            size=16, num_time_classes=cfg.num_time_classes,
            audio_dim=cfg.audio_dim, vis_dim=cfg.vis_dim, vocab_size=cfg.vocab_size,
            positive_prob=args.positive_prob,
        )
        loader = DataLoader(ds, batch_size=4, shuffle=True)
    else:
        ds = ACAV100MPretrainDataset(
            args.manifest, args.audio_dir, args.visual_dir,
            num_cues=cfg.num_time_classes, positive_prob=args.positive_prob,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True)

    model = CADPretrainNet(cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    epochs = 1 if args.smoke else args.epochs
    for epoch in range(1, epochs + 1):
        loss = run_epoch(model, loader, optimizer, criterion, device, train=True)
        print(f"epoch {epoch}: avfa loss {loss:.4f}")

    if args.smoke:
        print("smoke OK")
    else:
        save_checkpoint(model, f"{args.model_save_dir}/{args.checkpoint}.pt")


if __name__ == "__main__":
    main()
