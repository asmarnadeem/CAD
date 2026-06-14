"""Fine-tune CAD on MUSIC-AVQA (Eq. 2 cross-entropy AVQA loss).

Mirrors the ST-AVQA ``main_avst.py`` training loop but for the CAD model:
optional load of AVFA-pretrained backbone weights, Adam + StepLR, checkpoint
on best validation accuracy.

Usage
-----
Real data:
    python -m cad.train --audio-dir ... --visual-dir ... \
        --label-train ... --label-val ... [--pretrained-backbone ckpt.pt]

Smoke test (no data; runs a couple of steps on synthetic tensors):
    python -m cad.train --smoke
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import add_model_args, model_config_from_args
from .data import MUSICAVQADataset, SyntheticAVQADataset
from .models import CADNet
from .utils import build_vocab, load_glove, save_checkpoint, set_seed


def run_epoch(model, loader, optimizer, criterion, device, train: bool, log_interval: int = 50):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    torch.set_grad_enabled(train)
    for batch_idx, sample in enumerate(loader):
        audio = sample["audio"].to(device)
        visual = sample["visual"].to(device)
        question = sample["question"].to(device)
        target = sample["label"].to(device)

        logits = model(audio, visual, question)
        loss = criterion(logits, target)

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        loss_sum += loss.item() * target.size(0)
        pred = logits.argmax(dim=1)
        total += target.size(0)
        correct += (pred == target).sum().item()
        if train and batch_idx % log_interval == 0:
            print(f"  step {batch_idx:>4} loss {loss.item():.4f}")
    torch.set_grad_enabled(True)
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def build_loaders(args, device):
    if args.smoke:
        cfg = model_config_from_args(args)
        ds = SyntheticAVQADataset(
            size=16, audio_dim=cfg.audio_dim, vis_dim=cfg.vis_dim,
            vocab_size=cfg.vocab_size, num_answers=cfg.num_answers,
        )
        loader = DataLoader(ds, batch_size=4, shuffle=True)
        return loader, loader, cfg, None

    ques_vocab, ans_vocab = build_vocab(args.label_train)
    args.vocab_size = len(ques_vocab)
    args.num_answers = len(ans_vocab)
    cfg = model_config_from_args(args)
    glove = load_glove(args.glove_path, ques_vocab, cfg.word_embed_size) if args.glove_path else None

    train_ds = MUSICAVQADataset(args.label_train, args.audio_dir, args.visual_dir,
                                args.label_train, subsample=args.subsample)
    val_ds = MUSICAVQADataset(args.label_val, args.audio_dir, args.visual_dir,
                              args.label_train, subsample=args.subsample)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)
    return train_loader, val_loader, cfg, glove


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CAD on MUSIC-AVQA")
    parser.add_argument("--audio-dir", default="data/feats/panns")
    parser.add_argument("--visual-dir", default="data/feats/vit_14x14")
    parser.add_argument("--label-train", default="data/json/avqa-train.json")
    parser.add_argument("--label-val", default="data/json/avqa-val.json")
    parser.add_argument("--glove-path", default="")
    parser.add_argument("--pretrained-backbone", default="")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--step-size", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--subsample", type=int, default=6,
                        help="temporal cue stride applied to the 60-cue features (paper: 6 -> 10 cues)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model-save-dir", default="checkpoints")
    parser.add_argument("--checkpoint", default="cad")
    parser.add_argument("--smoke", action="store_true", help="2-step run on synthetic data")
    add_model_args(parser)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, cfg, glove = build_loaders(args, device)
    model = CADNet(cfg, glove_weights=glove).to(device)

    if args.pretrained_backbone:
        sd = torch.load(args.pretrained_backbone, map_location=device)
        missing, unexpected = model.load_pretrained_backbone(sd)
        print(f"[init] loaded pretrained backbone (missing={len(missing)}, unexpected={len(unexpected)})")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    criterion = nn.CrossEntropyLoss()

    epochs = 1 if args.smoke else args.epochs
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        scheduler.step()
        va_loss, va_acc = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        print(f"epoch {epoch}: train loss {tr_loss:.4f} acc {tr_acc:.2f} | val acc {va_acc:.2f}")
        if not args.smoke and va_acc >= best_acc:
            best_acc = va_acc
            save_checkpoint(model, f"{args.model_save_dir}/{args.checkpoint}.pt")

    if args.smoke:
        print("smoke OK")


if __name__ == "__main__":
    main()
