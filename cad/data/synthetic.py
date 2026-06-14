"""Synthetic datasets for unit tests and smoke runs (no real data required).

These produce tensors with exactly the shapes the real datasets emit, so the
model, training loops and tests can be exercised end-to-end on a machine with
no MUSIC-AVQA / ACAV100M features downloaded.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SyntheticAVQADataset(Dataset):
    """Random AVQA samples matching the CAD model's input contract."""

    def __init__(
        self,
        size: int = 32,
        n_audio: int = 10,
        audio_dim: int = 2048,
        n_frames: int = 10,
        n_tokens: int = 196,
        vis_dim: int = 768,
        q_len: int = 14,
        vocab_size: int = 93,
        num_answers: int = 42,
        seed: int = 0,
    ) -> None:
        self.size = size
        self.n_audio = n_audio
        self.audio_dim = audio_dim
        self.n_frames = n_frames
        self.n_tokens = n_tokens
        self.vis_dim = vis_dim
        self.q_len = q_len
        self.vocab_size = vocab_size
        self.num_answers = num_answers
        g = torch.Generator().manual_seed(seed)
        # Pre-generate labels deterministically so the "overfit a tiny batch"
        # test has a fixed target to memorise.
        self.labels = torch.randint(0, num_answers, (size,), generator=g)
        self.questions = torch.randint(1, vocab_size, (size, q_len), generator=g)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        g = torch.Generator().manual_seed(idx)
        return {
            "audio": torch.randn(self.n_audio, self.audio_dim, generator=g),
            "visual": torch.randn(self.n_frames, self.n_tokens, self.vis_dim, generator=g),
            "question": self.questions[idx],
            "label": self.labels[idx],
        }


class SyntheticAVFADataset(Dataset):
    """Random samples for AVFA pre-training: features + per-stream time labels.

    ``pair_label`` is 1 for an aligned (positive) audio/visual pair and 0 for a
    non-aligned (negative) pair, sampled with the paper's 0.6 / 0.4 split.
    """

    def __init__(
        self,
        size: int = 32,
        num_time_classes: int = 60,
        n_audio: int = 10,
        audio_dim: int = 2048,
        n_frames: int = 10,
        n_tokens: int = 196,
        vis_dim: int = 768,
        q_len: int = 14,
        vocab_size: int = 93,
        positive_prob: float = 0.6,
        seed: int = 0,
    ) -> None:
        self.size = size
        self.num_time_classes = num_time_classes
        self.n_audio = n_audio
        self.audio_dim = audio_dim
        self.n_frames = n_frames
        self.n_tokens = n_tokens
        self.vis_dim = vis_dim
        self.q_len = q_len
        self.vocab_size = vocab_size
        self.positive_prob = positive_prob
        g = torch.Generator().manual_seed(seed)
        self.audio_time = torch.randint(0, num_time_classes, (size,), generator=g)
        self.visual_time = torch.randint(0, num_time_classes, (size,), generator=g)
        self.pair_label = (torch.rand(size, generator=g) < positive_prob).long()
        self.questions = torch.randint(1, vocab_size, (size, q_len), generator=g)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        g = torch.Generator().manual_seed(1000 + idx)
        return {
            "audio": torch.randn(self.n_audio, self.audio_dim, generator=g),
            "visual": torch.randn(self.n_frames, self.n_tokens, self.vis_dim, generator=g),
            "question": self.questions[idx],
            "audio_time": self.audio_time[idx],
            "visual_time": self.visual_time[idx],
            "pair_label": self.pair_label[idx],
        }
