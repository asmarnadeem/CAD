"""MUSIC-AVQA dataset.

MUSIC-AVQA dataloader for CAD, following the ST-AVQA ``dataloader_avst.py``
(GeWu-Lab/MUSIC-AVQA) conventions. Differences from ST-AVQA:

* CAD uses **PANNs** audio features and **ViT** patch-token visual features
  (Section 4.2) instead of VGGish / ResNet-18.
* CAD does **not** use the posi/nega audio-visual grounding pairs -- spatial
  alignment is handled by the parameter-free Contextual Block -- so this loader
  only emits ``audio / visual / question / label``.

Expected on-disk layout (same JSON splits as the official release):
    audio_dir/<video_id>.npy   ->  [60, audio_dim]   (per-second PANNs)
    visual_dir/<video_id>.npy  ->  [60, N, vis_dim]  (per-frame ViT tokens)

As in ST-AVQA, 10 of the 60 cues are kept via ``[::6]``. The question is the
templated string expanded with ``templ_values`` and padded to ``max_len`` tokens.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils import build_vocab, expand_question, ids_to_multinomial


class MUSICAVQADataset(Dataset):
    def __init__(
        self,
        label: str,
        audio_dir: str,
        visual_dir: str,
        train_json: str = "data/json/avqa-train.json",
        max_len: int = 14,
        subsample: int = 6,
    ) -> None:
        # Vocab/answer set are always built from the train split for consistency.
        self.ques_vocab, self.ans_vocab = build_vocab(train_json)
        self.word_to_ix = {w: i for i, w in enumerate(self.ques_vocab)}

        self.samples = json.load(open(label, "r"))
        self.audio_dir = audio_dir
        self.visual_dir = visual_dir
        self.max_len = max_len
        self.subsample = subsample

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_question(self, sample: dict) -> torch.Tensor:
        question = expand_question(sample)
        if len(question) < self.max_len:
            question = question + ["<pad>"] * (self.max_len - len(question))
        question = question[: self.max_len]
        idxs = [self.word_to_ix.get(w, 0) for w in question]
        return torch.tensor(idxs, dtype=torch.long)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        name = sample["video_id"]

        # Memory-map so only the subsampled cues are paged in from disk
        # (the visual feature files are large; reading all 60 frames per sample
        # every epoch would be I/O-bound).
        audio = np.load(os.path.join(self.audio_dir, name + ".npy"), mmap_mode="r")
        audio = audio[:: self.subsample]                       # [Ta, audio_dim]

        visual = np.load(os.path.join(self.visual_dir, name + ".npy"), mmap_mode="r")
        visual = visual[:: self.subsample]                     # [Tv, N, vis_dim]

        question = self._encode_question(sample)
        label = torch.tensor(
            ids_to_multinomial(sample["anser"], self.ans_vocab), dtype=torch.long
        )

        return {
            "audio": torch.from_numpy(np.array(audio, dtype=np.float32)),
            "visual": torch.from_numpy(np.array(visual, dtype=np.float32)),
            "question": question,
            "label": label,
        }
