"""ACAV100M AV fine temporal alignment pre-training dataset.

Implements the data side of Contribution #2 (Section 3.4 + supplementary
"Datasets and Implementation Details"):

* 6 ten-second videos are stitched into one 60-second clip;
* the clip is split into N=60 one-second cues;
* per-cue audio (PANNs) and visual (ViT) features are cached to disk;
* a positive pair = audio & visual from the **same** cue; a negative pair =
  audio & visual from **different** cues;
* pairs are drawn with selection probability 0.6 / 0.4 (positive / negative).

The model then predicts the time label (cue index in 0..59) of each stream.

Expected on-disk layout (one entry per stitched 60-second clip in the manifest):
    audio_dir/<clip_id>.npy   ->  [60, audio_dim]
    visual_dir/<clip_id>.npy  ->  [60, N, vis_dim]
    questions: manifest provides, per clip, a list of 6 token-id lists
               (one query per 10-second source video), already encoded.

A manifest is a JSON list of dicts: {"clip_id": str}. Question token ids are
optional; if absent a zero question is used (the pre-training objective is the
time-label classification, the query just conditions the cross-attention).
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def sample_pair(positive_prob: float, num_cues: int, rng: random.Random) -> tuple[int, int, int]:
    """Draw an (audio_cue, visual_cue, pair_label) triple.

    With probability ``positive_prob`` the two cues are identical (positive,
    label 1); otherwise they are guaranteed distinct (negative, label 0).
    """
    audio_cue = rng.randrange(num_cues)
    if rng.random() < positive_prob:
        return audio_cue, audio_cue, 1
    visual_cue = rng.randrange(num_cues)
    while visual_cue == audio_cue:
        visual_cue = rng.randrange(num_cues)
    return audio_cue, visual_cue, 0


class ACAV100MPretrainDataset(Dataset):
    def __init__(
        self,
        manifest: str,
        audio_dir: str,
        visual_dir: str,
        num_cues: int = 60,
        q_len: int = 14,
        positive_prob: float = 0.6,
        seed: int = 0,
    ) -> None:
        self.entries = json.load(open(manifest, "r"))
        self.audio_dir = audio_dir
        self.visual_dir = visual_dir
        self.num_cues = num_cues
        self.q_len = q_len
        self.positive_prob = positive_prob
        self.seed = seed

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        clip_id = entry["clip_id"]
        rng = random.Random(self.seed * 1_000_003 + idx)

        # Memory-map: only the sampled cue is read from disk per item.
        audio_feats = np.load(os.path.join(self.audio_dir, clip_id + ".npy"), mmap_mode="r")   # [60, A]
        visual_feats = np.load(os.path.join(self.visual_dir, clip_id + ".npy"), mmap_mode="r") # [60, N, V]

        a_cue, v_cue, pair_label = sample_pair(self.positive_prob, self.num_cues, rng)

        audio = torch.from_numpy(np.array(audio_feats[a_cue], dtype=np.float32))      # [A]
        visual = torch.from_numpy(np.array(visual_feats[v_cue], dtype=np.float32))    # [N, V]

        # The cross-attention expects a time axis; add one (single cue).
        audio = audio.unsqueeze(0)        # [1, A]
        visual = visual.unsqueeze(0)      # [1, N, V]

        questions = entry.get("questions")
        if questions:
            # use the query of the 10-second segment the audio cue belongs to
            seg = a_cue // (self.num_cues // len(questions))
            question = torch.tensor(questions[seg][: self.q_len], dtype=torch.long)
            if question.numel() < self.q_len:
                pad = torch.zeros(self.q_len - question.numel(), dtype=torch.long)
                question = torch.cat([question, pad])
        else:
            question = torch.zeros(self.q_len, dtype=torch.long)

        return {
            "audio": audio,
            "visual": visual,
            "question": question,
            "audio_time": torch.tensor(a_cue, dtype=torch.long),
            "visual_time": torch.tensor(v_cue, dtype=torch.long),
            "pair_label": torch.tensor(pair_label, dtype=torch.long),
        }
