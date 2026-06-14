"""Shared utilities: seeding, vocab building, GloVe loading, checkpoints."""

from __future__ import annotations

import ast
import json
import os
import random
from typing import Sequence

import numpy as np
import torch


def set_seed(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def expand_question(sample: dict) -> list[str]:
    """Turn a MUSIC-AVQA sample's templated question into a token list.

    Mirrors the ST-AVQA dataloader: the trailing '?' is stripped and template
    placeholders ('<...>') are replaced by ``templ_values``.
    """
    question = sample["question_content"].rstrip().split(" ")
    question[-1] = question[-1][:-1]  # drop trailing '?'
    p = 0
    for pos in range(len(question)):
        if "<" in question[pos]:
            question[pos] = ast.literal_eval(sample["templ_values"])[p]
            p += 1
    return question


def build_vocab(train_json: str) -> tuple[list[str], list[str]]:
    """Build (question_vocab, answer_vocab) from the training split.

    Identical construction to ST-AVQA so cached features / answer indices line
    up with the official MUSIC-AVQA splits.
    """
    samples = json.load(open(train_json, "r"))
    ques_vocab = ["<pad>"]
    ans_vocab: list[str] = []
    for sample in samples:
        for wd in expand_question(sample):
            if wd not in ques_vocab:
                ques_vocab.append(wd)
        if sample["anser"] not in ans_vocab:
            ans_vocab.append(sample["anser"])
    return ques_vocab, ans_vocab


def ids_to_multinomial(answer_id: str, categories: Sequence[str]) -> int:
    id_to_idx = {a: i for i, a in enumerate(categories)}
    return id_to_idx[answer_id]


def load_glove(glove_path: str, vocab: Sequence[str], dim: int = 300) -> torch.Tensor:
    """Build an embedding matrix aligned to ``vocab`` from a GloVe .txt file.

    Words not present in GloVe (and '<pad>') are left as zeros. Returns a
    ``[len(vocab), dim]`` float tensor.
    """
    weights = torch.zeros(len(vocab), dim)
    if not glove_path or not os.path.isfile(glove_path):
        raise FileNotFoundError(f"GloVe file not found: {glove_path!r}")
    index = {w: i for i, w in enumerate(vocab)}
    found = 0
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in index:
                vec = torch.tensor([float(x) for x in parts[1:]], dtype=torch.float32)
                if vec.numel() == dim:
                    weights[index[word]] = vec
                    found += 1
    print(f"[glove] matched {found}/{len(vocab)} vocab words from {glove_path}")
    return weights


def save_checkpoint(model: torch.nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: torch.nn.Module, path: str, map_location: str = "cpu") -> None:
    model.load_state_dict(torch.load(path, map_location=map_location))
