import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from cad.data import (
    ACAV100MPretrainDataset,
    MUSICAVQADataset,
    SyntheticAVFADataset,
    SyntheticAVQADataset,
)


def test_synthetic_avqa_shapes():
    ds = SyntheticAVQADataset(size=8, audio_dim=64, vis_dim=48, n_tokens=16)
    s = ds[0]
    assert s["audio"].shape == (10, 64)
    assert s["visual"].shape == (10, 16, 48)
    assert s["question"].shape == (14,)
    assert s["label"].dtype == torch.long
    loader = DataLoader(ds, batch_size=4)
    batch = next(iter(loader))
    assert batch["audio"].shape == (4, 10, 64)
    assert batch["visual"].shape == (4, 10, 16, 48)


def test_synthetic_avfa_pair_ratio():
    ds = SyntheticAVFADataset(size=4000, positive_prob=0.6, num_time_classes=60)
    ratio = ds.pair_label.float().mean().item()
    assert abs(ratio - 0.6) < 0.05
    s = ds[0]
    assert s["audio_time"].dtype == torch.long
    assert 0 <= int(s["visual_time"]) < 60


def _write_avqa_fixture(tmp_path):
    sample = {
        "video_id": "vid0",
        "question_id": 0,
        "question_content": "How many instruments are <Object>?",
        "templ_values": "['guitar']",
        "anser": "two",
        "type": "['Audio-Visual', 'Counting']",
    }
    train_json = tmp_path / "train.json"
    train_json.write_text(json.dumps([sample]))
    audio_dir = tmp_path / "audio"
    visual_dir = tmp_path / "visual"
    audio_dir.mkdir()
    visual_dir.mkdir()
    np.save(audio_dir / "vid0.npy", np.random.randn(60, 64).astype("float32"))
    np.save(visual_dir / "vid0.npy", np.random.randn(60, 16, 48).astype("float32"))
    return str(train_json), str(audio_dir), str(visual_dir)


def test_music_avqa_contract(tmp_path):
    train_json, audio_dir, visual_dir = _write_avqa_fixture(tmp_path)
    ds = MUSICAVQADataset(train_json, audio_dir, visual_dir, train_json)
    assert len(ds) == 1
    s = ds[0]
    # [::6] of 60 -> 10 cues
    assert s["audio"].shape == (10, 64)
    assert s["visual"].shape == (10, 16, 48)
    assert s["question"].shape == (14,)
    assert "two" in ds.ans_vocab
    # template placeholder replaced -> 'guitar' is in the question vocab
    assert "guitar" in ds.ques_vocab


def test_acav_pretrain_contract(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"clip_id": "clip0"}]))
    audio_dir = tmp_path / "a"
    visual_dir = tmp_path / "v"
    audio_dir.mkdir()
    visual_dir.mkdir()
    np.save(audio_dir / "clip0.npy", np.random.randn(60, 64).astype("float32"))
    np.save(visual_dir / "clip0.npy", np.random.randn(60, 16, 48).astype("float32"))
    ds = ACAV100MPretrainDataset(str(manifest), str(audio_dir), str(visual_dir),
                                 num_cues=60, positive_prob=0.6)
    s = ds[0]
    assert s["audio"].shape == (1, 64)        # [1, A] single cue
    assert s["visual"].shape == (1, 16, 48)   # [1, N, V]
    assert int(s["pair_label"]) in (0, 1)
    if int(s["pair_label"]) == 1:
        assert int(s["audio_time"]) == int(s["visual_time"])
