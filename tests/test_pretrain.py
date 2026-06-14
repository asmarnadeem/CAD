import random

import torch

from cad.data import sample_pair
from cad.models import CADModelConfig, CADPretrainNet
from cad.pretrain import avfa_loss


def small_cfg():
    return CADModelConfig(
        vocab_size=20, num_answers=8, audio_dim=64, vis_dim=48, dim=32,
        num_heads=4, word_embed_size=16, num_time_classes=60,
    )


def test_three_time_logits():
    cfg = small_cfg()
    model = CADPretrainNet(cfg)
    audio = torch.randn(4, 10, cfg.audio_dim)
    visual = torch.randn(4, 10, 16, cfg.vis_dim)
    q = torch.randint(1, cfg.vocab_size, (4, 14))
    out = model(audio, visual, q)
    assert set(out) == {"audio_time", "visual_time_t", "visual_time_a"}
    for v in out.values():
        assert v.shape == (4, cfg.num_time_classes)


def test_avfa_loss_and_backward():
    cfg = small_cfg()
    model = CADPretrainNet(cfg)
    audio = torch.randn(4, 10, cfg.audio_dim)
    visual = torch.randn(4, 10, 16, cfg.vis_dim)
    q = torch.randint(1, cfg.vocab_size, (4, 14))
    sample = {
        "audio_time": torch.randint(0, cfg.num_time_classes, (4,)),
        "visual_time": torch.randint(0, cfg.num_time_classes, (4,)),
    }
    loss = avfa_loss(model(audio, visual, q), sample, torch.nn.CrossEntropyLoss())
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_pair_sampling_ratio():
    rng = random.Random(0)
    n = 20000
    positives = 0
    for _ in range(n):
        a, v, label = sample_pair(0.6, 60, rng)
        positives += label
        if label == 1:
            assert a == v
        else:
            assert a != v
    ratio = positives / n
    assert abs(ratio - 0.6) < 0.02  # ~60/40 split
