import torch

from cad.models import CADModelConfig, CADNet, CADPretrainNet


def small_cfg(**kw):
    base = dict(
        vocab_size=20, num_answers=8, audio_dim=64, vis_dim=48, dim=32,
        num_heads=4, word_embed_size=16, num_time_classes=60,
    )
    base.update(kw)
    return CADModelConfig(**base)


def make_batch(cfg, B=4, Ta=10, Tv=10, N=16, L=14):
    return (
        torch.randn(B, Ta, cfg.audio_dim),
        torch.randn(B, Tv, N, cfg.vis_dim),
        torch.randint(1, cfg.vocab_size, (B, L)),
    )


def test_forward_shape():
    cfg = small_cfg()
    model = CADNet(cfg)
    audio, visual, q = make_batch(cfg)
    logits = model(audio, visual, q)
    assert logits.shape == (4, cfg.num_answers)


def test_backward_populates_grads():
    cfg = small_cfg()
    model = CADNet(cfg)
    audio, visual, q = make_batch(cfg)
    target = torch.randint(0, cfg.num_answers, (4,))
    loss = torch.nn.functional.cross_entropy(model(audio, visual, q), target)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = small_cfg()
    model = CADNet(cfg)
    model.train()
    audio, visual, q = make_batch(cfg, B=4)
    target = torch.randint(0, cfg.num_answers, (4,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(audio, visual, q), target)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    assert loss.item() < first * 0.5  # learning sanity: loss roughly halves


def test_pretrained_backbone_transfer():
    cfg = small_cfg()
    pre = CADPretrainNet(cfg)
    net = CADNet(cfg)
    missing, unexpected = net.load_pretrained_backbone(pre.state_dict())
    # all backbone params should now match the pretrained ones
    for (n1, p1), (n2, p2) in zip(
        net.backbone.named_parameters(), pre.backbone.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2)
    # answer head is not part of the backbone, so it is reported missing
    assert any("fc_answer" in m for m in missing) or missing == []


def test_eval_is_deterministic():
    cfg = small_cfg()
    model = CADNet(cfg).eval()
    audio, visual, q = make_batch(cfg)
    with torch.no_grad():
        a = model(audio, visual, q)
        b = model(audio, visual, q)
    assert torch.allclose(a, b)
