import torch

from cad.models import ContextualBlock


def test_parameter_free():
    block = ContextualBlock()
    assert sum(p.numel() for p in block.parameters()) == 0


def test_identity_in_eval():
    block = ContextualBlock().eval()
    v = torch.randn(2, 5, 196, 64)
    out = block(v)
    assert torch.equal(out, v)


def test_shape_preserved_train():
    block = ContextualBlock().train()
    for shape in [(2, 196, 64), (2, 5, 196, 64)]:
        v = torch.randn(*shape)
        out = block(v)
        assert out.shape == v.shape


def test_train_modifies_features():
    torch.manual_seed(0)
    block = ContextualBlock(feature_select_prob=1.0, mask_prob=0.9).train()
    v = torch.randn(4, 196, 32)
    out = block(v)
    # with high mask_prob most routed locations are zeroed -> output differs a lot
    assert not torch.allclose(out, v)
    # zeros should appear (locations masked out)
    assert (out == 0).any()


def test_gradients_flow():
    block = ContextualBlock().train()
    v = torch.randn(2, 196, 16, requires_grad=True)
    out = block(v)
    out.sum().backward()
    assert v.grad is not None
    assert torch.isfinite(v.grad).all()


def test_gate_bounded_when_no_masking():
    # feature_select_prob=1, mask_prob=0 => every token routed, gated by C_f/M
    # which both lie in [0, 1]; so |out| <= |v| elementwise.
    torch.manual_seed(1)
    block = ContextualBlock(feature_select_prob=1.0, mask_prob=0.0).train()
    v = torch.randn(3, 50, 8)
    out = block(v)
    assert torch.all(out.abs() <= v.abs() + 1e-6)


def test_full_mask_zeros_everything():
    # feature_select_prob=1, mask_prob=1 => every routed gate is zeroed.
    block = ContextualBlock(feature_select_prob=1.0, mask_prob=1.0).train()
    v = torch.randn(3, 50, 8)
    out = block(v)
    assert torch.count_nonzero(out) == 0


def test_invalid_args():
    import pytest

    with pytest.raises(ValueError):
        ContextualBlock(feature_select_prob=0.0)
    with pytest.raises(ValueError):
        ContextualBlock(mask_prob=1.5)
    with pytest.raises(ValueError):
        ContextualBlock(threshold_ratio=0.0)
