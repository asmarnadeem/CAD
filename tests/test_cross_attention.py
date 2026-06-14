import torch
import torch.nn as nn

from cad.models import CrossAttentionBlock


def test_output_shape_matches_query():
    cab = CrossAttentionBlock(dim=32, num_heads=4)
    q = torch.randn(2, 1, 32)      # single text query token
    k = torch.randn(2, 10, 32)     # audio / visual tokens
    out = cab(q, k, k)
    assert out.shape == (2, 1, 32)


def test_multi_token_query():
    cab = CrossAttentionBlock(dim=32, num_heads=4)
    q = torch.randn(2, 5, 32)
    k = torch.randn(2, 7, 32)
    out = cab(q, k, k)
    assert out.shape == (2, 5, 32)


def test_has_residual_norm_and_ffn():
    cab = CrossAttentionBlock(dim=32, num_heads=4)
    assert isinstance(cab.norm, nn.LayerNorm)
    assert isinstance(cab.attn, nn.MultiheadAttention)
    assert isinstance(cab.fc1, nn.Linear) and isinstance(cab.fc2, nn.Linear)


def test_gradients_flow():
    cab = CrossAttentionBlock(dim=16, num_heads=2)
    q = torch.randn(2, 1, 16, requires_grad=True)
    k = torch.randn(2, 4, 16)
    cab(q, k, k).sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
