"""End-to-end CAD network.

Ties together the three contributions:

  1. ContextualBlock      -- spatial gating of the visual features
  2. AV fine temporal      -- handled by pre-training (see pretrain_model.py)
  3. three CrossAttention  -- semantic balancing of audio / visual

The shared trunk lives in ``CADBackbone`` so that the weights learned during
AVFA pre-training (``CADPretrainNet``) transfer directly into the fine-tuning
model (``CADNet``) -- they hold an identically-named ``backbone`` submodule.

Reference: Nadeem et al., WACV 2024 -- Section 3, Figure 2, Algorithms 1 & 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .contextual_block import ContextualBlock
from .cross_attention import CrossAttentionBlock
from .encoders import AudioProjector, QstEncoder, VisualProjector


@dataclass
class CADModelConfig:
    vocab_size: int = 93
    num_answers: int = 42
    audio_dim: int = 2048          # PANNs embedding dim
    vis_dim: int = 768             # ViT token dim
    dim: int = 512                 # common model dim
    num_heads: int = 8
    word_embed_size: int = 300     # GloVe dim
    dropout: float = 0.1
    feature_select_prob: float = 0.8
    mask_prob: float = 0.9
    threshold_ratio: float = 0.9
    num_time_classes: int = 60     # AVFA cues per stitched clip


class CADBackbone(nn.Module):
    """Shared trunk producing the three fused tokens ``a_t``, ``v_t``, ``v_at``.

    Inputs
    ------
    audio    : ``[B, Ta, audio_dim]``
    visual   : ``[B, Tv, N, vis_dim]``
    question : ``[B, L]`` long tensor of token ids

    Returns ``(a_t, v_t, v_at)`` each shaped ``[B, dim]``.
    """

    def __init__(self, cfg: CADModelConfig, glove_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.qst_encoder = QstEncoder(
            vocab_size=cfg.vocab_size,
            word_embed_size=cfg.word_embed_size,
            embed_size=cfg.dim,
            hidden_size=cfg.dim,
            glove_weights=glove_weights,
        )
        self.audio_proj = AudioProjector(cfg.audio_dim, cfg.dim)
        self.visual_proj = VisualProjector(cfg.vis_dim, cfg.dim)
        self.contextual_block = ContextualBlock(
            feature_select_prob=cfg.feature_select_prob,
            mask_prob=cfg.mask_prob,
            threshold_ratio=cfg.threshold_ratio,
        )
        # CAB1: q=text,  k=v=audio
        self.cab1 = CrossAttentionBlock(cfg.dim, cfg.num_heads, cfg.dropout)
        # CAB2: q=text,  k=v=contextual visual
        self.cab2 = CrossAttentionBlock(cfg.dim, cfg.num_heads, cfg.dropout)
        # CAB3: q=a_t,   k=v=contextual visual
        self.cab3 = CrossAttentionBlock(cfg.dim, cfg.num_heads, cfg.dropout)

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor,
        question: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = audio.shape[0]

        # ---- text query t : [B, 1, dim] (single pooled token) ----
        t = self.qst_encoder(question).unsqueeze(1)

        # ---- audio tokens a : [B, Ta, dim] ----
        a = self.audio_proj(audio)

        # ---- visual: project, contextual-gate, flatten to tokens ----
        v = self.visual_proj(visual)                 # [B, Tv, N, dim]
        v = self.contextual_block(v)                 # spatial gating (train only)
        v = v.reshape(B, -1, self.cfg.dim)           # [B, Tv*N, dim]

        # ---- three cross-attention blocks ----
        a_t = self.cab1(t, a, a)                     # [B, 1, dim]
        v_t = self.cab2(t, v, v)                     # [B, 1, dim]
        v_at = self.cab3(a_t, v, v)                  # [B, 1, dim]

        return a_t.squeeze(1), v_t.squeeze(1), v_at.squeeze(1)


class CADNet(nn.Module):
    """Fine-tuning model: backbone + answer classifier (Eq. 2 AVQA loss)."""

    def __init__(self, cfg: CADModelConfig, glove_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = CADBackbone(cfg, glove_weights)
        self.fc_answer = nn.Linear(3 * cfg.dim, cfg.num_answers)

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor,
        question: torch.Tensor,
    ) -> torch.Tensor:
        a_t, v_t, v_at = self.backbone(audio, visual, question)
        fused = torch.cat((a_t, v_t, v_at), dim=-1)   # [B, 3*dim]
        return self.fc_answer(fused)                  # [B, num_answers]

    def load_pretrained_backbone(self, pretrain_state_dict: dict) -> None:
        """Load AVFA-pretrained backbone weights (Section 3.6: the network is
        initialised with pre-trained weights before fusion/fine-tuning)."""
        current = self.backbone.state_dict()
        backbone_sd = {
            k[len("backbone."):]: v
            for k, v in pretrain_state_dict.items()
            if k.startswith("backbone.")
        }
        # Only transfer tensors whose shapes match (e.g. the question embedding
        # table can differ in vocab size between pre-training and fine-tuning).
        backbone_sd = {
            k: v for k, v in backbone_sd.items()
            if k in current and current[k].shape == v.shape
        }
        missing, unexpected = self.backbone.load_state_dict(backbone_sd, strict=False)
        return missing, unexpected
