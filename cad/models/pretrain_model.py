"""AV Fine Temporal Alignment pre-training model (CAD contribution #2).

The network is pre-trained in a self-supervised manner to predict the *time
label* (which of the N=60 one-second cues a stream belongs to) for the audio
and visual streams. Aligned (positive) and non-aligned (negative) audio/visual
pairs are fed stochastically; three classifiers sit on top of the three
cross-attention outputs (Figure 2 / Figure 3 of the paper):

  * audio time class      -- from ``a_t``  (text-queried audio)
  * visual time class (t) -- from ``v_t``  (text-queried visual)
  * visual time class (a) -- from ``v_at`` (audio-queried visual)

After pre-training, ``CADNet.load_pretrained_backbone`` transfers the trunk
weights into the fine-tuning model.

Reference: Nadeem et al., WACV 2024 -- Section 3.4 and Figure 3.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cad_model import CADBackbone, CADModelConfig


class CADPretrainNet(nn.Module):
    """Backbone + three time-label classifiers used for AVFA pre-training."""

    def __init__(self, cfg: CADModelConfig, glove_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = CADBackbone(cfg, glove_weights)
        n = cfg.num_time_classes
        self.audio_time = nn.Linear(cfg.dim, n)     # predicts audio cue index
        self.visual_time_t = nn.Linear(cfg.dim, n)  # visual cue index (text query)
        self.visual_time_a = nn.Linear(cfg.dim, n)  # visual cue index (audio query)

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor,
        question: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        a_t, v_t, v_at = self.backbone(audio, visual, question)
        return {
            "audio_time": self.audio_time(a_t),         # [B, num_time_classes]
            "visual_time_t": self.visual_time_t(v_t),   # [B, num_time_classes]
            "visual_time_a": self.visual_time_a(v_at),  # [B, num_time_classes]
        }
