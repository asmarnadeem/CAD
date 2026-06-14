"""Input encoders / projectors for CAD.

Per the paper, the three modalities are encoded with frozen backbones whose
features are then projected to the common 512-d space used by the network:

* audio  -- PANNs  (Kong et al., 2020)         -> ``AudioProjector``
* visual -- ViT    (Dosovitskiy et al., 2021)  -> ``VisualProjector``
* text   -- GloVe  (Pennington et al., 2014)   -> ``QstEncoder``

We do not re-run the heavy backbones here (the official pipeline caches their
features to ``.npy`` on disk, mirroring ST-AVQA); these modules consume those
cached features. ``QstEncoder`` follows ST-AVQA's LSTM design but initialises
its word embeddings from GloVe (Section 4.2 of the paper).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AudioProjector(nn.Module):
    """Project cached PANNs audio features to the model dimension.

    Input:  ``[B, Ta, audio_dim]`` (per-second PANNs embeddings)
    Output: ``[B, Ta, dim]``
    """

    def __init__(self, audio_dim: int = 2048, dim: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(audio_dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.ReLU()

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(audio)))


class VisualProjector(nn.Module):
    """Project cached ViT patch-token features to the model dimension.

    Input:  ``[B, Tv, N, vis_dim]`` (N patch tokens per frame)
    Output: ``[B, Tv, N, dim]``
    """

    def __init__(self, vis_dim: int = 768, dim: int = 512) -> None:
        super().__init__()
        self.fc = nn.Linear(vis_dim, dim)

    def forward(self, visual: torch.Tensor) -> torch.Tensor:
        return self.fc(visual)


class QstEncoder(nn.Module):
    """GloVe-initialised LSTM question encoder.

    Produces a single pooled question embedding ``[B, dim]`` that is used as the
    text query ``t`` for the cross-attention blocks. Mirrors the ST-AVQA
    ``QstEncoder`` but allows the word embedding table to be initialised from a
    pre-trained GloVe matrix.
    """

    def __init__(
        self,
        vocab_size: int,
        word_embed_size: int = 300,
        embed_size: int = 512,
        num_layers: int = 1,
        hidden_size: int = 512,
        glove_weights: torch.Tensor | None = None,
        freeze_embedding: bool = False,
    ) -> None:
        super().__init__()
        if glove_weights is not None:
            if glove_weights.shape != (vocab_size, word_embed_size):
                raise ValueError(
                    f"glove_weights shape {tuple(glove_weights.shape)} != "
                    f"({vocab_size}, {word_embed_size})"
                )
            self.word2vec = nn.Embedding.from_pretrained(
                glove_weights, freeze=freeze_embedding, padding_idx=0
            )
        else:
            self.word2vec = nn.Embedding(vocab_size, word_embed_size, padding_idx=0)
        self.tanh = nn.Tanh()
        self.lstm = nn.LSTM(word_embed_size, hidden_size, num_layers)
        self.fc = nn.Linear(2 * num_layers * hidden_size, embed_size)

    def forward(self, question: torch.Tensor) -> torch.Tensor:
        # question: [B, L] token ids
        qst_vec = self.tanh(self.word2vec(question))     # [B, L, word_embed]
        qst_vec = qst_vec.transpose(0, 1)                # [L, B, word_embed]
        self.lstm.flatten_parameters()
        _, (hidden, cell) = self.lstm(qst_vec)           # [num_layers, B, hidden]
        qst = torch.cat((hidden, cell), 2)               # [num_layers, B, 2*hidden]
        qst = qst.transpose(0, 1).reshape(qst.size(1), -1)
        qst = self.tanh(qst)
        return self.fc(qst)                              # [B, embed_size]
