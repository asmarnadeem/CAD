"""CAD datasets: MUSIC-AVQA, ACAV100M pre-training, and synthetic generators."""

from .acav_pretrain import ACAV100MPretrainDataset, sample_pair
from .music_avqa import MUSICAVQADataset
from .synthetic import SyntheticAVFADataset, SyntheticAVQADataset

__all__ = [
    "MUSICAVQADataset",
    "ACAV100MPretrainDataset",
    "sample_pair",
    "SyntheticAVQADataset",
    "SyntheticAVFADataset",
]
