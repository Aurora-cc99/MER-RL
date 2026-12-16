"""MER-RL: Hierarchical Causal Reasoning and Reinforcement-Learning-Aligned Framework for Micro-Expression Video Understanding."""

from __future__ import annotations

__version__ = "1.0.0"
__title__ = "MER-RL"
__author__ = (
    "Haolin Chang, Fuze Tian, Lixin Zhang, Lei Jiang, Jingyu Liu, "
    "Kun Qian, Qinglin Zhao, Bin Hu, and Bjorn W. Schuller"
)

from .config import MERRLConfig, load_config

__all__ = ["__version__", "__title__", "__author__", "MERRLConfig", "load_config"]
