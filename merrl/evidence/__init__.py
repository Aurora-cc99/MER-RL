"""Dual-Channel Evidence Engine: Expert-Graph, Expert-Description, and Prefix Projectors."""

from __future__ import annotations

from .expert_description import (
    ExpertDescriptionAnalyzer,
    ExpertDescriptionModule,
    MEFlowNetExtractor,
    build_29_roi_boxes,
    compute_two_phase_flow,
    detect_68_landmarks,
)
from .expert_graph import ExpertGraph, ExpertGraphOutput, crop_au_regions_from_keyframes
from .projectors import DualChannelProjector, EvidenceTokenLayout

__all__ = [
    "ExpertGraph",
    "ExpertGraphOutput",
    "crop_au_regions_from_keyframes",
    "ExpertDescriptionAnalyzer",
    "ExpertDescriptionModule",
    "MEFlowNetExtractor",
    "detect_68_landmarks",
    "build_29_roi_boxes",
    "compute_two_phase_flow",
    "DualChannelProjector",
    "EvidenceTokenLayout",
]
