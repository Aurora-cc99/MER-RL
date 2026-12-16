"""Dataset path resolution, five-benchmark loaders, and ME-ECIS corpus builder."""

from __future__ import annotations

from .datasets import (
    BENCHMARK_TAXONOMIES,
    DatasetBundle,
    dfme_cross_domain_splits,
    load_benchmark,
    lodo_splits,
    loso_splits,
    normalize_emotion_for_protocol,
    parse_au_annotation,
    unseen_dataset_split,
)
from .me_ecis import ECISRecord, MEECISBuilder, load_ecis_jsonl, save_ecis_jsonl
from .paths import (
    BENCHMARKS,
    DATASET_FPS,
    DATASET_RESOLUTIONS,
    DATASET_SOURCES,
    DatasetPathError,
    resolve_dataset_frame_dir,
    resolve_dataset_flow_dir,
    resolve_dataset_label_file,
    resolve_ecis_dir,
)

__all__ = [
    "BENCHMARKS",
    "DATASET_SOURCES",
    "DATASET_FPS",
    "DATASET_RESOLUTIONS",
    "DatasetPathError",
    "resolve_dataset_frame_dir",
    "resolve_dataset_flow_dir",
    "resolve_dataset_label_file",
    "resolve_ecis_dir",
    "BENCHMARK_TAXONOMIES",
    "DatasetBundle",
    "parse_au_annotation",
    "normalize_emotion_for_protocol",
    "load_benchmark",
    "loso_splits",
    "lodo_splits",
    "unseen_dataset_split",
    "dfme_cross_domain_splits",
    "ECISRecord",
    "MEECISBuilder",
    "save_ecis_jsonl",
    "load_ecis_jsonl",
]
