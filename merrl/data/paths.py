"""Dataset path resolvers for the five public benchmarks in MER-RL.

All local filesystem paths default to empty strings ("") so no private local paths
are exposed in version control. Configure paths in configs/mer_rl.yaml or via
MERRL_PATHS__* environment variables before running on local data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import PathsConfig

BENCHMARKS: Tuple[str, ...] = ("casme2", "samm", "casme3", "dfme", "4dme")
DATASET_SOURCES: Tuple[str, ...] = (
    "casme2",
    "samm",
    "casme3",
    "dfme_train",
    "dfme_test_a",
    "dfme_test_b",
    "4dme",
)

DATASET_FPS: Dict[str, float] = {
    "casme2": 200.0,
    "samm": 200.0,
    "casme3": 30.0,
    "dfme_train": 200.0,
    "dfme_test_a": 200.0,
    "dfme_test_b": 200.0,
    "4dme": 60.0,
}

DATASET_RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "casme2": (640, 480),
    "samm": (2040, 1088),
    "casme3": (1280, 720),
    "dfme_train": (1024, 768),
    "dfme_test_a": (1024, 768),
    "dfme_test_b": (1024, 768),
    "4dme": (1280, 720),
}

# All relative path defaults are intentionally empty ("") for public release.
DEFAULT_FRAME_REL: Dict[str, str] = {src: "" for src in DATASET_SOURCES}
DEFAULT_LABEL_REL: Dict[str, str] = {src: "" for src in DATASET_SOURCES}

DATASET_FRAME_FORMAT: Dict[str, Tuple[str, int]] = {
    "casme2": ("reg_img", 0),
    "samm": ("", 4),
    "casme3": ("", 0),
    "dfme_train": ("", 4),
    "dfme_test_a": ("", 4),
    "dfme_test_b": ("", 4),
    "4dme": ("Frame_", 9),
}


class DatasetPathError(FileNotFoundError):
    """Raised when a required local dataset/flow/annotation path is left empty."""


def _validate_source(source: str) -> str:
    key = (source or "").strip().lower()
    if key == "dfme":
        key = "dfme_train"
    if key not in DATASET_SOURCES:
        raise KeyError(
            f"Unknown dataset source {source!r}; expected one of {DATASET_SOURCES}"
        )
    return key


def resolve_dataset_frame_dir(source: str, paths_cfg: PathsConfig) -> Path:
    """Resolve frame root directory for a dataset source; fails cleanly if empty."""
    key = _validate_source(source)
    root_raw = (paths_cfg.dataset_root or "").strip()
    rel_raw = (paths_cfg.dataset_frame_rel.get(key, "") or "").strip()
    if not root_raw and not rel_raw:
        raise DatasetPathError(
            f"Dataset path for '{key}' is empty. Set `paths.dataset_root` and "
            f"`paths.dataset_frame_rel.{key}` in configs/mer_rl.yaml (or via "
            f"MERRL_PATHS__DATASET_ROOT)."
        )
    rel_path = Path(rel_raw) if rel_raw else Path()
    if rel_path.is_absolute():
        return rel_path
    if not root_raw:
        raise DatasetPathError(
            f"`paths.dataset_root` is empty while `paths.dataset_frame_rel.{key}` "
            "is relative. Provide an absolute root locally."
        )
    return Path(root_raw) / rel_path


def resolve_dataset_flow_dir(source: str, paths_cfg: PathsConfig) -> Path:
    """Resolve precomputed two-phase optical-flow directory; fails cleanly if empty."""
    key = _validate_source(source)
    flow_raw = (paths_cfg.flow_root or "").strip()
    rel_raw = (paths_cfg.dataset_frame_rel.get(key, "") or "").strip()
    if not flow_raw:
        raise DatasetPathError(
            f"Optical-flow root (`paths.flow_root`) is empty for '{key}'. "
            "Set `paths.flow_root` in configs/mer_rl.yaml or MERRL_PATHS__FLOW_ROOT."
        )
    base = Path(flow_raw)
    if rel_raw and not Path(rel_raw).is_absolute():
        return base / rel_raw
    return base / key


def resolve_dataset_label_file(source: str, paths_cfg: PathsConfig) -> Path:
    """Resolve annotation spreadsheet/CSV/JSONL path; fails cleanly if empty."""
    key = _validate_source(source)
    rel_raw = (paths_cfg.dataset_label_rel.get(key, "") or "").strip()
    root_raw = (paths_cfg.dataset_root or "").strip()
    if not rel_raw:
        raise DatasetPathError(
            f"Annotation label path (`paths.dataset_label_rel.{key}`) is empty. "
            "Set it locally in configs/mer_rl.yaml before loading annotations."
        )
    label_path = Path(rel_raw)
    if label_path.is_absolute():
        return label_path
    if not root_raw:
        raise DatasetPathError(
            f"`paths.dataset_root` is empty while `paths.dataset_label_rel.{key}` is relative."
        )
    return Path(root_raw) / label_path


def resolve_ecis_dir(paths_cfg: PathsConfig) -> Path:
    """Resolve ME-ECIS JSONL storage directory; fails cleanly if empty."""
    raw = (paths_cfg.ecis_root or "").strip()
    if not raw:
        raise DatasetPathError(
            "`paths.ecis_root` is empty. Set `paths.ecis_root` in configs/mer_rl.yaml "
            "or pass --ecis-path explicitly."
        )
    return Path(raw)


def sample_keyframe_indices(onset: int, apex: int, offset: int, n_keyframes: int = 8) -> List[int]:
    """Sample K_f phase-anchored keyframes spanning [onset, apex] and [apex, offset]."""
    k_f = max(3, int(n_keyframes))
    lo = int(min(onset, apex, offset))
    hi = int(max(onset, apex, offset))
    mid = int(min(max(apex, lo), hi))
    if hi <= lo:
        return [lo] * k_f
    n_rise = max(2, k_f // 2)
    n_fall = max(2, k_f - n_rise + 1)
    rise = [int(round(lo + (mid - lo) * i / max(1, n_rise - 1))) for i in range(n_rise)]
    fall = [int(round(mid + (hi - mid) * i / max(1, n_fall - 1))) for i in range(n_fall)]
    merged = rise + fall[1:]
    while len(merged) < k_f:
        merged.append(hi)
    return merged[:k_f]


def format_frame_filename(
    source: str,
    frame_idx: int,
    ext: str = ".jpg",
    prefix: Optional[str] = None,
    digits: Optional[int] = None,
) -> str:
    key = _validate_source(source)
    def_prefix, def_digits = DATASET_FRAME_FORMAT[key]
    p = def_prefix if prefix is None else prefix
    d = def_digits if digits is None else digits
    body = f"{frame_idx:0{d}d}" if d > 0 else str(frame_idx)
    return f"{p}{body}{ext}"


__all__ = [
    "BENCHMARKS",
    "DATASET_SOURCES",
    "DATASET_FPS",
    "DATASET_RESOLUTIONS",
    "DEFAULT_FRAME_REL",
    "DEFAULT_LABEL_REL",
    "DATASET_FRAME_FORMAT",
    "DatasetPathError",
    "resolve_dataset_frame_dir",
    "resolve_dataset_flow_dir",
    "resolve_dataset_label_file",
    "resolve_ecis_dir",
    "sample_keyframe_indices",
    "format_frame_filename",
]
