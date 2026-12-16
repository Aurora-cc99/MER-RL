"""Loaders, emotion taxonomies, and fold generators for the five ME benchmarks.

Implements Section V-A and Supplementary Section B.3:
  - Benchmarks: CASME II (255), SAMM (159), CAS(ME)^3 Part A (943),
    DFME-Train (1,856 total / 1,118 seven-class subset), DFME-Test-A (474),
    DFME-Test-B (299), and 4DME (267) -> 4,253 total instances in ME-ECIS.
  - Strict fold isolation: LOSO, LODO, Unseen cross-dataset, and DFME Train -> Test-A/B.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..config import PathsConfig
from ..knowledge.au_anatomy import ALL_19_AUS, CORE_12_AUS
from ..knowledge.maumg import EMOTION_COARSE_MAP
from ..schemas import ALL_FINE_EMOTIONS, COARSE_EMOTIONS, MESample
from .paths import (
    DATASET_FPS,
    DatasetPathError,
    format_frame_filename,
    resolve_dataset_frame_dir,
    resolve_dataset_label_file,
    sample_keyframe_indices,
)

LOGGER = logging.getLogger(__name__)

# Benchmark-specific fine-grained taxonomies matching Tables I, III, IV, V
BENCHMARK_TAXONOMIES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "casme2": {
        "3class": COARSE_EMOTIONS,
        "5class": ("happiness", "disgust", "repression", "surprise", "other"),
    },
    "samm": {
        "3class": COARSE_EMOTIONS,
        "5class": ("happiness", "anger", "contempt", "surprise", "other"),
        "8class": (
            "happiness",
            "surprise",
            "disgust",
            "anger",
            "fear",
            "sadness",
            "contempt",
            "other",
        ),
    },
    "casme3": {
        "3class": COARSE_EMOTIONS,
        "6class": ("happiness", "surprise", "disgust", "anger", "fear", "sadness"),
        "7class": (
            "happiness",
            "surprise",
            "disgust",
            "anger",
            "fear",
            "sadness",
            "other",
        ),
    },
    "dfme": {
        "7class": (
            "happiness",
            "surprise",
            "disgust",
            "anger",
            "fear",
            "sadness",
            "contempt",
        ),
        "8class": (
            "happiness",
            "surprise",
            "disgust",
            "anger",
            "fear",
            "sadness",
            "contempt",
            "other",
        ),
    },
    "4dme": {
        "3class": COARSE_EMOTIONS,
        "5class": ("happiness", "surprise", "negative", "repression", "other"),
    },
}

_LABEL_SYNONYMS: Dict[str, str] = {
    "happy": "happiness",
    "happiness": "happiness",
    "positive": "happiness",
    "surprise": "surprise",
    "surprised": "surprise",
    "disgust": "disgust",
    "anger": "anger",
    "angry": "anger",
    "fear": "fear",
    "fearful": "fear",
    "sad": "sadness",
    "sadness": "sadness",
    "contempt": "contempt",
    "repression": "repression",
    "tense": "other",
    "others": "other",
    "other": "other",
}


def canonicalize_emotion(raw: str) -> Tuple[str, str]:
    """Map raw dataset emotion string to (fine_label, coarse_label)."""
    cleaned = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    fine = _LABEL_SYNONYMS.get(cleaned, "other")
    if fine not in ALL_FINE_EMOTIONS:
        fine = "other"
    coarse = EMOTION_COARSE_MAP.get(fine, "negative")
    if cleaned in COARSE_EMOTIONS:
        coarse = cleaned
    return fine, coarse


def normalize_emotion_for_protocol(
    fine_label: str,
    coarse_label: str,
    benchmark: str,
    task_classes: str = "3class",
) -> str:
    """Project canonical prediction/reference into the target benchmark class space."""
    if task_classes == "3class":
        if coarse_label in COARSE_EMOTIONS:
            return coarse_label
        return EMOTION_COARSE_MAP.get(fine_label, "negative")

    allowed = BENCHMARK_TAXONOMIES.get(benchmark, {}).get(task_classes, ALL_FINE_EMOTIONS)
    fine = (fine_label or "").strip().lower()
    if fine in allowed:
        return fine
    if "negative" in allowed and EMOTION_COARSE_MAP.get(fine) == "negative":
        return "negative"
    return "other" if "other" in allowed else allowed[-1]


def parse_au_annotation(raw: object) -> List[str]:
    """Parse FACS AU strings such as '4+7+10', 'L12+R14', 'AU1, AU2' into sorted AU codes."""
    if raw is None:
        return []
    text = str(raw).strip().replace("＋", "+").replace("，", ",").replace("/", "+")
    if not text or text.lower() in ("nan", "none", "null"):
        return []
    out: List[str] = []
    for part in text.replace(",", "+").replace(";", "+").split("+"):
        token = part.strip().upper()
        if not token:
            continue
        side = ""
        if token.startswith(("L", "R")) and any(ch.isdigit() for ch in token):
            side = token[0]
            token = token[1:]
        elif token.endswith(("L", "R")) and any(ch.isdigit() for ch in token[:-1]):
            side = token[-1]
            token = token[:-1]
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            continue
        num = int(digits)
        if 1 <= num <= 64:
            code = f"AU{num}{side}"
            if code not in out:
                out.append(code)
    return sorted(out, key=lambda c: (int("".join(ch for ch in c if ch.isdigit())), c))


def core_12_au_vector(aus: Sequence[str]) -> np.ndarray:
    """Binary indicator vector y^{AU} in {0, 1}^{12} over the 12 core evaluated AUs."""
    base_set = {
        f"AU{int(''.join(ch for ch in str(a) if ch.isdigit()))}"
        for a in aus
        if any(ch.isdigit() for ch in str(a))
    }
    return np.array([1.0 if au in base_set else 0.0 for au in CORE_12_AUS], dtype=np.float32)


def all_19_au_vector(aus: Sequence[str]) -> np.ndarray:
    """Binary indicator vector y^{AU} in {0, 1}^{19} over the full 19-AU MAUMG inventory."""
    base_set = {
        f"AU{int(''.join(ch for ch in str(a) if ch.isdigit()))}"
        for a in aus
        if any(ch.isdigit() for ch in str(a))
    }
    return np.array([1.0 if au in base_set else 0.0 for au in ALL_19_AUS], dtype=np.float32)


@dataclass
class DatasetBundle:
    """Loaded benchmark dataset with subject-level indexing."""

    source: str
    samples: List[MESample] = field(default_factory=list)
    fps: float = 200.0
    n_keyframes: int = 8

    def __len__(self) -> int:
        return len(self.samples)

    def subjects(self) -> List[str]:
        return sorted({s.subject for s in self.samples if s.subject})

    def by_subject(self, subject: str) -> List[MESample]:
        return [s for s in self.samples if s.subject == subject]

    def summary(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "n_samples": len(self.samples),
            "n_subjects": len(self.subjects()),
            "fps": self.fps,
        }


def _read_tabular_rows(label_file: Path) -> List[Dict[str, Any]]:
    suffix = label_file.suffix.lower()
    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in label_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".json":
        payload = json.loads(label_file.read_text(encoding="utf-8"))
        return list(payload) if isinstance(payload, list) else list(payload.get("samples", []))
    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with label_file.open("r", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh, delimiter=delim))
    if suffix in (".xlsx", ".xls"):
        import openpyxl

        wb = openpyxl.load_workbook(label_file, read_only=True, data_only=True)
        ws = wb.active
        all_rows = list(ws.iter_rows(values_only=True))
        if not all_rows:
            return []
        # Auto-detect actual header row (official SAMM spreadsheets place 13 title rows above headers)
        header_markers = {"subject", "filename", "onset", "onset frame", "onsetframe", "clip", "video"}
        header_row_idx = 0
        for r_idx, row in enumerate(all_rows[:25]):
            if row is None:
                continue
            tokens = {str(c).strip().lower() for c in row if c is not None}
            if len(tokens & header_markers) >= 2:
                header_row_idx = r_idx
                break
        header = [
            str(c).strip() if c is not None else "" for c in all_rows[header_row_idx]
        ]
        records: List[Dict[str, Any]] = []
        for row in all_rows[header_row_idx + 1 :]:
            if row is None or all(v is None or str(v).strip() == "" for v in row):
                continue
            records.append(
                {header[i]: row[i] for i in range(min(len(header), len(row))) if header[i]}
            )
        return records
    raise ValueError(f"Unsupported annotation file format: {label_file}")


def _parse_frame_int(raw: Any, fallback: Optional[int] = None) -> Optional[int]:
    """Parse integer frame index safely, tolerating '/', '-', 'NaN', or float strings."""
    if raw is None:
        return fallback
    text = str(raw).strip()
    if not text or text in ("/", "-", "\\", "nan", "NaN", "None", "N/A"):
        return fallback
    try:
        return int(round(float(text)))
    except (TypeError, ValueError):
        digits = "".join(ch for ch in text if ch.isdigit())
        return int(digits) if digits else fallback


def _resolve_clip_rel_dir(source: str, subject: str, clip: str, frame_root: Path) -> str:
    """Resolve dataset-specific relative clip directory (CASME II subXX, CAS(ME)^3 color, SAMM)."""
    candidates: List[str] = []
    if source == "casme2":
        sub_norm = subject if subject.lower().startswith("sub") else f"sub{int(subject):02d}" if subject.isdigit() else f"sub{subject}"
        candidates.extend([f"{sub_norm}/{clip}", f"{subject}/{clip}"])
    elif source == "casme3":
        candidates.extend([f"{subject}/{clip}/color", f"{subject}/{clip}"])
    elif source == "samm":
        candidates.extend([f"{subject}/{clip}", clip])
    else:
        candidates.extend([f"{subject}/{clip}", clip])

    for cand in candidates:
        if (frame_root / cand).is_dir():
            return cand
    return candidates[0]


def _pick_field(row: Dict[str, Any], candidates: Sequence[str], default: Any = "") -> Any:
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for cand in candidates:
        key = cand.lower()
        if key in lowered and lowered[key] is not None and str(lowered[key]).strip() != "":
            return lowered[key]
    return default


def load_benchmark(
    source: str,
    paths_cfg: PathsConfig,
    n_keyframes: int = 8,
    seven_class_only: bool = False,
    exclude_composite_4dme: bool = True,
) -> DatasetBundle:
    """Load a benchmark source from configured local annotation and frame directories."""
    label_file = resolve_dataset_label_file(source, paths_cfg)
    if not label_file.is_file():
        raise DatasetPathError(f"Annotation file does not exist: {label_file}")
    frame_root = resolve_dataset_frame_dir(source, paths_cfg)

    rows = _read_tabular_rows(label_file)
    samples: List[MESample] = []
    dfme_7 = set(BENCHMARK_TAXONOMIES["dfme"]["7class"])

    for idx, row in enumerate(rows):
        subject = str(
            _pick_field(row, ("subject", "Subject", "sub", "Participant", "SubjectID"), f"sub{idx:03d}")
        ).strip()
        clip = str(
            _pick_field(row, ("filename", "Filename", "clip", "Video", "ClipName", "Emotion_Clip"), f"clip_{idx:04d}")
        ).strip()
        onset = _parse_frame_int(
            _pick_field(row, ("onset", "OnsetFrame", "Onset Frame", "Onset", "start_frame"), 0),
            fallback=0,
        ) or 0
        offset_raw = _pick_field(
            row, ("offset", "OffsetFrame", "Offset Frame", "Offset", "end_frame"), onset
        )
        apex_raw = _pick_field(row, ("apex", "ApexFrame", "Apex Frame", "Apex"), None)
        offset = _parse_frame_int(offset_raw, fallback=onset)
        if offset is None or offset < onset:
            offset = onset
        # Official CASME II / CAS(ME)^3 spreadsheets occasionally mark Apex as '/'; use midpoint
        apex = _parse_frame_int(apex_raw, fallback=(onset + offset) // 2)
        if apex is None or not (onset <= apex <= max(onset, offset)):
            apex = (onset + offset) // 2

        raw_emo = str(
            _pick_field(
                row,
                ("emotion", "Estimated Emotion", "Objective Classes", "Objective class", "Emotion", "label"),
                "other",
            )
        ).strip()
        # Supplementary Fig. 1: Composite-label samples in 4DME are excluded from standard single-label protocol
        if exclude_composite_4dme and source == "4dme" and ("+" in raw_emo or "/" in raw_emo):
            continue

        fine, coarse = canonicalize_emotion(raw_emo)
        if seven_class_only and source.startswith("dfme") and fine not in dfme_7:
            continue

        raw_au = _pick_field(row, ("au", "Action Units", "AU", "ActionUnits", "AUs"), "")
        aus = parse_au_annotation(raw_au)
        kf_indices = sample_keyframe_indices(onset, apex, offset, n_keyframes=n_keyframes)
        rel_dir = _resolve_clip_rel_dir(source, subject, clip, frame_root)
        kf_rels = [f"{rel_dir}/{format_frame_filename(source, k)}" for k in kf_indices]

        sample_id = str(_pick_field(row, ("sample_id", "id"), f"{source}_{subject}_{clip}_{idx:04d}"))
        split = "test" if "test" in source else "train"
        samples.append(
            MESample(
                sample_id=sample_id,
                dataset=source,
                subject=subject,
                clip=clip,
                onset=onset,
                apex=apex,
                offset=offset,
                fine_label=fine,
                coarse_label=coarse,
                raw_label=raw_emo,
                aus=aus,
                keyframe_rels=kf_rels,
                rise_flow_rel=f"{rel_dir}/flow_rise.npy",
                fall_flow_rel=f"{rel_dir}/flow_fall.npy",
                split=split,
            )
        )

    return DatasetBundle(
        source=source,
        samples=samples,
        fps=DATASET_FPS.get(source, 200.0),
        n_keyframes=n_keyframes,
    )


def loso_splits(bundle: DatasetBundle) -> List[Tuple[str, List[MESample], List[MESample]]]:
    """Strict Leave-One-Subject-Out (LOSO) fold generator.

    Returns [(held_out_subject, train_samples, test_samples), ...].
    """
    folds: List[Tuple[str, List[MESample], List[MESample]]] = []
    for subj in bundle.subjects():
        test_fold = [s for s in bundle.samples if s.subject == subj]
        train_fold = [s for s in bundle.samples if s.subject != subj]
        if train_fold and test_fold:
            folds.append((subj, train_fold, test_fold))
    return folds


def lodo_splits(
    bundles: Sequence[DatasetBundle],
) -> List[Tuple[str, List[MESample], List[MESample]]]:
    """Strict Leave-One-Dataset-Out (LODO) cross-dataset fold generator (Table II)."""
    if len(bundles) < 2:
        raise ValueError("LODO requires at least two DatasetBundles.")
    folds: List[Tuple[str, List[MESample], List[MESample]]] = []
    for held in bundles:
        test_fold = list(held.samples)
        train_fold = [s for b in bundles if b.source != held.source for s in b.samples]
        folds.append((held.source, train_fold, test_fold))
    return folds


def unseen_dataset_split(
    train_bundles: Sequence[DatasetBundle],
    target_bundle: DatasetBundle,
) -> Tuple[str, List[MESample], List[MESample]]:
    """Strict unseen cross-dataset protocol excluding target_bundle from training."""
    target_name = target_bundle.source
    train_samples = [
        s for b in train_bundles if b.source != target_name for s in b.samples
    ]
    return target_name, train_samples, list(target_bundle.samples)


def dfme_cross_domain_splits(
    dfme_train: DatasetBundle,
    dfme_test_a: Optional[DatasetBundle] = None,
    dfme_test_b: Optional[DatasetBundle] = None,
) -> Dict[str, Tuple[List[MESample], List[MESample]]]:
    """Strict DFME Train -> Test-A / Test-B cross-domain splits (Table III)."""
    splits: Dict[str, Tuple[List[MESample], List[MESample]]] = {}
    if dfme_test_a is not None:
        splits["Test-A"] = (list(dfme_train.samples), list(dfme_test_a.samples))
    if dfme_test_b is not None:
        splits["Test-B"] = (list(dfme_train.samples), list(dfme_test_b.samples))
    return splits


__all__ = [
    "BENCHMARK_TAXONOMIES",
    "DatasetBundle",
    "canonicalize_emotion",
    "normalize_emotion_for_protocol",
    "parse_au_annotation",
    "core_12_au_vector",
    "all_19_au_vector",
    "load_benchmark",
    "loso_splits",
    "lodo_splits",
    "unseen_dataset_split",
    "dfme_cross_domain_splits",
]
