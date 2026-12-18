from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ..config import MERRLConfig
from ..evidence.expert_description import ExpertDescriptionAnalyzer
from ..knowledge.au_anatomy import ALL_19_AUS, canonical_au_code, linked_rois_of
from ..knowledge.maumg import MAUMGGuide
from ..schemas import MESample, PhaseROIMotionRecord, QTAResponse


@dataclass
class ECISRecord:

    record_id: str
    dataset: str
    subject: str
    clip: str
    split: str
    question: str
    system_prompt: str
    motion_records: List[Dict[str, Any]] = field(default_factory=list)
    motion_supported_aus: List[str] = field(default_factory=list)
    activated_aus: List[str] = field(default_factory=list)
    target_response: str = ""
    fine_label: str = ""
    coarse_label: str = ""
    gt_aus: List[str] = field(default_factory=list)
    keyframe_rels: List[str] = field(default_factory=list)
    rise_flow_rel: str = ""
    fall_flow_rel: str = ""

    def to_messages(self) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": self.target_response},
        ]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ECISRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def motion_records_from_ecis(
    rec: ECISRecord, analyzer: Optional[ExpertDescriptionAnalyzer] = None,
) -> List[PhaseROIMotionRecord]:
    analyzer = analyzer or ExpertDescriptionAnalyzer()
    result = []
    for row in rec.motion_records:
        fields = {k: v for k, v in row.items() if k in PhaseROIMotionRecord.__dataclass_fields__}
        if "kappa_m" not in fields:
            fields["kappa_m"] = analyzer.magnitude_credibility(row["magnitude_px"])
        if "kappa_c" not in fields:
            fields["kappa_c"] = analyzer.coherence_credibility(row["coherence"])
        fields.setdefault("region_name", "")
        fields.setdefault("direction_label", "")
        fields.setdefault("magnitude_class", analyzer.classify_magnitude(row["magnitude_px"]))
        fields.setdefault("coherence_label", analyzer.classify_coherence(row["coherence"]))
        fields.setdefault("below_gate", row["magnitude_px"] <= analyzer.cfg.mag_gate_px)
        result.append(PhaseROIMotionRecord(**fields))
    return result


def fit_motion_priors(
    samples: Sequence[MESample],
    motions: Iterable[Sequence[PhaseROIMotionRecord]],
    config: MERRLConfig,
    fold_name: str,
) -> MAUMGGuide:
    if not samples:
        raise ValueError(f"No training records in {fold_name}")
    measurements = {au: [] for au in ALL_19_AUS}
    for sample, records in zip(samples, motions, strict=True):
        if sample.split.lower() != "train" or sample.dataset.lower() in {"dfme_test_a", "dfme_test_b"}:
            raise ValueError(f"Non-training record in {fold_name}: {sample.sample_id}")
        for au in {canonical_au_code(a) for a in sample.aus} & measurements.keys():
            primary = linked_rois_of(au, include_secondary=False)
            mags = [float(m.magnitude_px) for m in records if m.roi in primary]
            if mags:
                measurements[au].append(max(mags))
    return MAUMGGuide.fit_from_fold(
        samples, config=config.maumg, fold_name=fold_name, roi_magnitudes=measurements
    )


def fit_ecis_priors(
    train_records: Sequence[ECISRecord], config: MERRLConfig, fold_name: str,
) -> MAUMGGuide:
    samples = [
        MESample(
            sample_id=rec.record_id, dataset=rec.dataset, subject=rec.subject,
            clip=rec.clip, onset=0, apex=0, offset=0, fine_label=rec.fine_label,
            coarse_label=rec.coarse_label, aus=list(rec.gt_aus), split=rec.split,
        )
        for rec in train_records
    ]
    analyzer = ExpertDescriptionAnalyzer(config.evidence)
    motions = (motion_records_from_ecis(rec, analyzer) for rec in train_records)
    return fit_motion_priors(samples, motions, config, fold_name)


class MEECISBuilder:

    def __init__(self, config: MERRLConfig, maumg: MAUMGGuide) -> None:
        self.config = config
        self.maumg = maumg

    def build_record(
        self,
        sample: MESample,
        roi_records: Sequence[PhaseROIMotionRecord],
        enforce_gt_supervision: bool = True,
    ) -> ECISRecord:
        from ..hip.layers import HIPReasoner
        from ..hip.templates import build_qta_system_prompt, build_qta_user_prompt

        reasoner = HIPReasoner(self.config, self.maumg)
        qta: QTAResponse = reasoner.synthesize_chain(
            roi_records=roi_records,
            gt_emotion=sample.fine_label if (enforce_gt_supervision and sample.split == "train") else None,
            gt_aus=sample.aus if (enforce_gt_supervision and sample.split == "train") else None,
        )
        motion_supported = reasoner.compute_motion_supported_aus(roi_records)
        sys_prompt = build_qta_system_prompt()
        user_prompt = build_qta_user_prompt(
            roi_records=roi_records,
            dataset=sample.dataset,
            include_motion=False,
        )

        return ECISRecord(
            record_id=sample.sample_id,
            dataset=sample.dataset,
            subject=sample.subject,
            clip=sample.clip,
            split=sample.split,
            question=user_prompt,
            system_prompt=sys_prompt,
            motion_records=[asdict(r) for r in roi_records],
            motion_supported_aus=sorted(motion_supported),
            activated_aus=qta.activated_aus,
            target_response=qta.serialize(),
            fine_label=sample.fine_label,
            coarse_label=sample.coarse_label,
            gt_aus=list(sample.aus),
            keyframe_rels=list(sample.keyframe_rels),
            rise_flow_rel=sample.rise_flow_rel,
            fall_flow_rel=sample.fall_flow_rel,
        )

    def build_corpus(
        self,
        samples: Sequence[MESample],
        motion_extractor: Callable[[MESample], Sequence[PhaseROIMotionRecord]],
        enforce_gt_supervision: bool = True,
    ) -> List[ECISRecord]:
        records: List[ECISRecord] = []
        for sample in samples:
            roi_records = motion_extractor(sample)
            records.append(
                self.build_record(
                    sample=sample,
                    roi_records=roi_records,
                    enforce_gt_supervision=enforce_gt_supervision,
                )
            )
        return records


def _record_key(rec: ECISRecord) -> tuple[str, str, str]:
    return rec.dataset, rec.subject, rec.record_id


def save_training_split(records: Sequence[ECISRecord], directory: Path) -> None:
    keys = [_record_key(rec) for rec in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate ME-ECIS identifiers in training fold")
    (directory / "training_ids.json").write_text(json.dumps(keys), encoding="utf-8")


def alignment_split(records: Sequence[ECISRecord], sft_dir: Optional[Path]) -> List[ECISRecord]:
    eligible = [
        rec for rec in records
        if rec.split == "train" and rec.dataset.lower() not in {"dfme_test_a", "dfme_test_b"}
    ]
    if sft_dir is None:
        return eligible
    root = sft_dir.parent if sft_dir.name == "best_sft" else sft_dir
    manifest = root / "training_ids.json"
    if not manifest.is_file():
        return eligible
    keys = [tuple(key) for key in json.loads(manifest.read_text(encoding="utf-8"))]
    by_key = {_record_key(rec): rec for rec in eligible}
    if len(by_key) != len(eligible) or len(keys) != len(set(keys)) or set(keys) - by_key.keys():
        raise ValueError("The ME-ECIS inputs do not match the SFT training split")
    return [by_key[key] for key in keys]


def save_ecis_jsonl(records: Iterable[ECISRecord], output_path: Path | str) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return target


def load_ecis_jsonl(input_path: Path | str) -> List[ECISRecord]:
    target = Path(input_path)
    if not target.is_file():
        raise FileNotFoundError(f"ME-ECIS JSONL file not found: {target}")
    out: List[ECISRecord] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(ECISRecord.from_dict(json.loads(line)))
    return out


__all__ = [
    "ECISRecord",
    "MEECISBuilder",
    "alignment_split",
    "save_training_split",
    "fit_ecis_priors",
    "fit_motion_priors",
    "motion_records_from_ecis",
    "save_ecis_jsonl",
    "load_ecis_jsonl",
]
