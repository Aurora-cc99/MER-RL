"""ME-ECIS: Micro-Expression Evidence-grounded Causal Instruction Set builder & loader.

Constructs Question-Thought-Answer (Q-T-A) causal instruction records (Section I,
Section III-A, and Supplementary Appendix A.1 & Section C) pairing two-phase ROI
optical-flow records with fold-isolated MAUMG priors and verified five-layer HIP
reasoning chains (<think> L1..L5 </think> <answer> ... </answer>).

All stored paths inside ECISRecord are strictly relative/anonymized — no local
machine paths are ever written into JSONL outputs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ..config import MERRLConfig
from ..knowledge.maumg import MAUMGGuide
from ..schemas import MESample, PhaseROIMotionRecord, QTAResponse


@dataclass
class ECISRecord:
    """Single Q-T-A record in the 4,253-sample ME-ECIS corpus."""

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


class MEECISBuilder:
    """Builds fold-isolated ME-ECIS Q-T-A records from MESample + ROI motion measurements."""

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
        )

        return ECISRecord(
            record_id=sample.sample_id,
            dataset=sample.dataset,
            subject=sample.subject,
            clip=sample.clip,
            split=sample.split,
            question=user_prompt,
            system_prompt=sys_prompt,
            motion_records=[r.to_l1_dict() for r in roi_records],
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
    "save_ecis_jsonl",
    "load_ecis_jsonl",
]
