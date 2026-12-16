"""Multi-dimensional AU Motion Guide (MAUMG) with strict fold-isolated estimation.

Implements Supplementary Appendix A.1 (Eq. A.1, Table A.1, Table A.2) and
Proposition 1 (Appendix B.1, Eq. B.1):
  - Diagnostic probabilities P(a | e) = n(e, a) / n(e) estimated strictly on each
    training fold (with fallback to Table A.1 priors when no training fold is supplied).
  - Partitioning into anchor A^+_e (P > tau_anc = 0.30), contextual A^0_e
    (tau_ctx = 0.10 < P <= 0.30), and noise A^-_e (P <= 0.10) sets.
  - Salience weights s(a, e) in {s_anchor = 3.0, s_ctx = 1.0, s_noise = 0.1}.
  - Fold-estimated AU motion thresholds tau^m_a, saturation magnitudes tau^sat_a,
    population AU co-occurrence matrix F^{pop} (Eq. A.3), and anatomical DAG prior
    W^{(0)} without emotion-to-AU edges (Eq. 5 & Appendix A.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import MAUMGConfig
from ..schemas import ADJUDICATED_EMOTIONS, ALL_FINE_EMOTIONS, MESample
from .au_anatomy import (
    ALL_19_AUS,
    AU_ANTAGONISTS,
    AU_PREFERRED_PHASE,
    AU_SYNERGISTS,
    canonical_au_code,
    linked_rois_of,
)

EMOTION_COARSE_MAP: Dict[str, str] = {
    "happiness": "positive",
    "surprise": "surprise",
    "disgust": "negative",
    "anger": "negative",
    "fear": "negative",
    "sadness": "negative",
    "contempt": "negative",
    "repression": "negative",
    "other": "negative",
}

COARSE_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "positive": ("happiness",),
    "surprise": ("surprise",),
    "negative": ("anger", "disgust", "sadness", "fear", "contempt", "repression"),
}

# Canonical MC-layer emotion prototypes A_{proto}(e) from Supplementary Table A.2
EMOTION_PROTOTYPES: Dict[str, Tuple[str, ...]] = {
    "happiness": ("AU6", "AU12"),
    "surprise": ("AU1", "AU2", "AU5"),
    "disgust": ("AU4", "AU7", "AU9", "AU10"),
    "anger": ("AU4", "AU7", "AU14"),
    "fear": ("AU4", "AU7", "AU24"),
    "sadness": ("AU14", "AU15", "AU17", "AU24"),
    "contempt": ("AU6", "AU12", "AU14"),
    "repression": ("AU14", "AU15", "AU17"),
    "other": (),
}

# Exact P(a | e) diagnostic probability table from Supplementary Table A.1
# Columns: (happiness, surprise, disgust, anger, fear, sadness, contempt, repression)
_TABLE_A1_ROWS: Dict[str, Tuple[float, float, float, float, float, float, float, float]] = {
    "AU1": (0.029, 0.680, 0.022, 0.045, 0.113, 0.082, 0.044, 0.000),
    "AU2": (0.018, 0.704, 0.014, 0.017, 0.048, 0.018, 0.055, 0.000),
    "AU4": (0.029, 0.066, 0.749, 0.557, 0.482, 0.248, 0.044, 0.030),
    "AU5": (0.022, 0.499, 0.032, 0.053, 0.141, 0.044, 0.039, 0.000),
    "AU6": (0.379, 0.006, 0.040, 0.028, 0.020, 0.036, 0.149, 0.000),
    "AU7": (0.027, 0.040, 0.362, 0.341, 0.318, 0.221, 0.072, 0.000),
    "AU9": (0.004, 0.000, 0.142, 0.031, 0.022, 0.009, 0.000, 0.000),
    "AU10": (0.047, 0.004, 0.110, 0.039, 0.030, 0.013, 0.088, 0.000),
    "AU12": (0.739, 0.009, 0.013, 0.003, 0.033, 0.022, 0.624, 0.061),
    "AU14": (0.067, 0.019, 0.050, 0.153, 0.072, 0.386, 0.118, 0.182),
    "AU15": (0.025, 0.001, 0.013, 0.003, 0.009, 0.164, 0.022, 0.364),
    "AU17": (0.029, 0.021, 0.027, 0.036, 0.059, 0.089, 0.022, 0.697),
    "AU20": (0.009, 0.000, 0.013, 0.011, 0.056, 0.000, 0.017, 0.000),
    "AU23": (0.007, 0.001, 0.006, 0.028, 0.015, 0.031, 0.000, 0.000),
    "AU24": (0.116, 0.019, 0.060, 0.092, 0.119, 0.337, 0.061, 0.030),
    "AU25": (0.004, 0.023, 0.006, 0.003, 0.009, 0.009, 0.011, 0.030),
    "AU26": (0.000, 0.006, 0.001, 0.000, 0.004, 0.000, 0.006, 0.000),
    "AU38": (0.011, 0.003, 0.002, 0.006, 0.004, 0.002, 0.000, 0.000),
    "AU43": (0.000, 0.000, 0.000, 0.017, 0.000, 0.002, 0.000, 0.000),
}

DEFAULT_DIAGNOSTIC_PROB: Dict[str, Dict[str, float]] = {
    emo: {au: float(_TABLE_A1_ROWS[au][col_idx]) for au in ALL_19_AUS}
    for col_idx, emo in enumerate(ADJUDICATED_EMOTIONS)
}

# Default AU magnitude thresholds tau^m_a and saturation thresholds tau^sat_a (in pixels)
DEFAULT_TAU_MAG: Dict[str, float] = {
    "AU1": 0.20,
    "AU2": 0.20,
    "AU4": 0.20,
    "AU5": 0.18,
    "AU6": 0.22,
    "AU7": 0.18,
    "AU9": 0.24,
    "AU10": 0.22,
    "AU12": 0.22,
    "AU14": 0.22,
    "AU15": 0.22,
    "AU17": 0.20,
    "AU20": 0.22,
    "AU23": 0.20,
    "AU24": 0.20,
    "AU25": 0.22,
    "AU26": 0.25,
    "AU38": 0.18,
    "AU43": 0.22,
}

DEFAULT_TAU_SAT: Dict[str, float] = {
    "AU1": 0.68,
    "AU2": 0.88,
    "AU4": 0.66,
    "AU5": 0.54,
    "AU6": 0.80,
    "AU7": 0.62,
    "AU9": 0.75,
    "AU10": 0.80,
    "AU12": 0.80,
    "AU14": 0.72,
    "AU15": 0.55,
    "AU17": 0.45,
    "AU20": 0.70,
    "AU23": 0.65,
    "AU24": 0.78,
    "AU25": 0.80,
    "AU26": 0.90,
    "AU38": 0.60,
    "AU43": 0.75,
}


def noise_suppression_ratio(
    n_anc: int,
    n_noise: int,
    s_anchor: float = 3.0,
    s_noise: float = 0.1,
) -> float:
    """Proposition 1 (Appendix B.1, Eq. B.1): Noise-AU suppression ratio zeta.

    For n_anc = 2 and n_noise = 4 under default weights (3.0, 0.1),
    zeta = (30 * 2 + 4) / (2 + 4) = 64 / 6 >= 10.6667.
    """
    if n_anc + n_noise <= 0 or s_noise <= 0:
        return 1.0
    numerator = s_anchor * n_anc + s_noise * n_noise
    denominator = s_noise * (n_anc + n_noise)
    return float(numerator / denominator)


@dataclass
class MAUMGGuide:
    """Fold-isolated Multi-dimensional AU Motion Guide (MAUMG)."""

    config: MAUMGConfig = field(default_factory=MAUMGConfig)
    p_au_given_emo: Dict[str, Dict[str, float]] = field(default_factory=dict)
    tau_mag: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TAU_MAG))
    tau_sat: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TAU_SAT))
    co_occurrence_prior: Optional[np.ndarray] = None
    au_edge_prior: Dict[Tuple[str, str], float] = field(default_factory=dict)
    fold_name: str = "default_table_a1"
    n_train_samples: int = 0

    def __post_init__(self) -> None:
        if not self.p_au_given_emo:
            self.p_au_given_emo = {
                emo: dict(probs) for emo, probs in DEFAULT_DIAGNOSTIC_PROB.items()
            }
        if self.co_occurrence_prior is None:
            self.co_occurrence_prior = self._default_co_occurrence_matrix()
        if not self.au_edge_prior:
            self.au_edge_prior = self._default_au_edge_prior()

    def _default_co_occurrence_matrix(self) -> np.ndarray:
        n = len(ALL_19_AUS)
        idx = {au: i for i, au in enumerate(ALL_19_AUS)}
        mat = np.zeros((n, n), dtype=np.float32)
        for u, v in AU_SYNERGISTS:
            if u in idx and v in idx:
                mat[idx[u], idx[v]] = 0.45
                mat[idx[v], idx[u]] = 0.45
        return mat

    def _default_au_edge_prior(self) -> Dict[Tuple[str, str], float]:
        edges: Dict[Tuple[str, str], float] = {}
        synergist_set = set(AU_SYNERGISTS) | {(b, a) for a, b in AU_SYNERGISTS}
        antagonist_set = set(AU_ANTAGONISTS) | {(b, a) for a, b in AU_ANTAGONISTS}
        for u in ALL_19_AUS:
            for v in ALL_19_AUS:
                if u == v:
                    continue
                if (u, v) in synergist_set:
                    edges[(u, v)] = 0.55
                elif (u, v) in antagonist_set:
                    edges[(u, v)] = -0.85
                else:
                    edges[(u, v)] = -0.15
        return edges

    @classmethod
    def fit_from_fold(
        cls,
        train_samples: Sequence[MESample],
        config: Optional[MAUMGConfig] = None,
        fold_name: str = "fold_train",
        laplace_prior_weight: float = 3.0,
        roi_magnitudes: Optional[Dict[str, List[float]]] = None,
    ) -> "MAUMGGuide":
        """Estimate MAUMG P(a | e), F^{pop}, W^{(0)}, and thresholds strictly on train_samples.

        Held-out test samples NEVER enter this estimation (Supplementary Section B.3).
        """
        cfg = config or MAUMGConfig()
        emo_counts: Dict[str, int] = {e: 0 for e in ADJUDICATED_EMOTIONS}
        emo_au_counts: Dict[str, Dict[str, int]] = {
            e: {au: 0 for au in ALL_19_AUS} for e in ADJUDICATED_EMOTIONS
        }
        n_au = len(ALL_19_AUS)
        au_idx = {au: i for i, au in enumerate(ALL_19_AUS)}
        co_counts = np.zeros((n_au, n_au), dtype=np.float64)
        au_totals = np.zeros(n_au, dtype=np.float64)

        valid_samples = 0
        for sample in train_samples:
            emo = (sample.fine_label or "").strip().lower()
            sample_aus = {
                code
                for raw in sample.aus
                for code in [canonical_au_code(raw)]
                if code in au_idx
            }
            if sample_aus:
                valid_samples += 1
                indices = [au_idx[a] for a in sample_aus]
                for i in indices:
                    au_totals[i] += 1.0
                    for j in indices:
                        if i != j:
                            co_counts[i, j] += 1.0
            if emo in emo_counts:
                emo_counts[emo] += 1
                for a in sample_aus:
                    emo_au_counts[emo][a] += 1

        p_table: Dict[str, Dict[str, float]] = {}
        for emo in ADJUDICATED_EMOTIONS:
            n_e = emo_counts[emo]
            p_table[emo] = {}
            for au in ALL_19_AUS:
                prior_p = DEFAULT_DIAGNOSTIC_PROB[emo][au]
                if n_e > 0:
                    # Smoothed empirical fold estimate P(a | e) = n(e, a) / n(e)
                    emp_p = (emo_au_counts[emo][au] + laplace_prior_weight * prior_p) / (
                        n_e + laplace_prior_weight
                    )
                    p_table[emo][au] = round(float(emp_p), 4)
                else:
                    p_table[emo][au] = prior_p

        # Co-occurrence matrix F^{pop} (symmetric normalized conditional co-activation)
        f_pop = np.zeros((n_au, n_au), dtype=np.float32)
        for i in range(n_au):
            for j in range(n_au):
                if i == j:
                    continue
                denom = np.sqrt(max(au_totals[i], 1.0) * max(au_totals[j], 1.0))
                if co_counts[i, j] > 0:
                    f_pop[i, j] = float(np.clip(co_counts[i, j] / denom, 0.0, 1.0))
        guide = cls(
            config=cfg,
            p_au_given_emo=p_table,
            fold_name=fold_name,
            n_train_samples=len(train_samples),
        )
        if valid_samples > 0 and float(f_pop.sum()) > 0:
            guide.co_occurrence_prior = 0.7 * f_pop + 0.3 * guide._default_co_occurrence_matrix()

        # Fold-estimated directed prior W^{(0)} among AUs
        edge_prior = guide._default_au_edge_prior()
        for i, u in enumerate(ALL_19_AUS):
            for j, v in enumerate(ALL_19_AUS):
                if i == j:
                    continue
                if au_totals[i] >= 3.0:
                    cond = co_counts[i, j] / au_totals[i]
                    edge_prior[(u, v)] = round(
                        0.5 * edge_prior[(u, v)] + 0.5 * float(2.0 * cond - 0.3), 4
                    )
        guide.au_edge_prior = edge_prior

        # Optional fold-estimated magnitude thresholds from training optical-flow magnitudes
        if roi_magnitudes:
            for au, mags in roi_magnitudes.items():
                code = canonical_au_code(au)
                if code in guide.tau_mag and len(mags) >= 5:
                    arr = np.asarray(mags, dtype=np.float64)
                    guide.tau_mag[code] = round(
                        float(np.clip(np.percentile(arr, 20), 0.15, 0.35)), 4
                    )
                    guide.tau_sat[code] = round(
                        float(np.clip(np.percentile(arr, 85), 0.40, 1.20)), 4
                    )
        return guide

    def prob(self, au: str, emotion: str) -> float:
        code = canonical_au_code(au) or au
        emo = (emotion or "").strip().lower()
        return float(self.p_au_given_emo.get(emo, {}).get(code, 0.0))

    def prior_strength(self, emotion: str, au: str) -> float:
        """Prior strength xi_{e, a} normalized across anchors/contextual AUs of emotion e."""
        p = self.prob(au, emotion)
        emo = (emotion or "").strip().lower()
        probs = self.p_au_given_emo.get(emo, {})
        max_p = max(probs.values()) if probs else 1.0
        return round(float(p / max(max_p, 1e-6)), 4)

    def partition(self, emotion: str) -> Tuple[Set[str], Set[str], Set[str]]:
        """Return (A^+_e, A^0_e, A^-_e) per Eq. (A.1)."""
        emo = (emotion or "").strip().lower()
        if emo not in self.p_au_given_emo:
            return set(), set(), set(ALL_19_AUS)
        anchors: Set[str] = set()
        contextual: Set[str] = set()
        noise: Set[str] = set()
        for au in ALL_19_AUS:
            p = self.prob(au, emo)
            if p > self.config.tau_anc:
                anchors.add(au)
            elif p > self.config.tau_ctx:
                contextual.add(au)
            else:
                noise.add(au)
        return anchors, contextual, noise

    def anchor_aus(self, emotion: str) -> Set[str]:
        return self.partition(emotion)[0]

    def contextual_aus(self, emotion: str) -> Set[str]:
        return self.partition(emotion)[1]

    def noise_aus(self, emotion: str) -> Set[str]:
        return self.partition(emotion)[2]

    def salience_class(self, au: str, emotion: str) -> str:
        code = canonical_au_code(au) or au
        anchors, contextual, _ = self.partition(emotion)
        if code in anchors:
            return "anchor"
        if code in contextual:
            return "ctx"
        return "noise"

    def max_salience_class(self, au: str, candidate_emotions: Optional[Iterable[str]] = None) -> str:
        """Highest salience tier of AU across candidate emotions (used at L1 before routing)."""
        emotions = list(candidate_emotions or ADJUDICATED_EMOTIONS)
        tiers = {self.salience_class(au, e) for e in emotions}
        if "anchor" in tiers:
            return "anchor"
        if "ctx" in tiers:
            return "ctx"
        return "noise"

    def salience_weight(self, au: str, emotion: str) -> float:
        """Salience weight s(a, e) in {3.0, 1.0, 0.1} (Eq. A.1)."""
        tier = self.salience_class(au, emotion)
        if tier == "anchor":
            return float(self.config.s_anchor)
        if tier == "ctx":
            return float(self.config.s_ctx)
        return float(self.config.s_noise)

    def prototype_aus(self, emotion: str) -> Set[str]:
        emo = (emotion or "").strip().lower()
        return set(EMOTION_PROTOTYPES.get(emo, ()))

    def coarse_of(self, emotion: str) -> str:
        emo = (emotion or "").strip().lower()
        return EMOTION_COARSE_MAP.get(emo, "negative")

    def phase_roi_links(self, au: str, include_secondary: bool = True) -> List[Tuple[str, int]]:
        """Phase-ROI pairs Omega_a linked to AU a by MAUMG (Eq. 1)."""
        code = canonical_au_code(au) or au
        rois = linked_rois_of(code, include_secondary=include_secondary)
        pref = AU_PREFERRED_PHASE.get(code, "rise")
        other = "fall" if pref == "rise" else "rise"
        pairs = [(pref, r) for r in rois] + [(other, r) for r in rois]
        return pairs

    def build_dag_prior_matrix(self, active_aus: Sequence[str], target_emotion: str) -> np.ndarray:
        """Construct prior adjacency W^{(0)} over V = A_hat U {e_route} (Eq. 5 & Appendix A.3).

        Note: Emotion-to-AU edges are strictly forbidden (-1e9 / -inf) to enforce anatomical directionality.
        """
        nodes = [canonical_au_code(a) or a for a in active_aus]
        n_total = len(nodes) + 1  # last index = target_emotion
        w0 = np.zeros((n_total, n_total), dtype=np.float32)
        emo_idx = n_total - 1

        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes):
                if i == j:
                    w0[i, j] = 0.0
                else:
                    # Enforce forward topological bias from upper/anchor to lower/contextual AUs
                    base_w = self.au_edge_prior.get((u, v), -0.15)
                    if int(u[2:]) > int(v[2:]) and base_w > 0:
                        base_w *= 0.35
                    w0[i, j] = float(base_w)
            # AU -> emotion prior strength
            p_ue = self.prob(u, target_emotion)
            w0[i, emo_idx] = float(2.0 * p_ue - 0.20)
            # Emotion -> AU strictly blocked (W^{(0)}_{e_route, u} = -inf)
            w0[emo_idx, i] = -1e4
        w0[emo_idx, emo_idx] = 0.0
        return w0

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fold_name": self.fold_name,
            "n_train_samples": self.n_train_samples,
            "p_au_given_emo": self.p_au_given_emo,
            "tau_mag": self.tau_mag,
            "tau_sat": self.tau_sat,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str, config: Optional[MAUMGConfig] = None) -> "MAUMGGuide":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            config=config or MAUMGConfig(),
            p_au_given_emo=payload.get("p_au_given_emo", {}),
            tau_mag=payload.get("tau_mag", dict(DEFAULT_TAU_MAG)),
            tau_sat=payload.get("tau_sat", dict(DEFAULT_TAU_SAT)),
            fold_name=payload.get("fold_name", "loaded"),
            n_train_samples=int(payload.get("n_train_samples", 0)),
        )


__all__ = [
    "EMOTION_COARSE_MAP",
    "COARSE_CANDIDATES",
    "EMOTION_PROTOTYPES",
    "DEFAULT_DIAGNOSTIC_PROB",
    "DEFAULT_TAU_MAG",
    "DEFAULT_TAU_SAT",
    "noise_suppression_ratio",
    "MAUMGGuide",
]
