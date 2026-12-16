"""Typed dataclass configurations and load_config() entry point for MER-RL.

All local filesystem paths (datasets, optical flow, checkpoints, model weights,
and binary assets) default to empty strings ("") for public GitHub distribution
and can be populated in configs/mer_rl.yaml, a local .env file, or via
MERRL_<SECTION>__<FIELD> environment variables.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PACKAGE_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "mer_rl.yaml"
THIRD_PARTY_MELLM_DIR = PACKAGE_ROOT / "third_party" / "MELLM-main" / "MELLM_pipeline"


def _find_env_file() -> Optional[Path]:
    override = os.environ.get("MERRL_ENV_FILE", "").strip()
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None
    local = PACKAGE_ROOT / ".env"
    if local.is_file():
        return local
    return None


def _load_dotenv() -> Optional[Path]:
    path = _find_env_file()
    if path is None:
        return None
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
    return path


LOADED_ENV_FILE: Optional[Path] = _load_dotenv()


def _empty_dataset_map() -> Dict[str, str]:
    return {
        "casme2": "",
        "samm": "",
        "casme3": "",
        "dfme_train": "",
        "dfme_test_a": "",
        "dfme_test_b": "",
        "4dme": "",
    }


@dataclass
class PathsConfig:
    """All local paths default to empty strings for public release."""

    dataset_root: str = ""
    flow_root: str = ""
    face_crop_root: str = ""
    ecis_root: str = ""
    weights_root: str = ""
    runs_root: str = ""
    cache_root: str = ""
    dlib_predictor: str = ""
    meflownet_ckpt: str = ""
    depth_anything_ckpt: str = ""
    openface_weights_dir: str = ""
    dataset_frame_rel: Dict[str, str] = field(default_factory=_empty_dataset_map)
    dataset_label_rel: Dict[str, str] = field(default_factory=_empty_dataset_map)


@dataclass
class FlowLossWeightsConfig:
    omega_trend: float = 1.0
    omega_energy: float = 1.0
    omega_cons: float = 1.0
    lambda_trend_cls: float = 0.5
    lambda_theta_cos: float = 0.5
    temp_mag: float = 0.25


@dataclass
class EvidenceConfig:
    """Dual-Channel Evidence Engine settings (Section III-B & Appendix A.2)."""

    n_roi: int = 29
    n_au: int = 19
    n_core_au: int = 12
    n_keyframes: int = 8
    crop_size: int = 64
    feature_dim: int = 256
    dynamic_feature_dim: int = 128
    mha_heads: int = 4
    gcn_layers: int = 2
    temporal_kernel_s: int = 3
    gamma_fuse: float = 0.5
    tau_obs: float = 0.05
    mag_gate_px: float = 0.15
    mag_micro_px: float = 0.30
    mag_macro_px: float = 0.80
    coh_low: float = 0.35
    coh_high: float = 0.65
    dir_fit_deg: float = 35.0
    dir_partial_deg: float = 70.0
    flow_estimator: str = "meflownet"
    flow_loss_weights: FlowLossWeightsConfig = field(default_factory=FlowLossWeightsConfig)


@dataclass
class MAUMGConfig:
    """Multi-dimensional AU Motion Guide settings (Appendix A.1)."""

    tau_anc: float = 0.30
    tau_ctx: float = 0.10
    s_anchor: float = 3.0
    s_ctx: float = 1.0
    s_noise: float = 0.1
    tau_c_gate: float = 0.40
    symmetry_threshold: float = 0.65
    fold_isolated: bool = True


@dataclass
class HIPConfig:
    """Token-Masked Hierarchical Instruction Pool settings (Section III-C & Appendix A.3-A.4)."""

    dag_proj_dim: int = 128
    tau_h: float = 0.10
    tau_l: float = 0.05
    tau_w: float = 0.40
    tau_suf: float = 0.50
    tau_auth: float = 0.45
    tau_cfi: float = 0.05
    tau_p_to_m: float = 0.60
    authenticity_weights: Tuple[float, float, float, float] = (
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
        0.10,
    )
    credibility_weights: Tuple[float, float, float, float] = (0.40, 0.20, 0.30, 0.10)
    confidence_weights: Tuple[float, float, float, float] = (0.30, 0.30, 0.20, 0.20)
    cfi_intervention: str = "anchor_zeroing"
    enforce_token_causal_mask: bool = True


@dataclass
class SFTConfig:
    """Token-Masked Supervised Fine-Tuning settings (Section III-D & Table B.3)."""

    backbone: str = "Qwen3-VL-8B"
    lora_r: int = 64
    lora_r_low_mem: int = 32
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    per_device_batch_size: int = 4
    grad_accum_steps: int = 4
    effective_batch_size: int = 16
    bf16: bool = True
    gradient_checkpointing: bool = True
    max_seq_length: int = 2048
    epochs: int = 10
    grad_clip: float = 1.0
    lambda_struct: float = 0.5
    enable_lm_loss: bool = True
    enable_au_loss: bool = True
    enable_emo_loss: bool = True
    enable_flow_loss: bool = True
    enable_causal_loss: bool = True


@dataclass
class PhaseRewardWeights:
    alpha_au: float = 0.25
    alpha_acc: float = 0.20
    alpha_fmt: float = 0.05
    alpha_cau: float = 0.50

    def as_dict(self) -> Dict[str, float]:
        return {
            "alpha_au": float(self.alpha_au),
            "alpha_acc": float(self.alpha_acc),
            "alpha_fmt": float(self.alpha_fmt),
            "alpha_cau": float(self.alpha_cau),
        }


@dataclass
class RewardConfig:
    """Four-Dimensional Verifiable Reward & 3-Phase Schedule (Section IV-A & Appendix B.2)."""

    lambda_f: float = 0.70
    lambda_c: float = 0.30
    lambda_anc: float = 0.20
    lambda_rival: float = 0.15
    tau_p_to_m: float = 0.60
    tau_cfi: float = 0.05
    min_response_chars: int = 120
    max_response_chars: int = 8192
    total_steps: int = 600
    transition_1: Tuple[int, int] = (85, 115)
    transition_2: Tuple[int, int] = (305, 335)
    phase_1_weights: PhaseRewardWeights = field(
        default_factory=lambda: PhaseRewardWeights(0.05, 0.40, 0.45, 0.10)
    )
    phase_2_weights: PhaseRewardWeights = field(
        default_factory=lambda: PhaseRewardWeights(0.50, 0.20, 0.10, 0.20)
    )
    phase_3_weights: PhaseRewardWeights = field(
        default_factory=lambda: PhaseRewardWeights(0.25, 0.20, 0.05, 0.50)
    )
    enable_au_reward: bool = True
    enable_acc_reward: bool = True
    enable_fmt_reward: bool = True
    enable_causal_reward: bool = True


@dataclass
class RPGPOConfig:
    """Reward-Preference Group Policy Optimization settings (Section IV-B & Table B.3)."""

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    group_size: int = 4
    eps_clip: float = 0.20
    beta_kl: float = 0.01
    beta_pref: float = 0.10
    gamma_leak: float = 0.25
    learning_rate: float = 5e-6
    prompts_per_batch: int = 8
    total_steps: int = 600
    ppo_epochs: int = 2
    temperature: float = 0.70
    grad_clip: float = 1.0
    format_stabilization_steps: int = 100
    stage_wise_preference: bool = True


@dataclass
class CGPRConfig:
    """Cross-Group Preference Refinement settings (Section IV-C & Table B.3)."""

    enabled: bool = True
    learning_rate: float = 2e-6
    pairs_per_batch: int = 16
    beta_pref: float = 0.10
    gamma_m: float = 0.15
    total_steps: int = 400
    prioritize_shared_anchors: bool = True
    grad_clip: float = 1.0


@dataclass
class LLMConfig:
    """Backbone runtime configuration."""

    backbone: str = "Qwen3-VL-8B"
    backend: str = "local"
    dtype: str = "bfloat16"
    quantization: str = "none"
    device_map: str = "auto"
    max_new_tokens: int = 2048
    temperature_infer: float = 0.20
    temperature_train: float = 0.70
    timeout: int = 600
    retries: int = 3
    fallback_to_api: bool = False


@dataclass
class EvaluationConfig:
    """Evaluation protocol and metric configuration (Section V-B & Appendix B.5)."""

    protocol: str = "loso"
    core_12_aus: Tuple[str, ...] = (
        "AU1",
        "AU2",
        "AU4",
        "AU5",
        "AU6",
        "AU7",
        "AU9",
        "AU10",
        "AU12",
        "AU14",
        "AU15",
        "AU17",
    )
    bleu_max_n: int = 4
    rouge_l_beta: float = 1.0


@dataclass
class MERRLConfig:
    """Root configuration container for MER-RL."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    maumg: MAUMGConfig = field(default_factory=MAUMGConfig)
    hip: HIPConfig = field(default_factory=HIPConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    rpgpo: RPGPOConfig = field(default_factory=RPGPOConfig)
    cgpr: CGPRConfig = field(default_factory=CGPRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    seed: int = 20260824

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _coerce_value(current: Any, raw: Any) -> Any:
    if raw is None:
        return "" if isinstance(current, str) else current
    if isinstance(current, bool):
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        if isinstance(raw, (list, tuple)):
            elem_type = type(current[0]) if current else float
            return tuple(elem_type(x) for x in raw)
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        elem_type = type(current[0]) if current else str
        return tuple(elem_type(x) for x in parts)
    if isinstance(current, list):
        if isinstance(raw, (list, tuple)):
            return list(raw)
        return [p.strip() for p in str(raw).split(",") if p.strip()]
    if isinstance(current, dict):
        if isinstance(raw, dict):
            merged = dict(current)
            for k, v in raw.items():
                merged[str(k)] = "" if v is None else str(v)
            return merged
        return current
    return str(raw)


def _merge_dataclass(instance: Any, payload: Dict[str, Any]) -> None:
    if not isinstance(payload, dict) or not is_dataclass(instance):
        return
    valid_fields = {f.name: f for f in fields(instance)}
    for key, value in payload.items():
        if key not in valid_fields:
            continue
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, key, _coerce_value(current, value))


def _apply_env_overrides(cfg: MERRLConfig, prefix: str = "MERRL_") -> None:
    """Override config fields via MERRL_<SECTION>__<FIELD> environment variables."""
    section_map = {f.name.upper(): f.name for f in fields(cfg)}
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        rest = env_key[len(prefix) :]
        if "__" not in rest:
            field_name = section_map.get(rest.upper())
            if field_name:
                current = getattr(cfg, field_name)
                if not is_dataclass(current):
                    setattr(cfg, field_name, _coerce_value(current, env_val))
            continue
        parts = rest.split("__")
        sec_key = section_map.get(parts[0].upper())
        if not sec_key:
            continue
        section_obj = getattr(cfg, sec_key)
        if not is_dataclass(section_obj):
            continue
        sub_fields = {f.name.upper(): f.name for f in fields(section_obj)}
        sub_name = sub_fields.get(parts[1].upper())
        if not sub_name:
            continue
        target_val = getattr(section_obj, sub_name)
        if len(parts) == 3 and isinstance(target_val, dict):
            dict_key = parts[2].lower()
            target_val[dict_key] = env_val
        elif len(parts) == 3 and is_dataclass(target_val):
            leaf_fields = {f.name.upper(): f.name for f in fields(target_val)}
            leaf_name = leaf_fields.get(parts[2].upper())
            if leaf_name:
                setattr(
                    target_val,
                    leaf_name,
                    _coerce_value(getattr(target_val, leaf_name), env_val),
                )
        else:
            setattr(section_obj, sub_name, _coerce_value(target_val, env_val))


def load_config(config_path: Optional[Path | str] = None) -> MERRLConfig:
    """Load MERRLConfig from YAML file and apply MERRL_* environment overrides."""
    cfg = MERRLConfig()
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if target.is_file():
        import yaml

        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            _merge_dataclass(cfg, raw)
    _apply_env_overrides(cfg)
    return cfg


def resolve_optional_dir(raw_path: str) -> Optional[Path]:
    """Return Path if raw_path is non-empty, else None (never injects local paths)."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return None
    return Path(cleaned)


__all__ = [
    "PACKAGE_ROOT",
    "CONFIG_DIR",
    "DEFAULT_CONFIG_PATH",
    "THIRD_PARTY_MELLM_DIR",
    "LOADED_ENV_FILE",
    "PathsConfig",
    "FlowLossWeightsConfig",
    "EvidenceConfig",
    "MAUMGConfig",
    "HIPConfig",
    "SFTConfig",
    "PhaseRewardWeights",
    "RewardConfig",
    "RPGPOConfig",
    "CGPRConfig",
    "LLMConfig",
    "EvaluationConfig",
    "MERRLConfig",
    "load_config",
    "resolve_optional_dir",
]
