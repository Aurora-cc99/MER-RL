"""Model registry for MER-RL: open-weight MLLM backbones and API-hosted models.

Includes the default MER-RL backbone (`Qwen3-VL-8B`) and all open-weight backbones
evaluated in Tables I, IV, and V (`Gemma-4-31B`, `Qwen2.5-VL-32B`, `InternVL3.5-14B`,
`Qwen2.5-VL-7B`, `Gemma-7B`, `LLaVA-1.5-7B`), plus hosted API options.

All `local_weights` fields default to empty strings ("") so no local paths are hardcoded;
users configure `paths.weights_root` in configs/mer_rl.yaml or `MERRL_LOCAL_WEIGHTS_<KEY>`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

TRANSPORT_LOCAL = "local"
TRANSPORT_OPENAI = "openai"
TRANSPORT_ANTHROPIC = "anthropic"
TRANSPORT_GEMINI = "gemini"


class UnknownModelError(KeyError):
    """Raised when an unregistered model key is requested."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    transport: str
    base_env: Tuple[str, ...] = ()
    key_env: Tuple[str, ...] = ()
    default_base: str = ""

    def base_url(self) -> str:
        for var in self.base_env:
            val = os.environ.get(var, "").strip()
            if val:
                return val.rstrip("/")
        return self.default_base.rstrip("/")

    def api_key(self) -> str:
        for var in self.key_env:
            val = os.environ.get(var, "").strip()
            if val:
                return val
        return ""

    def configured(self) -> bool:
        if self.transport == TRANSPORT_LOCAL:
            return True
        return bool(self.api_key())


PROVIDERS: Dict[str, ProviderSpec] = {
    "local": ProviderSpec("local", TRANSPORT_LOCAL),
    "openai": ProviderSpec(
        "openai",
        TRANSPORT_OPENAI,
        base_env=("OPENAI_BASE_URL", "OPENAI_API_URL"),
        key_env=("OPENAI_API_KEY",),
        default_base="https://api.openai.com/v1",
    ),
    "gemini": ProviderSpec(
        "gemini",
        TRANSPORT_GEMINI,
        base_env=("GEMINI_BASE_URL",),
        key_env=("GEMINI_API_KEY",),
        default_base="https://generativelanguage.googleapis.com/v1beta",
    ),
    "anthropic": ProviderSpec(
        "anthropic",
        TRANSPORT_ANTHROPIC,
        base_env=("ANTHROPIC_BASE_URL",),
        key_env=("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
        default_base="https://api.anthropic.com",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str
    display_name: str
    open_weights: bool = False
    vision: bool = True
    hf_repo: str = ""
    local_weights: str = ""  # intentionally "" for public GitHub distribution
    default_subdir: str = ""
    approx_vram_gb: float = 0.0
    aliases: Tuple[str, ...] = ()
    notes: str = ""

    @property
    def is_local(self) -> bool:
        return self.provider == "local"

    @property
    def transport(self) -> str:
        return PROVIDERS[self.provider].transport

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "display_name": self.display_name,
            "open_weights": self.open_weights,
            "vision": self.vision,
            "hf_repo": self.hf_repo,
            "approx_vram_gb": self.approx_vram_gb,
            "notes": self.notes,
        }


_MODEL_SPECS: Tuple[ModelSpec, ...] = (
    # Default MER-RL Backbone
    ModelSpec(
        model_id="Qwen3-VL-8B",
        provider="local",
        display_name="Qwen3-VL 8B Instruct",
        open_weights=True,
        vision=True,
        hf_repo="Qwen/Qwen3-VL-8B-Instruct",
        local_weights="",
        default_subdir="Qwen3-VL-8B-Instruct",
        approx_vram_gb=18.0,
        aliases=("qwen3-vl-8b", "qwen3-vl-8b-instruct", "qwen3-8b"),
        notes="Default MER-RL backbone (SFT LoRA r=64, RPGPO LoRA r=16).",
    ),
    # Open-weight MLLMs evaluated in Tables I, IV, and V (+HIP transfer tuning)
    ModelSpec(
        model_id="Gemma-4-31B",
        provider="local",
        display_name="Gemma 4 31B",
        open_weights=True,
        vision=True,
        hf_repo="google/gemma-4-31b-it",
        local_weights="",
        default_subdir="Gemma-4-31B",
        approx_vram_gb=64.0,
        aliases=("gemma-4-31b", "gemma4-31b"),
        notes="Large open-weight MLLM baseline & +HIP fine-tuned model (Tables IV-V).",
    ),
    ModelSpec(
        model_id="Qwen2.5-VL-32B",
        provider="local",
        display_name="Qwen2.5-VL 32B Instruct",
        open_weights=True,
        vision=True,
        hf_repo="Qwen/Qwen2.5-VL-32B-Instruct",
        local_weights="",
        default_subdir="Qwen2.5-VL-32B-Instruct",
        approx_vram_gb=66.0,
        aliases=("qwen2.5-vl-32b", "qwen2.5-vl-32b-instruct"),
        notes="32B zero-shot MLLM baseline (Table I).",
    ),
    ModelSpec(
        model_id="InternVL3.5-14B",
        provider="local",
        display_name="InternVL3.5 14B",
        open_weights=True,
        vision=True,
        hf_repo="OpenGVLab/InternVL3_5-14B",
        local_weights="",
        default_subdir="InternVL3.5-14B",
        approx_vram_gb=32.0,
        aliases=("internvl3.5-14b", "internvl3_5-14b"),
        notes="14B zero-shot MLLM baseline (Table I).",
    ),
    ModelSpec(
        model_id="Qwen2.5-VL-7B",
        provider="local",
        display_name="Qwen2.5-VL 7B Instruct",
        open_weights=True,
        vision=True,
        hf_repo="Qwen/Qwen2.5-VL-7B-Instruct",
        local_weights="",
        default_subdir="Qwen2.5-VL-7B-Instruct",
        approx_vram_gb=18.0,
        aliases=("qwen2.5-vl-7b", "qwen2.5-vl-7b-instruct"),
        notes="7B open-weight MLLM & +HIP transfer backbone (Tables IV-V).",
    ),
    ModelSpec(
        model_id="Gemma-7B",
        provider="local",
        display_name="Gemma 7B Instruct",
        open_weights=True,
        vision=False,
        hf_repo="google/gemma-7b-it",
        local_weights="",
        default_subdir="Gemma-7B",
        approx_vram_gb=16.0,
        aliases=("gemma-7b", "gemma-7b-it"),
        notes="7B baseline & +HIP transfer backbone (Tables IV-V).",
    ),
    ModelSpec(
        model_id="LLaVA-1.5-7B",
        provider="local",
        display_name="LLaVA-1.5 7B",
        open_weights=True,
        vision=True,
        hf_repo="llava-hf/llava-1.5-7b-hf",
        local_weights="",
        default_subdir="LLaVA-1.5-7B",
        approx_vram_gb=16.0,
        aliases=("llava-1.5-7b", "llava1.5-7b"),
        notes="7B VLM baseline & +HIP transfer backbone (Tables IV-V).",
    ),
    # Hosted API models
    ModelSpec("gpt-4o", "openai", "GPT-4o", aliases=("gpt4o",)),
    ModelSpec("gpt-4o-mini", "openai", "GPT-4o mini", aliases=("gpt4o-mini",)),
    ModelSpec("gemini-2.5-pro", "gemini", "Gemini 2.5 Pro"),
    ModelSpec("gemini-2.5-flash", "gemini", "Gemini 2.5 Flash"),
    ModelSpec("gemini-3-pro", "gemini", "Gemini 3 Pro"),
    ModelSpec("gemini-3-flash", "gemini", "Gemini 3 Flash"),
    ModelSpec(
        "claude-sonnet-4-5",
        "anthropic",
        "Claude Sonnet 4.5",
        aliases=("claude-sonnet-4.5",),
    ),
)

MODELS: Dict[str, ModelSpec] = {spec.model_id: spec for spec in _MODEL_SPECS}
_ALIAS_LOOKUP: Dict[str, str] = {}
for _spec in _MODEL_SPECS:
    _ALIAS_LOOKUP[_spec.model_id.lower()] = _spec.model_id
    for _alias in _spec.aliases:
        _ALIAS_LOOKUP[_alias.lower()] = _spec.model_id


def resolve_model_spec(model_key: str) -> ModelSpec:
    cleaned = (model_key or "").strip().lower()
    canonical = _ALIAS_LOOKUP.get(cleaned)
    if canonical is None:
        raise UnknownModelError(
            f"Unknown model {model_key!r}. Registered models: {', '.join(MODELS)}"
        )
    return MODELS[canonical]


def list_models(open_weights_only: bool = False) -> List[ModelSpec]:
    return [
        spec
        for spec in _MODEL_SPECS
        if (not open_weights_only or spec.open_weights)
    ]


__all__ = [
    "TRANSPORT_LOCAL",
    "TRANSPORT_OPENAI",
    "TRANSPORT_ANTHROPIC",
    "TRANSPORT_GEMINI",
    "UnknownModelError",
    "ProviderSpec",
    "PROVIDERS",
    "ModelSpec",
    "MODELS",
    "resolve_model_spec",
    "list_models",
]
