"""LLM Registry, Local HuggingFace/PEFT LoRA Loader, and Unified Inference Client."""

from __future__ import annotations

from .client import LLMClient, LLMGenerationResult
from .local_models import (
    LoadedBackbone,
    WeightsUnavailableError,
    apply_merrl_lora,
    bnb_4bit_config,
    load_local_backbone,
    resolve_local_weights_dir,
)
from .registry import (
    MODELS,
    PROVIDERS,
    ModelSpec,
    ProviderSpec,
    UnknownModelError,
    list_models,
    resolve_model_spec,
)

__all__ = [
    "ProviderSpec",
    "ModelSpec",
    "UnknownModelError",
    "PROVIDERS",
    "MODELS",
    "resolve_model_spec",
    "list_models",
    "WeightsUnavailableError",
    "LoadedBackbone",
    "bnb_4bit_config",
    "resolve_local_weights_dir",
    "load_local_backbone",
    "apply_merrl_lora",
    "LLMGenerationResult",
    "LLMClient",
]
