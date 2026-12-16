"""Local open-weight MLLM & PEFT LoRA loader for MER-RL (no hardcoded local paths)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import PathsConfig
from .registry import ModelSpec, resolve_model_spec

LOGGER = logging.getLogger(__name__)


class WeightsUnavailableError(RuntimeError):
    """Raised when local weights are neither configured nor available in cache."""


def _env_key_for_model(spec: ModelSpec) -> str:
    suffix = spec.model_id.upper().replace("-", "_").replace(".", "_")
    return f"MERRL_LOCAL_WEIGHTS_{suffix}"


def resolve_local_weights_dir(
    spec: ModelSpec,
    paths_cfg: Optional[PathsConfig] = None,
    explicit_path: str = "",
) -> Optional[Path]:
    """Resolve local checkpoint path from explicit override, env var, or paths.weights_root."""
    if explicit_path and explicit_path.strip():
        return Path(explicit_path.strip())

    env_val = os.environ.get(_env_key_for_model(spec), "").strip()
    if env_val:
        return Path(env_val)

    if paths_cfg is not None and (paths_cfg.weights_root or "").strip():
        root = Path(paths_cfg.weights_root.strip())
        subdir = spec.default_subdir or spec.model_id
        return root / subdir

    if (spec.local_weights or "").strip():
        return Path(spec.local_weights.strip())

    return None


def bnb_4bit_config() -> Any:
    """Create NF4 double-quantized 4-bit BitsAndBytesConfig for low-VRAM runs."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


@dataclass
class LoadedBackbone:
    spec: ModelSpec
    model: Any
    processor: Any
    device: str
    source: str

    @property
    def tokenizer(self) -> Any:
        tok = getattr(self.processor, "tokenizer", self.processor)
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            try:
                tok.pad_token = tok.eos_token
            except Exception:
                pass
        return tok


def load_local_backbone(
    model_key: str | ModelSpec,
    paths_cfg: Optional[PathsConfig] = None,
    explicit_weights_path: str = "",
    dtype: str = "bfloat16",
    quantization: str = "none",
    device_map: str | Dict[str, Any] = "auto",
    allow_hf_hub_download: bool = False,
) -> LoadedBackbone:
    """Load an open-weight MLLM backbone from a configured local directory."""
    import torch
    import transformers

    spec = model_key if isinstance(model_key, ModelSpec) else resolve_model_spec(model_key)
    if not spec.open_weights:
        raise ValueError(f"{spec.model_id} is a hosted API model, not an open-weight model.")

    local_dir = resolve_local_weights_dir(spec, paths_cfg, explicit_weights_path)
    if local_dir is not None and (local_dir / "config.json").is_file():
        source = str(local_dir)
    elif allow_hf_hub_download and spec.hf_repo:
        source = spec.hf_repo
    else:
        env_var = _env_key_for_model(spec)
        raise WeightsUnavailableError(
            f"Local weights for {spec.model_id} are not configured (all default paths are empty). "
            f"Set `paths.weights_root` in configs/mer_rl.yaml or export {env_var}=<local_dir>."
        )

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype, torch.bfloat16)

    quant_kwargs: Dict[str, Any] = {}
    if quantization == "4bit":
        quant_kwargs["quantization_config"] = bnb_4bit_config()

    try:
        processor = transformers.AutoProcessor.from_pretrained(source, trust_remote_code=True)
    except Exception:
        processor = transformers.AutoTokenizer.from_pretrained(source, trust_remote_code=True)

    candidate_loaders: List[Any] = []
    try:
        cfg_obj = transformers.AutoConfig.from_pretrained(source, trust_remote_code=True)
        for arch_name in getattr(cfg_obj, "architectures", None) or ():
            arch_cls = getattr(transformers, str(arch_name), None)
            if arch_cls is not None and arch_cls not in candidate_loaders:
                candidate_loaders.append(arch_cls)
    except Exception:
        pass

    auto_names = (
        ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM", "AutoModel")
        if spec.vision
        else ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel")
    )
    for cls_name in auto_names:
        auto_cls = getattr(transformers, cls_name, None)
        if auto_cls is not None and auto_cls not in candidate_loaders:
            candidate_loaders.append(auto_cls)

    # Use SDPA attention implementation so arbitrary 4D additive float masks (M_causal & M_cfi)
    # are supported natively across Qwen3-VL, Qwen2.5-VL, Gemma, LLaVA, and InternVL backbones.
    model = None
    last_err: Optional[Exception] = None
    for loader_cls in candidate_loaders:
        try:
            model = loader_cls.from_pretrained(
                source,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=True,
                attn_implementation="sdpa",
                **quant_kwargs,
            )
            break
        except (TypeError, ValueError) as exc:
            last_err = exc
            try:
                model = loader_cls.from_pretrained(
                    source,
                    torch_dtype=torch_dtype,
                    device_map=device_map,
                    trust_remote_code=True,
                    **quant_kwargs,
                )
                break
            except (TypeError, ValueError) as exc2:
                last_err = exc2
                continue
    if model is None:
        raise RuntimeError(f"Failed to load {spec.model_id} from {source}: {last_err}") from last_err
    model.eval()
    try:
        dev = str(next(model.parameters()).device)
    except StopIteration:
        dev = "cuda" if torch.cuda.is_available() else "cpu"

    return LoadedBackbone(
        spec=spec,
        model=model,
        processor=processor,
        device=dev,
        source=source,
    )


def apply_merrl_lora(
    model: Any,
    r: int = 64,
    alpha: int = 128,
    dropout: float = 0.05,
    target_modules: Optional[Sequence[str]] = None,
    gradient_checkpointing: bool = True,
) -> Any:
    """Attach LoRA adapters to attention q/k/v/o and FFN gate/up/down projections (Table B.3)."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model)

    import inspect

    modules: Any = list(
        target_modules
        or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    extra_lora_kwargs: Dict[str, Any] = {}
    if "exclude_modules" in inspect.signature(LoraConfig.__init__).parameters:
        extra_lora_kwargs["exclude_modules"] = r".*(visual|vision_tower|vision_model).*"
    lora_cfg = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=modules,
        **extra_lora_kwargs,
    )
    peft_model = get_peft_model(model, lora_cfg)
    if gradient_checkpointing and hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable()
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "config"):
        peft_model.config.use_cache = False

    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    LOGGER.info(
        "Applied MER-RL LoRA (r=%d, alpha=%d): %d / %d trainable params (%.3f%%)",
        r,
        alpha,
        trainable,
        total,
        100.0 * trainable / max(1, total),
    )
    return peft_model


__all__ = [
    "WeightsUnavailableError",
    "LoadedBackbone",
    "bnb_4bit_config",
    "resolve_local_weights_dir",
    "load_local_backbone",
    "apply_merrl_lora",
]
