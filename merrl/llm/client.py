"""Unified hosted API & local open-weight LLM client for MER-RL."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..config import MERRLConfig
from .local_models import LoadedBackbone, load_local_backbone
from .registry import (
     PROVIDERS,
    TRANSPORT_ANTHROPIC,
    TRANSPORT_GEMINI,
    TRANSPORT_LOCAL,
    TRANSPORT_OPENAI,
    ModelSpec,
    resolve_model_spec,
)


@dataclass
class LLMGenerationResult:
    text: str
    model_id: str
    backend: str
    latency_s: float


class LLMClient:
    """Dispatches HIP Q-T-A generation requests to local HF/LoRA models or hosted APIs."""

    def __init__(self, config: MERRLConfig, loaded_backbone: Optional[LoadedBackbone] = None) -> None:
        self.config = config
        self._loaded: Optional[LoadedBackbone] = loaded_backbone

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model_key: Optional[str] = None,
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> LLMGenerationResult:
        spec = resolve_model_spec(model_key or self.config.llm.backbone)
        temp = float(
            self.config.llm.temperature_infer if temperature is None else temperature
        )
        max_toks = int(max_new_tokens or self.config.llm.max_new_tokens)

        started = time.time()
        if spec.transport == TRANSPORT_LOCAL:
            text = self._generate_local(spec, system_prompt, user_prompt, temp, max_toks)
            return LLMGenerationResult(
                text=text,
                model_id=spec.model_id,
                backend="local",
                latency_s=round(time.time() - started, 3),
            )

        text = self._generate_hosted(spec, system_prompt, user_prompt, temp, max_toks)
        return LLMGenerationResult(
            text=text,
            model_id=spec.model_id,
            backend="hosted",
            latency_s=round(time.time() - started, 3),
        )

    def _generate_local(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        import torch

        if self._loaded is None or self._loaded.spec.model_id != spec.model_id:
            self._loaded = load_local_backbone(
                spec,
                paths_cfg=self.config.paths,
                dtype=self.config.llm.dtype,
                quantization=self.config.llm.quantization,
                device_map=self.config.llm.device_map,
            )
        tok = self._loaded.tokenizer
        proc = self._loaded.processor
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered: Optional[str] = None
        for tmpl_owner in (tok, proc):
            if hasattr(tmpl_owner, "apply_chat_template") and getattr(
                tmpl_owner, "chat_template", None
            ):
                try:
                    rendered = tmpl_owner.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    break
                except Exception:
                    vlm_messages = [
                        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
                    ]
                    try:
                        rendered = tmpl_owner.apply_chat_template(
                            vlm_messages, tokenize=False, add_generation_prompt=True
                        )
                        break
                    except Exception:
                        continue
        if not rendered:
            rendered = f"{system_prompt}\n\n{user_prompt}\n"

        enc = tok(rendered, return_tensors="pt")
        input_ids = enc["input_ids"].to(self._loaded.device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(self._loaded.device)

        do_sample = temperature > 1e-4
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
        if attn_mask is not None:
            gen_kwargs["attention_mask"] = attn_mask

        with torch.no_grad():
            out_ids = self._loaded.model.generate(**gen_kwargs)
        completion_ids = out_ids[0, input_ids.shape[1] :]
        return tok.decode(completion_ids, skip_special_tokens=True)

    def _generate_hosted(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        provider = PROVIDERS[spec.provider]
        api_key = provider.api_key()
        if not api_key:
            raise RuntimeError(
                f"API key not set for provider {provider.name!r}. "
                f"Export one of: {', '.join(provider.key_env)}"
            )
        base = provider.base_url()

        if spec.transport == TRANSPORT_OPENAI:
            url = f"{base}/chat/completions"
            payload = {
                "model": spec.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_new_tokens,
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            data = self._http_json(url, payload, headers)
            return str(data["choices"][0]["message"]["content"])

        if spec.transport == TRANSPORT_ANTHROPIC:
            url = f"{base}/v1/messages"
            payload = {
                "model": spec.model_id,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "temperature": temperature,
                "max_tokens": max_new_tokens,
            }
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            data = self._http_json(url, payload, headers)
            blocks = data.get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        if spec.transport == TRANSPORT_GEMINI:
            url = f"{base}/models/{spec.model_id}:generateContent?key={api_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_new_tokens,
                },
            }
            headers = {"Content-Type": "application/json"}
            data = self._http_json(url, payload, headers)
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)

        raise RuntimeError(f"Unsupported transport: {spec.transport}")

    def _http_json(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.config.llm.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


__all__ = ["LLMGenerationResult", "LLMClient"]
