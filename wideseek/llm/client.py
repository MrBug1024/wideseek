"""Remote AI client via OpenAI-compatible endpoints with dynamic model catalog discovery."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import get_settings

log = logging.getLogger("wideseek.llm")

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_NON_CHAT_RE = re.compile(r"(embed|rerank|bge-reranker|whisper|tts|moderation)", re.IGNORECASE)
_FLASH_MODEL_RE = re.compile(r"(flash|highspeed|turbo|mini|lite|haiku)", re.IGNORECASE)


def strip_thinking(txt: str) -> str:
    if not txt:
        return ""
    return _THINK_RE.sub("", txt).strip()


class LLMClient:
    _inst: LLMClient | None = None

    def __init__(self) -> None:
        from openai import AsyncOpenAI

        s = get_settings()
        self.base_url = s.llm_base_url
        self.api_key = s.llm_api_key or "none"
        self.catalog_url = s.model_catalog_url or (f"{self.base_url.rstrip('/')}/models" if self.base_url else None)
        self.configured_model = None if (not s.llm_model or s.llm_model.lower() == "auto") else s.llm_model
        self.configured_fast_model = (
            None if (not s.fast_llm_model or s.fast_llm_model.lower() == "auto") else s.fast_llm_model
        )
        self._resolved_model: str | None = self.configured_model
        self._resolved_fast_model: str | None = self.configured_fast_model
        self.temperature = s.llm_temperature
        self.enable_thinking = s.llm_enable_thinking
        self._supports_thinking_kwarg: bool = True
        self._supports_reasoning_effort: bool = True
        self._supports_json_mode: bool = True
        self._catalog_cache: list[dict[str, Any]] = []
        self._catalog_ts: float = 0.0
        self._catalog_lock = asyncio.Lock()
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=s.llm_timeout,
            max_retries=1,
        )

    @property
    def model(self) -> str | None:
        return self._resolved_model or self.configured_model

    @property
    def fast_model(self) -> str | None:
        """Fast flash-tier model for low-latency JSON micro-tasks (QU, listwise rerank, hop-2 planner)."""
        if self._resolved_fast_model:
            return self._resolved_fast_model
        cur = self.model
        if cur and _FLASH_MODEL_RE.search(cur):
            return cur
        return cur

    @classmethod
    def get(cls) -> LLMClient:
        if cls._inst is None:
            cls._inst = LLMClient()
        return cls._inst

    @classmethod
    def available(cls) -> bool:
        return get_settings().llm_configured

    # ------------------------------------------------------------------ model catalog discovery
    async def discover_models(self, *, force: bool = False, ttl: float = 300.0) -> list[dict[str, Any]]:
        """Fetch available models from ``model_catalog_url`` (cached in memory for ``ttl`` seconds)."""
        if not self.catalog_url:
            return []
        now = time.monotonic()
        if not force and self._catalog_cache and (now - self._catalog_ts) < ttl:
            return self._catalog_cache
        async with self._catalog_lock:
            now = time.monotonic()
            if not force and self._catalog_cache and (now - self._catalog_ts) < ttl:
                return self._catalog_cache
            headers = {"Accept": "application/json"}
            if self.api_key and self.api_key != "none":
                headers["Authorization"] = f"Bearer {self.api_key}"
            try:
                async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as hc:
                    r = await hc.get(self.catalog_url, headers=headers)
                    r.raise_for_status()
                    payload = r.json()
                raw_list = payload.get("data", payload) if isinstance(payload, dict) else payload
                models: list[dict[str, Any]] = []
                if isinstance(raw_list, list):
                    for item in raw_list:
                        if isinstance(item, dict) and item.get("id"):
                            mid = str(item["id"])
                            models.append(
                                {
                                    "id": mid,
                                    "display_name": item.get("display_name") or mid,
                                    "owned_by": item.get("owned_by"),
                                    "type": item.get("type") or ("non_chat" if _NON_CHAT_RE.search(mid) else "chat"),
                                }
                            )
                        elif isinstance(item, str):
                            models.append({"id": item, "display_name": item, "type": "chat"})
                self._catalog_cache = models
                self._catalog_ts = time.monotonic()
                chat_models = [m["id"] for m in models if not _NON_CHAT_RE.search(m["id"])]
                if not self._resolved_model and models:
                    self._resolved_model = chat_models[0] if chat_models else models[0]["id"]
                    log.info("auto-selected remote LLM model from catalog: %s", self._resolved_model)
                if not self._resolved_fast_model and chat_models:
                    flash_cands = [mid for mid in chat_models if _FLASH_MODEL_RE.search(mid)]
                    if flash_cands:
                        self._resolved_fast_model = flash_cands[0]
            except Exception as e:  # noqa: BLE001
                log.warning("model catalog discovery failed (%s): %s", self.catalog_url, e)
            return self._catalog_cache

    async def ensure_model(self, override: str | None = None) -> str:
        if override and override.lower() != "auto":
            return override
        if self._resolved_model:
            return self._resolved_model
        await self.discover_models()
        if self._resolved_model:
            return self._resolved_model
        raise RuntimeError(
            "No LLM model resolved: set WIDESEEK_LLM_MODEL or check WIDESEEK_MODEL_CATALOG_URL connectivity"
        )

    def _build_extra_body(self, enable_thinking: bool | None) -> dict[str, Any] | None:
        think = self.enable_thinking if enable_thinking is None else enable_thinking
        eb: dict[str, Any] = {}
        if not think and self._supports_reasoning_effort:
            # OpenAI / DeepSeek / Volcengine standard: disables hidden reasoning_content tokens (2-3x faster)
            eb["reasoning_effort"] = "none"
        if self._supports_thinking_kwarg:
            eb["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        return eb or None

    def _strip_rejected_param(self, msg: str, kwargs: dict[str, Any]) -> bool:
        """Mutate ``kwargs`` and compatibility flags to recover from strict OpenAI-compatible 400 errors."""
        if "reasoning_effort" in msg and isinstance(kwargs.get("extra_body"), dict) and "reasoning_effort" in kwargs["extra_body"]:
            self._supports_reasoning_effort = False
            kwargs["extra_body"].pop("reasoning_effort", None)
            if not kwargs["extra_body"]:
                kwargs.pop("extra_body", None)
            return True
        if "chat_template_kwargs" in msg and isinstance(kwargs.get("extra_body"), dict) and "chat_template_kwargs" in kwargs["extra_body"]:
            self._supports_thinking_kwarg = False
            kwargs["extra_body"].pop("chat_template_kwargs", None)
            if not kwargs["extra_body"]:
                kwargs.pop("extra_body", None)
            return True
        if any(k in msg for k in ("response_format", "json_object", "text.format")) and "response_format" in kwargs:
            self._supports_json_mode = False
            kwargs.pop("response_format", None)
            return True
        if "temperature" in msg and ("only 1" in msg or "must be 1" in msg) and kwargs.get("temperature") != 1.0:
            kwargs["temperature"] = 1.0
            return True
        return False

    # ------------------------------------------------------------------ completions
    async def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        resolved = await self.ensure_model(model)
        kwargs: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if json_mode and self._supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        extra_body = self._build_extra_body(enable_thinking)
        if extra_body:
            kwargs["extra_body"] = extra_body
        eff_timeout = timeout or get_settings().llm_timeout
        for _attempt in range(3):
            try:
                r = await asyncio.wait_for(self.client.chat.completions.create(**kwargs), timeout=eff_timeout)
                return strip_thinking(r.choices[0].message.content or "")
            except Exception as e:
                if _attempt < 2 and self._strip_rejected_param(str(e).lower(), kwargs):
                    continue
                log.warning("llm call failed: %s", e)
                raise
        raise RuntimeError("llm call failed after retries")

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str | None = None,
        tool_choice: str = "auto",
        temperature: float = 0.1,
        timeout: float | None = None,
        max_tokens: int | None = 1200,
        enable_thinking: bool | None = False,
    ) -> dict[str, Any]:
        """Standard OpenAI-compatible function-calling completion step."""
        resolved = await self.ensure_model(model)
        kwargs: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        extra_body = self._build_extra_body(enable_thinking)
        if extra_body:
            kwargs["extra_body"] = extra_body
        eff_timeout = timeout or get_settings().llm_timeout
        r = None
        for _attempt in range(3):
            try:
                r = await asyncio.wait_for(self.client.chat.completions.create(**kwargs), timeout=eff_timeout)
                break
            except Exception as e:
                if _attempt < 2 and self._strip_rejected_param(str(e).lower(), kwargs):
                    continue
                log.warning("llm tool call failed: %s", e)
                raise
        assert r is not None
        choice = r.choices[0]
        m = choice.message
        parsed_calls: list[dict[str, Any]] = []
        for tc in m.tool_calls or []:
            parsed_calls.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                }
            )
        return {
            "content": strip_thinking(m.content or ""),
            "tool_calls": parsed_calls,
            "finish_reason": choice.finish_reason,
        }

    async def chat_json(
        self,
        messages: list[dict],
        *,
        cache_key: str | None = None,
        cache_ttl: int = 86400,
        **kw: Any,
    ) -> dict | None:
        if cache_key:
            from ..cache import cache_get

            cached = cache_get(cache_key)
            if isinstance(cached, dict):
                return cached
        try:
            txt = await self.chat(messages, json_mode=True, **kw)
        except Exception:
            return None
        parsed = parse_json(txt)
        if parsed and cache_key:
            from ..cache import cache_set

            cache_set(cache_key, parsed, cache_ttl)
        return parsed

    async def stream(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> AsyncIterator[str]:
        resolved = await self.ensure_model(model)
        kwargs: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        extra_body = self._build_extra_body(enable_thinking)
        if extra_body:
            kwargs["extra_body"] = extra_body
        stream = None
        for _attempt in range(3):
            try:
                stream = await self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                if _attempt < 2 and self._strip_rejected_param(str(e).lower(), kwargs):
                    continue
                raise
        assert stream is not None
        in_think = False
        async for chunk in stream:
            choices = chunk.choices
            if not (choices and choices[0].delta and choices[0].delta.content):
                continue
            tok = choices[0].delta.content
            if "<think>" in tok:
                in_think = True
                tok = tok.split("<think>", 1)[0]
            if in_think:
                if "</think>" in tok:
                    in_think = False
                    tok = tok.split("</think>", 1)[1].lstrip()
                else:
                    continue
            if tok:
                yield tok

    async def ping(self, *, model: str | None = None) -> dict[str, Any]:
        """Verify catalog + completion connectivity and return latency diagnostics."""
        t0 = time.monotonic()
        models = await self.discover_models(force=True)
        catalog_ms = int((time.monotonic() - t0) * 1000)
        resolved = await self.ensure_model(model)
        t1 = time.monotonic()
        reply = await self.chat(
            [{"role": "user", "content": "Reply with OK only."}],
            model=resolved,
            temperature=0.0,
            max_tokens=16,
            timeout=15.0,
            enable_thinking=False,
        )
        chat_ms = int((time.monotonic() - t1) * 1000)
        return {
            "ok": True,
            "base_url": self.base_url,
            "catalog_url": self.catalog_url,
            "active_model": resolved,
            "catalog_models": [m["id"] for m in models],
            "catalog_ms": catalog_ms,
            "chat_ms": chat_ms,
            "reply": reply[:80],
        }


def parse_json(txt: str) -> dict | None:
    txt = strip_thinking(txt)
    m = re.search(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL)
    if m:
        txt = m.group(1).strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None
