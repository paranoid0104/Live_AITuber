"""Provider LLM clients (OpenAI-compatible APIs, incl. a local LM Studio server, and Anthropic)."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import yaml
from anthropic import Anthropic
from openai import BadRequestError, OpenAI, UnprocessableEntityError

# Per-request defaults.
TEMPERATURE = 0.8
TOP_P = 0.9
MAX_TOKENS = 300
PRESENCE_PENALTY = 0.3
FREQUENCY_PENALTY = 0.3
REQUEST_TIMEOUT = 60.0
MAX_RETRIES = 1  # SDK-level retries; keeps one chat_json call from hanging for minutes


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    api_base: str | None
    key_env: str
    model: str
    supports_json_schema: bool
    supports_temperature: bool
    supports_penalties: bool
    max_tokens_param: str
    kind: Literal["openai", "anthropic"]
    max_tokens: int = MAX_TOKENS


@dataclass
class LLMResult:
    text: str
    parsed: dict | None
    model: str
    usage: dict


class LLMError(RuntimeError):
    """Provider call failed; the message names the provider and the cause."""


def _load_providers() -> dict[str, ProviderSpec]:
    raw = yaml.safe_load(Path(__file__).with_name("providers.yaml").read_text(encoding="utf-8"))
    out = {}
    for name, v in raw.items():
        # gpt-5 family on the official OpenAI API requires max_completion_tokens.
        param = "max_completion_tokens" if name == "openai" else "max_tokens"
        out[name] = ProviderSpec(name=name, max_tokens_param=param, **v)
    return out


PROVIDERS: dict[str, ProviderSpec] = _load_providers()


def parse_json_loose(text: str) -> dict | None:
    """Parse JSON from plain text, a ```json fence, or the first {...} span."""
    text = text.strip()
    candidates = [text]
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if m:
        candidates.append(m.group(1))
    first, last = text.find("{"), text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first:last + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass
    return None


def available_providers(env: Mapping[str, str]) -> list[str]:
    return [n for n, s in PROVIDERS.items() if env.get(s.key_env)]


def _usage(prompt: int, completion: int, cached: int = 0) -> dict:
    """prompt includes the cached tokens."""
    return {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion,
            "total_tokens": prompt + completion}


class LLMClient:
    def __init__(self, spec: ProviderSpec, api_key: str, model: str | None = None):
        self.spec = spec
        self.provider = spec.name
        self.model = model or spec.model
        if spec.kind == "anthropic":
            self._client = Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)
        else:
            self._client = OpenAI(base_url=spec.api_base, api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)

    def _error(self, what: str, e: Exception) -> LLMError:
        return LLMError(f"{self.provider} への{what}に失敗しました: {e}")

    def list_models(self) -> list[str]:
        """Chat models only: embedding models (LM Studio, OpenAI) can't answer a chat."""
        try:
            ids = [m.id for m in self._client.models.list().data]
        except Exception as e:
            raise self._error("モデル一覧の取得", e) from e
        return [i for i in ids if "embed" not in i.lower()]

    def _ensure_model(self) -> None:
        """An empty model (LM Studio) means the first chat model the server lists."""
        if self.model:
            return
        models = self.list_models()
        if not models:
            raise LLMError(f"{self.provider} にチャット用のモデルがありません")
        self.model = models[0]

    def chat_json(self, messages: list[dict], schema: dict) -> LLMResult:
        self._ensure_model()
        try:
            if self.spec.kind == "anthropic":
                result = self._chat_anthropic(messages)
            else:
                result = self._chat_openai(messages, schema)
        except Exception as e:
            raise self._error("リクエスト", e) from e
        u = result.usage
        print(f"[llm] {self.provider} {self.model} prompt={u['prompt_tokens']} cached={u['cached_tokens']} "
              f"completion={u['completion_tokens']}", flush=True)
        return result

    def _chat_openai(self, messages: list[dict], schema: dict) -> LLMResult:
        s = self.spec
        params = {"model": self.model, "messages": messages, s.max_tokens_param: s.max_tokens}
        if s.supports_temperature:
            params["temperature"] = TEMPERATURE
            params["top_p"] = TOP_P
        if s.supports_penalties:
            params["presence_penalty"] = PRESENCE_PENALTY
            params["frequency_penalty"] = FREQUENCY_PENALTY
        # json_schema -> json_object -> plain; the last mode's error propagates.
        modes = [
            {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": schema}},
            {"type": "json_object"},
        ] if s.supports_json_schema else []
        response = None
        for fmt in modes:
            try:
                response = self._client.chat.completions.create(**params, response_format=fmt)
                break
            except (BadRequestError, UnprocessableEntityError):
                continue  # mode rejected; any other error (auth, rate limit, network) aborts
        if response is None:
            response = self._client.chat.completions.create(**params)
        text = (response.choices[0].message.content or "").strip()
        u = response.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None) or 0
        usage = _usage(u.prompt_tokens, u.completion_tokens, cached) if u else _usage(0, 0)
        return LLMResult(text=text, parsed=parse_json_loose(text), model=self.model, usage=usage)

    def _chat_anthropic(self, messages: list[dict]) -> LLMResult:
        system = "\n\n".join(m.get("content") or "" for m in messages if m.get("role") == "system")
        messages = [m for m in messages if m.get("role") != "system"]
        # Claude caches only what is marked: the system prompt, and the history up to the last message
        # (which is new every time). Prompts below the model's minimum are sent as usual, at no extra cost.
        def marked(text: str) -> list[dict]:
            return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]

        if len(messages) > 1:
            messages[-2] = {**messages[-2], "content": marked(messages[-2]["content"])}
        params = {"model": self.model, "max_tokens": self.spec.max_tokens, "messages": messages}
        if system:
            params["system"] = marked(system)
        # No temperature: the API has rejected it since version 2026-10-21 (anthropic SDK 2.x).
        r = self._client.messages.create(**params)
        if getattr(r, "stop_reason", None) == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
        u = getattr(r, "usage", None)
        read, written = (getattr(u, k, 0) or 0 for k in ("cache_read_input_tokens", "cache_creation_input_tokens"))
        # input_tokens is only the uncached rest
        usage = _usage((getattr(u, "input_tokens", 0) or 0) + read + written, getattr(u, "output_tokens", 0) or 0, read)
        return LLMResult(text=text, parsed=parse_json_loose(text), model=getattr(r, "model", "") or self.model, usage=usage)


def make_client(name: str, env: Mapping[str, str], model: str | None = None) -> LLMClient:
    spec = PROVIDERS.get(name)
    if spec is None:
        raise ValueError(f"未知のプロバイダー: {name}")
    key = env.get(spec.key_env)
    if not key:
        raise ValueError(f"環境変数 {spec.key_env} が設定されていません ({name})")
    return LLMClient(spec, key, model)
