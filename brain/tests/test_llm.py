from dataclasses import replace
import httpx
import openai
from types import SimpleNamespace as NS

import pytest

from brain import llm
from brain.llm import (PROVIDERS, LLMError, available_providers, make_client,
                       parse_json_loose)


def _http_err(cls, status):
    return cls("err", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


def _bad_request(fmt):
    return _http_err(openai.BadRequestError, 400)


class _Handle:
    """Test-facing control of the fake OpenAI SDK; no network."""

    def __init__(self):
        self.rejected: set[str] = set()
        self.error: Exception | None = None
        self.content = '{"response": "ok"}'
        self.calls: list[dict] = []
        self.init: dict = {}
        self.models = ["m1", "m2"]
        self.cached = None

    def reject(self, fmt):
        self.rejected.add(fmt)

    def fail_all(self, exc):
        self.error = exc


@pytest.fixture
def fake_openai(monkeypatch):
    h = _Handle()

    class FakeOpenAI:
        def __init__(self, **kw):
            h.init = kw
            h.calls = []
            self.chat = NS(completions=NS(create=self._create))
            self.models = NS(list=lambda: NS(data=[NS(id=m) for m in h.models]))

        def _create(self, **params):
            h.calls.append(params)
            if h.error:
                raise h.error
            fmt = (params.get("response_format") or {}).get("type")
            if fmt in h.rejected:
                raise _bad_request(fmt)
            return NS(choices=[NS(message=NS(content=h.content), finish_reason="stop")],
                      usage=NS(prompt_tokens=1, completion_tokens=2, total_tokens=3,
                               prompt_tokens_details=NS(cached_tokens=h.cached)))

    monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)
    return h


def test_available_only_with_keys():
    assert available_providers({"OPENAI_API_KEY": "x", "XAI_API_KEY": ""}) == ["openai"]


def test_make_client_without_key_raises():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        make_client("openrouter", {})


def test_make_client_unknown_name():
    with pytest.raises(ValueError, match="nope"):
        make_client("nope", {})


def test_provider_order():
    assert not {"local", "vllm", "sft", "runpod"} & set(PROVIDERS)
    assert list(PROVIDERS) == ["openrouter", "openai", "anthropic", "xai", "sakura", "lmstudio"]


def test_lmstudio_uses_local_server_and_first_chat_model(fake_openai):
    fake_openai.models = ["text-embedding-nomic-embed-text-v1.5", "google/gemma-4-e4b"]
    c = make_client("lmstudio", {"LMSTUDIO_API_KEY": "lm-studio"})
    assert fake_openai.init["base_url"] == "http://127.0.0.1:1234/v1" and c.model == ""
    assert c.list_models() == ["google/gemma-4-e4b"]  # the frontend's model list skips embeddings too
    c.chat_json([{"role": "user", "content": "hi"}], schema={})
    assert c.model == "google/gemma-4-e4b" and fake_openai.calls[0]["model"] == "google/gemma-4-e4b"
    assert fake_openai.calls[0]["max_tokens"] == 2048  # room for a local model's thinking


def test_lmstudio_without_chat_model_is_llm_error(fake_openai):
    fake_openai.models = ["text-embedding-nomic-embed-text-v1.5"]
    c = make_client("lmstudio", {"LMSTUDIO_API_KEY": "lm-studio"})
    with pytest.raises(LLMError, match="lmstudio"):
        c.chat_json([{"role": "user", "content": "hi"}], schema={})
    assert fake_openai.calls == []


@pytest.mark.parametrize("raw,ok", [('{"response":"やあ"}', True), ('```json\n{"response":"やあ"}\n```', True),
                                     ('前置き {"response":"やあ"} 後書き', True), ('やあ', False), ('{"response":"や', False)])
def test_parse_json_loose(raw, ok):
    assert (parse_json_loose(raw) is not None) is ok


def test_chat_json_falls_back_when_schema_rejected(fake_openai):
    fake_openai.reject("json_schema")
    r = make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([{"role": "user", "content": "hi"}], schema={})
    assert r.parsed == {"response": "ok"} and fake_openai.calls[-1]["response_format"] == {"type": "json_object"}
    assert r.usage == {"prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 2, "total_tokens": 3}


def test_falls_through_to_plain_mode(fake_openai):
    fake_openai.reject("json_schema")
    fake_openai.reject("json_object")
    r = make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([], schema={})
    assert "response_format" not in fake_openai.calls[-1] and r.text == '{"response": "ok"}'


def test_param_assembly(fake_openai):
    make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([], schema={})
    p = fake_openai.calls[0]
    assert p["max_completion_tokens"] == 300 and "temperature" not in p and "max_tokens" not in p
    assert p["response_format"]["type"] == "json_schema"
    make_client("xai", {"XAI_API_KEY": "x"}, model="custom").chat_json([], schema={})
    p = fake_openai.calls[0]
    assert p["model"] == "custom" and p["temperature"] == 0.8 and p["top_p"] == 0.9 and p["max_tokens"] == 300
    assert "presence_penalty" not in p
    assert fake_openai.init["base_url"] == "https://api.x.ai/v1" and fake_openai.init["timeout"] == 60


def test_no_json_schema_starts_plain(fake_openai, monkeypatch):
    monkeypatch.setitem(PROVIDERS, "sakura", replace(PROVIDERS["sakura"], supports_json_schema=False))
    make_client("sakura", {"SAKURA_AI_API_KEY": "x"}).chat_json([], schema={})
    assert len(fake_openai.calls) == 1 and "response_format" not in fake_openai.calls[0]


def test_network_error_becomes_llm_error(fake_openai):
    fake_openai.fail_all(ConnectionError("down"))
    with pytest.raises(LLMError, match="openai") as ei:
        make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([], schema={})
    assert "down" in str(ei.value) and isinstance(ei.value.__cause__, ConnectionError)


def test_list_models(fake_openai):
    assert make_client("openai", {"OPENAI_API_KEY": "x"}).list_models() == ["m1", "m2"]


@pytest.fixture
def fake_anthropic(monkeypatch):
    h = NS(calls=[], error=None, usage=NS(input_tokens=4, output_tokens=5))

    class FakeAnthropic:
        def __init__(self, **kw):
            self.models = NS(list=lambda: NS(data=[NS(id="claude-x")]))
            self.messages = NS(create=self._create)

        def _create(self, **params):
            h.calls.append(params)
            if h.error:
                raise h.error
            return NS(content=[NS(type="text", text='{"response": "hi"}')], stop_reason="end_turn",
                      model="claude-haiku-4-5", usage=h.usage)

    monkeypatch.setattr(llm, "Anthropic", FakeAnthropic)
    return h


def _marked(text):
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def test_anthropic_marks_history_but_not_the_new_message(fake_anthropic, monkeypatch):
    monkeypatch.setattr(fake_anthropic, "usage", NS(input_tokens=4, output_tokens=5, cache_read_input_tokens=90,
                                                    cache_creation_input_tokens=6), raising=False)
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    r = make_client("anthropic", {"ANTHROPIC_API_KEY": "x"}).chat_json(msgs, schema={})
    assert fake_anthropic.calls[0]["messages"] == [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": _marked("b")}, {"role": "user", "content": "c"}]
    assert msgs[2]["content"] == "b"  # the caller's list is untouched
    assert r.usage == {"prompt_tokens": 100, "cached_tokens": 90, "completion_tokens": 5, "total_tokens": 105}


def test_openai_cached_tokens(fake_openai, capsys):
    fake_openai.cached = 1024
    r = make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([], schema={})
    assert r.usage["cached_tokens"] == 1024 and "cached=1024" in capsys.readouterr().out


def test_anthropic_splits_system(fake_anthropic):
    c = make_client("anthropic", {"ANTHROPIC_API_KEY": "x"})
    r = c.chat_json([{"role": "system", "content": "S"}, {"role": "user", "content": "u"}], schema={})
    p = fake_anthropic.calls[0]
    assert p["system"] == _marked("S") and p["messages"] == [{"role": "user", "content": "u"}]
    assert p["max_tokens"] == 300 and p["temperature"] == 0.8 and "top_p" not in p
    assert r.parsed == {"response": "hi"} and r.usage["total_tokens"] == 9
    assert c.list_models() == ["claude-x"]


def test_anthropic_error_becomes_llm_error(fake_anthropic):
    fake_anthropic.error = TimeoutError("slow")
    with pytest.raises(LLMError, match="anthropic"):
        make_client("anthropic", {"ANTHROPIC_API_KEY": "x"}).chat_json([], schema={})


def test_non_rejection_errors_stop_after_one_call(fake_openai):
    for exc in (openai.APIConnectionError(request=httpx.Request("POST", "http://x")),
                _http_err(openai.AuthenticationError, 401),
                _http_err(openai.RateLimitError, 429)):
        fake_openai.error = exc
        with pytest.raises(LLMError, match="openai") as ei:
            make_client("openai", {"OPENAI_API_KEY": "x"}).chat_json([], schema={})
        assert len(fake_openai.calls) == 1 and ei.value.__cause__ is exc


def test_client_max_retries_small(fake_openai):
    make_client("openai", {"OPENAI_API_KEY": "x"})
    assert fake_openai.init["max_retries"] == 1


def test_anthropic_joins_all_system_messages(fake_anthropic):
    msgs = [{"role": "system", "content": "A"}, {"role": "user", "content": "u"}, {"role": "system", "content": "B"}]
    make_client("anthropic", {"ANTHROPIC_API_KEY": "x"}).chat_json(msgs, schema={})
    p = fake_anthropic.calls[0]
    assert p["system"] == _marked("A\n\nB") and p["messages"] == [{"role": "user", "content": "u"}]
