import pytest
from fastapi.testclient import TestClient

from brain.character import load_character
from brain.llm import LLMError, LLMResult
from brain.server import create_app
from brain.tests.conftest import write_char

OK = {"response": "こんにちは!", "input_polarity": "positive", "event_summary": "greeting",
      "emotion": {"primary": "joy", "intensity": 0.7, "secondary": None, "secondary_intensity": 0.0}}


class FakeClient:
    def __init__(self, provider="openai", text="", parsed=None, error=None, models=None, log=None):
        self.provider, self.model = provider, f"{provider}-model"
        self.text, self.parsed, self.error, self.models, self.log = text, parsed, error, models, log

    def chat_json(self, messages, schema):
        if self.log is not None:
            self.log.append(messages)
        if self.error:
            raise LLMError(f"{self.provider} へのリクエストに失敗しました: boom")
        return LLMResult(self.text, self.parsed, self.model, {})

    def list_models(self):
        if self.models is None:
            raise LLMError(f"{self.provider} へのモデル一覧の取得に失敗しました: boom")
        return self.models


def make(tmp_path, **kw):
    ch = load_character(write_char(tmp_path, voice={"model": "m"}))
    env = {"OPENAI_API_KEY": "x", "OPENROUTER_API_KEY": "y"}
    factory = lambda name, e, model=None: FakeClient(provider=name, **kw)  # noqa: E731
    return TestClient(create_app(ch, env, "openai", client_factory=factory))


@pytest.fixture
def log():
    return []


@pytest.fixture
def client_ok(tmp_path, log):
    return make(tmp_path, text="{}", parsed=OK, models=["m1"], log=log)


@pytest.fixture
def client_raw_text(tmp_path):
    return make(tmp_path, text='やあやあ{"respo', parsed=None)


@pytest.fixture
def client_down(tmp_path):
    return make(tmp_path, error=True)


@pytest.fixture
def client_models_fail(tmp_path):
    return make(tmp_path, text="{}", parsed=OK, models=None)


def test_chat_contract(client_ok):
    r = client_ok.post("/api/chat", json={"message": "やあ", "speaker": "A", "rap_mode": True})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "こんにちは!" and body["emotion"]["primary"] == "joy"
    assert {"display_emotion", "mode", "internal_state", "input_polarity", "model",
            "backend", "json_parsed", "modifiers_apt", "mode_changed", "event_summary"} <= set(body)
    assert body["json_parsed"] is True and body["backend"] == "openai"


def test_broken_json_still_speaks(client_raw_text):
    body = client_raw_text.post("/api/chat", json={"message": "x"}).json()
    assert body["text"] == "やあやあ" and body["emotion"]["primary"] == "neutral" and body["json_parsed"] is False


def test_unparseable_empty_is_502(tmp_path):
    c = make(tmp_path, text='{"a"', parsed=None)
    r = c.post("/api/chat", json={"message": "x"})
    assert r.status_code == 502 and "openai" in r.json()["detail"]


def test_bad_emotion_values_are_sanitised(tmp_path):
    bad = {"response": "ok", "input_polarity": "weird", "event_summary": "e" * 200,
           "emotion": {"primary": "joy", "intensity": 9, "secondary": 5, "secondary_intensity": "x"}}
    body = make(tmp_path, text="{}", parsed=bad).post("/api/chat", json={"message": "x"}).json()
    assert body["input_polarity"] == "neutral" and len(body["event_summary"]) == 80
    assert body["emotion"]["intensity"] <= 1.0 and body["emotion"]["secondary"] is None


def test_llm_error_is_502_with_provider(client_down):
    r = client_down.post("/api/chat", json={"message": "x"})
    assert r.status_code == 502 and "openai" in r.json()["detail"]


def test_empty_message_400(client_ok):
    assert client_ok.post("/api/chat", json={"message": "  "}).status_code == 400


def test_switch_to_keyless_provider_400(tmp_path):
    ch = load_character(write_char(tmp_path, voice={"model": "m"}))
    c = TestClient(create_app(ch, {"OPENAI_API_KEY": "x"}, "openai"))
    assert c.post("/api/llm_backend", json={"backend": "anthropic"}).status_code == 400
    assert c.post("/api/llm_backend", json={"backend": "nope"}).status_code == 400
    assert c.get("/api/llm_backend").json()["current"] == "openai"


def test_switch_backend_ok(client_ok):
    r = client_ok.post("/api/llm_backend", json={"backend": "openrouter", "model": "z"})
    assert r.status_code == 200 and r.json()["current"] == "openrouter"
    assert client_ok.get("/api/health").json()["provider"] == "openrouter"


def test_llm_models_error_is_200(client_models_fail):
    r = client_models_fail.get("/api/llm_models", params={"backend": "openai"})
    assert r.status_code == 200 and r.json()["models"] == [] and "error" in r.json()


def test_llm_models_ok(client_ok):
    assert client_ok.get("/api/llm_models", params={"backend": "openrouter"}).json()["models"] == ["m1"]


def test_history_is_cut_in_one_go(client_ok, log):
    for i in range(25):
        client_ok.post("/api/chat", json={"message": str(i)})
    # 20 turns at most, then back to the latest 10: the start of the history rarely changes
    assert [sum(m["role"] == "assistant" for m in msgs) for msgs in log] == [*range(21), 10, 11, 12, 13]
    assert log[21][1]["content"] == "視聴者: 11"


def test_idle_adds_history(client_ok, log):
    assert client_ok.post("/api/idle_speech", json={}).status_code == 200
    client_ok.post("/api/chat", json={"message": "a"})
    assert any(m["role"] == "assistant" for m in log[-1])


def test_character_endpoint_hides_image(client_ok):
    body = client_ok.get("/api/character").json()
    assert "image" not in body and body["name"] == "ユイ"


def test_idle_other_modes_204(client_ok):
    assert client_ok.post("/api/idle_speech", json={"mode": "greet"}).status_code == 204


def test_health_and_emotion(client_ok):
    assert client_ok.get("/api/health").json() == {"ok": True, "provider": "openai", "model": "openai-model"}
    assert client_ok.get("/api/emotion").status_code == 200


def test_emotion_and_backend_not_blocked_by_inflight_chat(tmp_path):
    import threading
    started, release = threading.Event(), threading.Event()

    class Slow(FakeClient):
        def chat_json(self, messages, schema):
            started.set()
            release.wait(10)
            return super().chat_json(messages, schema)

    ch = load_character(write_char(tmp_path, voice={"model": "m"}))
    env = {"OPENAI_API_KEY": "x", "OPENROUTER_API_KEY": "y"}
    c = TestClient(create_app(ch, env, "openai",
                              client_factory=lambda n, e, m=None: Slow(provider=n, text="{}", parsed=OK)))
    t = threading.Thread(target=lambda: c.post("/api/chat", json={"message": "x"}))
    t.start()
    try:
        assert started.wait(5)
        done = []
        w = threading.Thread(target=lambda: done.append(
            (c.get("/api/emotion").status_code,
             c.post("/api/llm_backend", json={"backend": "openrouter"}).status_code)))
        w.start()
        w.join(3)
        assert done == [(200, 200)]
    finally:
        release.set()
        t.join(5)


@pytest.mark.parametrize("text,expected", [
    ('{"response":"こんに', "こんに"),
    ('{"response":"a\\"b', 'a"b'),
    ('{"response":"abc\\u30', "abc"),
    ('{"response":"abc\\', "abc"),
    ("やあやあ", "やあやあ"),
])
def test_truncated_json_is_salvaged(tmp_path, text, expected):
    r = make(tmp_path, text=text, parsed=None).post("/api/chat", json={"message": "x"})
    body = r.json()
    assert r.status_code == 200 and body["text"] == expected
    assert body["json_parsed"] is False and body["emotion"]["primary"] == "neutral"


def test_complete_reply_uses_parsed_path(client_ok):
    assert client_ok.post("/api/chat", json={"message": "x"}).json()["json_parsed"] is True


def test_out_of_set_emotion_is_neutral(tmp_path):
    bad = OK | {"emotion": {"primary": "ecstatic", "intensity": 0.8, "secondary": None, "secondary_intensity": 0}}
    r = make(tmp_path, text="{}", parsed=bad).post("/api/chat", json={"message": "x"})
    assert r.status_code == 200 and r.json()["emotion"]["primary"] == "neutral"


def test_idle_llm_error_is_502(client_down):
    r = client_down.post("/api/idle_speech", json={})
    assert r.status_code == 502 and "openai" in r.json()["detail"]


def test_persona_edit_saves_file_and_changes_prompt(tmp_path, log):
    c = make(tmp_path, text="{}", parsed=OK, log=log)
    assert c.get("/api/persona").json()["text"] == "persona"
    r = c.put("/api/persona", json={"text": "  ツンデレで毒舌。語尾は「〜だし」。  "})
    assert r.status_code == 200 and r.json()["text"] == "ツンデレで毒舌。語尾は「〜だし」。\n"
    assert (tmp_path / "persona.md").read_bytes() == "ツンデレで毒舌。語尾は「〜だし」。\n".encode()
    c.post("/api/chat", json={"message": "やあ"})
    c.post("/api/idle_speech", json={})
    for messages in log:
        assert "語尾は「〜だし」" in messages[0]["content"] and "\npersona\n" not in messages[0]["content"]


def test_persona_rejects_empty_and_too_long(tmp_path):
    c = make(tmp_path, text="{}", parsed=OK)
    assert c.put("/api/persona", json={"text": "   "}).status_code == 400
    assert c.put("/api/persona", json={"text": "あ" * 20_001}).status_code == 400
    assert (tmp_path / "persona.md").read_text(encoding="utf-8") == "persona"


def test_non_string_polarity_is_neutral(tmp_path):
    c = make(tmp_path, text="{}", parsed={**OK, "input_polarity": []})
    r = c.post("/api/chat", json={"message": "やあ"})
    assert r.status_code == 200 and r.json()["input_polarity"] == "neutral"
