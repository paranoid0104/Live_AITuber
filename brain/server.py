"""HTTP API consumed by the speech service and the frontend."""
import json
import re
import threading
from dataclasses import replace
from typing import Callable, Mapping

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from brain.character import Character
from brain.emotion_engine import EmotionEngine, summarize
from brain.llm import PROVIDERS, LLMClient, LLMError, LLMResult, available_providers, make_client
from brain.prompt import RESPONSE_SCHEMA, Turn, build_idle_messages, build_messages

# Dropping the oldest turn on every reply would change the start of the history each time and defeat the
# provider's prompt cache, so it grows to MAX and is then cut to KEEP in one go.
HISTORY_MAX = 20
HISTORY_KEEP = 10
_POLARITIES = {"positive", "neutral", "negative", "aggressive"}


class ChatIn(BaseModel):
    message: str = ""
    speaker: str = "視聴者"
    source: str = "chat"
    viewer: dict | None = None


class IdleIn(BaseModel):
    mode: str = "idle"


class BackendIn(BaseModel):
    backend: str
    model: str | None = None


class PersonaIn(BaseModel):
    text: str


PERSONA_MAX_CHARS = 20_000


def _num(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0
    return max(0.0, min(1.0, float(v)))


def create_app(
    character: Character,
    env: Mapping[str, str],
    provider: str,
    client_factory: Callable[[str, Mapping[str, str], str | None], LLMClient] = make_client,
) -> FastAPI:
    app = FastAPI()
    engine = EmotionEngine()
    history: list[Turn] = []
    state = {"client": client_factory(provider, env, None), "character": character}
    # ponytail: short state lock only; the LLM call runs outside it, so two concurrent
    # chats may read the same history snapshot (fine for one stream; serialize chats if needed).
    lock = threading.Lock()

    def salvage(raw: str) -> str:
        """Best-effort text from a truncated JSON reply, else cut at the first brace."""
        m = re.search(r'"response"\s*:\s*"', raw)
        if m:
            tail, i, esc = raw[m.end():], 0, False
            for i, ch in enumerate(tail):
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    tail = tail[:i]
                    break
            try:
                tail = json.loads('"' + tail + '"')
            except ValueError:
                tail = re.sub(r"\\(u[0-9a-fA-F]{0,3})?$", "", tail)
            if tail.strip():
                return tail.strip()
        return raw.split("{", 1)[0].strip()

    def ask(client: LLMClient, messages: list[dict]) -> LLMResult:
        try:
            return client.chat_json(messages, RESPONSE_SCHEMA)
        except LLMError as e:
            raise HTTPException(502, str(e))

    def apply(client: LLMClient, result: LLMResult) -> tuple[str, dict]:
        """Turn an LLMResult into a reply and update the engine. Caller holds the lock."""
        parsed = result.parsed if isinstance(result.parsed, dict) else {}
        resp = parsed.get("response")
        json_parsed = isinstance(resp, str) and bool(resp)
        if json_parsed:
            text = resp
        else:
            text = salvage(result.text)
            if not text:
                raise HTTPException(502, f"{client.provider} から読める応答が返りませんでした")
        emo = parsed.get("emotion") if json_parsed and isinstance(parsed.get("emotion"), dict) else {}
        label = emo.get("primary") if isinstance(emo.get("primary"), str) else "neutral"
        sec = emo.get("secondary") if isinstance(emo.get("secondary"), str) else None
        pol = parsed.get("input_polarity") if json_parsed else None
        pol = pol if isinstance(pol, str) and pol in _POLARITIES else "neutral"
        ev = parsed.get("event_summary") if json_parsed else None
        ev = ev[:80] if isinstance(ev, str) else ""
        u = engine.update_from_llm(label, _num(emo.get("intensity")), sec,
                                   _num(emo.get("secondary_intensity")), pol, ev)
        return text, {
            "text": text,
            "emotion": {"primary": u.primary, "intensity": u.intensity,
                        "secondary": u.secondary, "secondary_intensity": u.secondary_intensity},
            "display_emotion": {"primary": u.primary, "intensity": u.intensity},
            "mode": u.mode, "mode_changed": u.mode_changed,
            "internal_state": u.internal_state, "modifiers_apt": u.modifiers_apt,
            "input_polarity": pol, "event_summary": ev,
            "model": client.model, "backend": client.provider, "json_parsed": json_parsed,
        }

    def turn(build, speaker: str, user: str) -> dict:
        with lock:
            client, hist = state["client"], list(history)
            messages = build(state["character"], engine.get_state_for_prompt(), hist)
        result = ask(client, messages)  # outside the lock
        with lock:
            text, out = apply(client, result)
            history.append(Turn(speaker, user, text))
            if len(history) > HISTORY_MAX:
                del history[:-HISTORY_KEEP]
        return out

    def backend_info() -> dict:
        c = state["client"]
        return {"current": c.provider, "model": c.model, "available": available_providers(env)}

    @app.get("/api/health")
    def health():
        c = state["client"]
        return {"ok": True, "provider": c.provider, "model": c.model}

    @app.post("/api/chat")
    def chat(body: ChatIn):
        message = body.message.strip()
        if not message:
            raise HTTPException(400, "message が空です")
        return turn(lambda c, e, h: build_messages(c, e, h, body.speaker, message), body.speaker, message)

    @app.post("/api/idle_speech")
    def idle_speech(body: IdleIn):
        if body.mode != "idle":
            return Response(status_code=204)
        return turn(build_idle_messages, "(独り言)", "")

    @app.get("/api/emotion")
    def emotion():
        with lock:
            engine.maybe_force_recover()
            return summarize(engine)

    @app.get("/api/llm_backend")
    def get_backend():
        return backend_info()

    @app.post("/api/llm_backend")
    def set_backend(body: BackendIn):
        try:
            client = client_factory(body.backend, env, body.model)
        except ValueError as e:
            raise HTTPException(400, str(e))
        with lock:
            state["client"] = client
        return backend_info()

    @app.get("/api/llm_models")
    def models(backend: str):
        try:
            client = state["client"] if backend == state["client"].provider else client_factory(backend, env, None)
            return {"models": client.list_models(), "favorites": []}
        except (ValueError, LLMError) as e:
            return {"models": [], "favorites": [], "error": str(e)}

    def persona_info() -> dict:
        c = state["character"]
        return {"text": c.persona_text, "path": str(c.persona_path or "")}

    @app.get("/api/persona")
    def get_persona():
        return persona_info()

    @app.put("/api/persona")
    def put_persona(body: PersonaIn):
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "人格の設定が空です")
        if len(text) > PERSONA_MAX_CHARS:
            raise HTTPException(400, f"人格の設定は {PERSONA_MAX_CHARS} 文字までです")
        text += "\n"
        with lock:  # one save at a time: they share the .tmp file
            path = state["character"].persona_path
            if path:  # the persona file keeps the edit across restarts
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text(text, encoding="utf-8", newline="")  # keep LF on Windows
                tmp.replace(path)
            state["character"] = replace(state["character"], persona_text=text)
        return persona_info()

    @app.get("/api/character")
    def get_character():
        return {"name": character.name, "call_names": list(character.call_names),
                "reading": character.reading, "first_person": character.first_person}

    return app
