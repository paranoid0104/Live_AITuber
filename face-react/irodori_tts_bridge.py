"""Irodori-TTS bridge: the same HTTP contract as style_bert_vits2_bridge.py (POST /tts -> WAV).

Run with the Irodori-TTS venv (scripts/start.ps1 does this for TTS_ENGINE=irodori). The voice comes from
voice.irodori in character.yaml. irodori_tts is imported lazily so the config and the request mapping can be
tested without it.

Without a reference clip the model picks a different speaker for every sentence, so when the character only has
a caption, one sample clip is made from it at startup and used as the reference for everything that is said.
"""
import argparse
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_CHECKPOINT = "Aratako/Irodori-TTS-v4.1-Small"
DEFAULT_CAPTION = "明るく親しみやすい若い女性の声。"
SAMPLE_PATH = Path(__file__).resolve().parent / "outputs" / "irodori_voice.wav"
# About 25 s: the model card recommends roughly 30 s of reference speech.
SAMPLE_TEXT = (
    "はじめまして、こんにちは。今日は来てくれてありがとう。朝からいい天気で、窓を開けたら気持ちのいい風が"
    "入ってきました。最近は新しい本を読んでいて、続きが気になって夜ふかしをしてしまいます。みなさんは、"
    "どんな一日でしたか。よかったら、ゆっくりお話ししていってくださいね。"
)
WARMUP_TEXT = "こんにちは、今日もいい天気だね。"

TTS_LOCK = threading.Lock()  # one synthesis at a time (same as the SBV2 bridge)
_state: dict = {"runtime": None, "request_type": None, "voice": {}, "ready": False}


def load_voice(character: Path) -> dict:
    """voice.irodori of character.yaml -> {checkpoint, ref_wavs, caption, seed}. ValueError names the bad key."""
    import yaml

    data = yaml.safe_load(character.read_text(encoding="utf-8"))
    voice = data.get("voice") if isinstance(data, dict) else None
    conf = (voice.get("irodori") if isinstance(voice, dict) else None) or {}
    if not isinstance(conf, dict):
        raise ValueError("voice.irodori: must be a mapping")
    unknown = set(conf) - {"checkpoint", "ref_wav", "caption", "seed"}
    if unknown:
        raise ValueError(f"voice.irodori.{sorted(map(str, unknown))[0]}: unknown key")
    for key in ("checkpoint", "caption"):
        if conf.get(key) is not None and not isinstance(conf[key], str):
            raise ValueError(f"voice.irodori.{key}: must be a string")
    seed = conf.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("voice.irodori.seed: must be an integer")

    def local(key: str, value: str) -> str:
        path = (character.parent / value).resolve()
        if not path.is_file():
            raise ValueError(f"voice.irodori.{key}: file not found: {path}")
        return str(path)

    checkpoint = conf.get("checkpoint") or DEFAULT_CHECKPOINT
    if checkpoint.lower().endswith((".safetensors", ".pt")):
        checkpoint = local("checkpoint", checkpoint)
    refs = conf.get("ref_wav") or []
    refs = [refs] if isinstance(refs, str) else refs
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise ValueError("voice.irodori.ref_wav: must be a file or a list of files")
    caption = conf.get("caption") or None
    if not refs and not caption and checkpoint == DEFAULT_CHECKPOINT:
        caption = DEFAULT_CAPTION
    return {"checkpoint": checkpoint, "ref_wavs": [local("ref_wav", r) for r in refs], "caption": caption, "seed": seed}


def request_kwargs(body: dict, voice: dict) -> dict:
    """Map a face-react /tts body to SamplingRequest kwargs. Raises ValueError on empty text."""
    text = str(body.get("text") or "").strip()
    if not text:
        raise ValueError("text field is required")
    # 6 steps with the sway schedule sound the same speaker as 24 steps in less than half the time.
    kwargs = {"text": text, "num_steps": 6, "t_schedule_mode": "sway"}
    if voice.get("ref_wavs"):
        kwargs["ref_wavs"] = voice["ref_wavs"]
    else:
        kwargs["no_ref"] = True  # a checkpoint fine-tuned to one speaker
    if voice.get("caption"):
        kwargs["caption"] = voice["caption"]
    try:
        speed = float(body.get("speed"))
    except (TypeError, ValueError):
        speed = 0.0
    if speed > 0:
        kwargs["duration_scale"] = 1.0 / speed
    return kwargs


def synthesize(**kwargs) -> bytes:
    import soundfile as sf

    with TTS_LOCK:
        result = _state["runtime"].synthesize(_state["request_type"](**kwargs))
    buf = io.BytesIO()
    sf.write(buf, result.audio.float().cpu().numpy().reshape(-1), int(result.sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def load_runtime(voice: dict) -> None:
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, download_hf_checkpoint

    checkpoint = voice["checkpoint"]
    if not Path(checkpoint).is_file():
        checkpoint = download_hf_checkpoint(checkpoint)
    if torch.cuda.is_available():
        device, precision = "cuda", "bf16"
    else:
        device, precision = "cpu", "fp32"
        print("[irodori] WARNING: CUDA is not available; running on the CPU (slow)", flush=True)
    _state["runtime"] = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=checkpoint, model_device=device, model_precision=precision,
        codec_device=device, codec_precision=precision,
    ))
    _state["request_type"] = SamplingRequest
    if voice["caption"] and not voice["ref_wavs"]:
        sample = synthesize(text=SAMPLE_TEXT, caption=voice["caption"], no_ref=True, seed=voice["seed"], num_steps=40)
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        SAMPLE_PATH.write_bytes(sample)
        voice = {**voice, "ref_wavs": [str(SAMPLE_PATH)]}
        print(f"[irodori] voice sample made from the caption: {SAMPLE_PATH}", flush=True)
    _state["voice"] = voice
    for _ in range(2):
        synthesize(**request_kwargs({"text": WARMUP_TEXT}, voice))
    if device == "cuda":
        torch.cuda.empty_cache()  # give back what only the long sample needed
    _state["ready"] = True
    print("[irodori] ready", flush=True)


def load_or_exit(voice: dict) -> None:
    try:
        load_runtime(voice)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)  # so that start.bat reports the failure at once instead of waiting


class IrodoriBridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # one line per synthesis is printed below
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path != "/health":
            return self._json(404, {"error": "Use POST /tts or GET /health"})
        self._json(200 if _state["ready"] else 503, {
            "status": "ok" if _state["ready"] else "loading", "bridge": "Irodori-TTS", **_state["voice"],
        })

    def do_POST(self):
        if self.path not in ("/tts", "/"):
            return self._json(404, {"error": "Not found. Use POST /tts"})
        try:
            body = json.loads(self.rfile.read(max(0, int(self.headers.get("Content-Length") or 0))))
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            kwargs = request_kwargs(body, _state["voice"])
        except ValueError as exc:  # includes bad JSON and bad UTF-8
            return self._json(400, {"error": str(exc)})
        if not _state["ready"]:
            return self._json(503, {"error": "Irodori-TTS is still loading"})
        start = time.perf_counter()
        try:
            wav = synthesize(**kwargs)
        except Exception as exc:
            traceback.print_exc()
            sys.stderr.flush()
            return self._json(500, {"error": str(exc)})
        print(f"[irodori] chars={len(kwargs['text'])} {(time.perf_counter() - start) * 1000:.0f}ms", flush=True)
        self._send(200, wav, "audio/wav")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", required=True, type=Path)
    parser.add_argument("--irodori", required=True, help="Irodori-TTS folder (the git clone)")
    parser.add_argument("--port", type=int, default=5003)
    args = parser.parse_args()
    try:
        voice = load_voice(args.character.resolve())
    except ValueError as exc:
        raise SystemExit(f"{args.character}: {exc}")
    sys.path.insert(0, args.irodori)
    # cuDNN plans attention anew for every new length, which makes each new sentence 2-3x slower.
    os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
    # Serve first so /health answers 503 while loading.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), IrodoriBridgeHandler)
    threading.Thread(target=load_or_exit, args=(voice,), daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
