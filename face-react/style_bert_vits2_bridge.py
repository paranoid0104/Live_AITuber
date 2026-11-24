import json
import logging
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


STYLE_BERT_URL = os.environ.get("STYLE_BERT_VITS2_URL", "http://127.0.0.1:5000").rstrip("/")
BRIDGE_HOST = os.environ.get("STYLE_BERT_BRIDGE_HOST", "127.0.0.1")
BRIDGE_PORT = int(os.environ.get("STYLE_BERT_BRIDGE_PORT", "5003"))
# No default: the model comes from the character (voice.model in character.yaml).
MODEL_NAME = os.environ.get("STYLE_BERT_MODEL_NAME", "")
SPEAKER_ID = int(os.environ.get("STYLE_BERT_SPEAKER_ID", "0"))
STYLE = os.environ.get("STYLE_BERT_STYLE", "Neutral")
LANGUAGE = os.environ.get("STYLE_BERT_LANGUAGE", "JP")
TTS_FORWARD_LOCK = threading.Lock()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Max-Age": "86400",
}


def _bool_query_value(value) -> str:
    if isinstance(value, str):
        return "true" if value.strip().lower() in ("1", "true", "yes", "on") else "false"
    return "true" if bool(value) else "false"


def style_bert_voice_params_from_body(body: dict) -> dict[str, str]:
    text = str(body.get("text", "")).strip()
    try:
        speed = float(body.get("speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    default_length = 1.0 / speed if speed > 0 else 1.0

    params = {
        "text": text,
        "encoding": "utf-8",
        "model_name": str(body.get("model_name", MODEL_NAME)),
        "speaker_id": str(body.get("speaker_id", SPEAKER_ID)),
        "language": str(body.get("language", LANGUAGE)),
        "style": str(body.get("style", STYLE)),
        "length": str(body.get("length", f"{default_length:.4f}")),
        "auto_split": _bool_query_value(body.get("auto_split", True)),
        "split_interval": str(body.get("split_interval", "0.25")),
    }
    for key in (
        "sdp_ratio",
        "noise",
        "noisew",
        "intonation_scale",
        "pitch_scale",
        "style_weight",
    ):
        if key in body and body[key] is not None:
            params[key] = str(body[key])
    if "noise_w" in body and "noisew" not in params and body["noise_w"] is not None:
        params["noisew"] = str(body["noise_w"])
    return params


class StyleBertBridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        logger.info("%s - %s", self.client_address[0], format % args)

    def _add_cors_headers(self):
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._add_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._add_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "bridge": "Style-Bert-VITS2",
                    "upstream": STYLE_BERT_URL,
                    "model_name": MODEL_NAME,
                    "language": LANGUAGE,
                },
            )
            return
        self._send_json(404, {"error": "Use POST /tts or GET /health"})

    def do_POST(self):
        if self.path not in ("/tts", "/"):
            self._send_json(404, {"error": "Not found. Use POST /tts"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return

        try:
            raw_body = self.rfile.read(content_length)
            body = json.loads(raw_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        text = str(body.get("text", "")).strip()
        if not text:
            self._send_json(400, {"error": "text field is required"})
            return

        params = style_bert_voice_params_from_body(body)
        url = f"{STYLE_BERT_URL}/voice?{urllib.parse.urlencode(params)}"
        logger.info("Forwarding TTS to Style-Bert-VITS2: text='%s...' length=%s", text[:30], params["length"])

        try:
            with TTS_FORWARD_LOCK:
                request = urllib.request.Request(url, method="POST")
                with urllib.request.urlopen(request, timeout=180) as response:
                    audio_data = response.read()
                    content_type = response.headers.get("Content-Type", "audio/wav")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            logger.error("Style-Bert-VITS2 returned %s: %s", exc.code, error_body)
            self._send_json(exc.code, {"error": f"Style-Bert-VITS2 error: {error_body}"})
            return
        except urllib.error.URLError as exc:
            logger.error("Cannot connect to Style-Bert-VITS2: %s", exc.reason)
            self._send_json(
                503,
                {"error": f"Style-Bert-VITS2 is not available at {STYLE_BERT_URL}: {exc.reason}"},
            )
            return
        except Exception as exc:
            logger.exception("Unexpected bridge error")
            self._send_json(500, {"error": str(exc)})
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(audio_data)))
        self._add_cors_headers()
        self.end_headers()
        self.wfile.write(audio_data)


def main():
    if not MODEL_NAME:
        raise SystemExit(
            "STYLE_BERT_MODEL_NAME is not set. Set it to voice.model from your character.yaml "
            "(the start script does this for you)."
        )
    server = ThreadingHTTPServer((BRIDGE_HOST, BRIDGE_PORT), StyleBertBridgeHandler)
    logger.info("Bridge started: http://%s:%s/tts", BRIDGE_HOST, BRIDGE_PORT)
    logger.info("Forwarding to Style-Bert-VITS2: %s", STYLE_BERT_URL)
    server.serve_forever()


if __name__ == "__main__":
    main()
