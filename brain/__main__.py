import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from brain.character import CharacterConfigError, load_character
from brain.llm import available_providers
from brain.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def _die(msg: str):
    print(msg)
    raise SystemExit(1)


def main(argv=None, env=None, run=None):
    p = argparse.ArgumentParser(prog="brain")
    p.add_argument("--character", default=str(ROOT / "character.yaml"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--provider")
    args = p.parse_args(argv)

    if env is None:  # tests inject env and never touch a real .env
        load_dotenv(ROOT / ".env", override=False)
        env = dict(os.environ)
    try:
        character = load_character(Path(args.character))
    except CharacterConfigError as e:
        _die(str(e))
    except OSError as e:
        _die(f"character.yaml を読めません: {e}")

    avail = available_providers(env)
    if not avail:
        _die(".env に API キーを 1 つ以上書いてください")
    provider = args.provider or avail[0]
    if provider not in avail:
        _die(f"プロバイダー {provider} は使えません (.env にキーがありません)。使えるもの: {', '.join(avail)}")

    if run is None:
        import uvicorn
        run = uvicorn.run
    run(create_app(character, env, provider), host=args.host, port=args.port)


if __name__ == "__main__":
    main(sys.argv[1:])
