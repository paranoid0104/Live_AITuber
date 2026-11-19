import importlib.util
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from brain.emotion_engine import EmotionEngine, summarize

_orig_env = os.environ.get("EMOTION_ENGINE_ORIGINAL", "")
ORIGINAL = Path(_orig_env) if _orig_env else None


def test_no_ml_imports():
    src = (Path(__file__).parents[1] / "emotion_engine.py").read_text(encoding="utf-8")
    assert "torch" not in src and "apt_inference" not in src and "stage3" not in src


def test_repeated_serious_anger_enters_rage_and_stays():
    e = EmotionEngine()
    e.update_from_llm("joy", 0.8, input_polarity="positive")
    modes = [e.update_from_llm("anger_serious", 1.0, input_polarity="aggressive").mode for _ in range(3)]
    assert modes[-1] == "Rage"
    assert e.update_from_llm("neutral", 0.1, input_polarity="neutral").mode == "Rage"


def test_unknown_label_is_neutral():
    assert EmotionEngine().update_from_llm("bogus", 0.9).primary == "neutral"


def test_force_recover_leaves_shutdown():
    e = EmotionEngine()
    e.current_state["mode"] = "Shutdown"
    e.current_state["mode_entered_monotonic"] -= 10_000
    assert e.maybe_force_recover() is True and e.current_state["mode"] == "Normal"


def test_force_recover_noop_in_normal():
    assert EmotionEngine().maybe_force_recover() is False


def test_summary_keys():
    assert set(summarize(EmotionEngine())) == {"primary", "intensity", "secondary", "secondary_intensity",
        "pad", "discrete", "mode", "internal_state", "modifiers_apt", "plutchik"}


@pytest.mark.skipif(
    ORIGINAL is None or not ORIGINAL.exists(),
    reason="set EMOTION_ENGINE_ORIGINAL to the original emotion_engine.py to run",
)
def test_equivalent_to_original(monkeypatch):
    sys.path.insert(0, str(ORIGINAL.parent))
    try:
        spec = importlib.util.spec_from_file_location("_orig_emotion_engine", ORIGINAL)
        orig = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, orig)
        spec.loader.exec_module(orig)
    finally:
        sys.path.remove(str(ORIGINAL.parent))
    import brain.emotion_engine as port

    clock = {"t": 1000.0}

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1) + timedelta(seconds=clock["t"])

    for m in (orig, port):
        monkeypatch.setattr(m, "datetime", FakeDT)
        monkeypatch.setattr(m.time, "monotonic", lambda: clock["t"])

    a = orig.EmotionEngine({}, False, None, "rule")
    b = port.EmotionEngine()
    steps = [
        ("joy", 0.8, None, 0.0, "positive", 12), ("joy", 0.9, "curiosity", 0.4, "positive", 7),
        ("anger_serious", 1.0, None, 0.0, "aggressive", 6), ("anger_serious", 1.0, "fear", 0.5, "aggressive", 6),
        ("neutral", 0.1, None, 0.0, "neutral", 30), ("fear", 1.0, None, 0.0, None, 5),
        ("fear", 1.0, "sadness", 0.9, None, 5), ("sadness", 0.9, None, 0.0, None, 20),
        ("sadness", 1.0, None, 0.0, None, 90), ("happy", 0.9, None, 0.0, "positive", 400),
        ("joy", 1.0, None, 0.0, "positive", 5), ("bogus", 0.5, None, 0.0, None, 60),
    ]
    for label, inten, sec, sec_i, pol, gap in steps:
        clock["t"] += gap
        kw = dict(secondary_label=sec, secondary_intensity=sec_i, input_polarity=pol)
        ua, ub = a.update_from_llm(label, inten, **kw), b.update_from_llm(label, inten, **kw)
        assert (ua.mode, ua.primary, ua.secondary, ua.mode_changed) == (
            ub.mode, ub.primary, ub.secondary, ub.mode_changed)
        for f in ("intensity", "secondary_intensity", "pad", "discrete", "delta",
                  "internal_state", "modifiers_apt"):
            assert getattr(ua, f) == pytest.approx(getattr(ub, f), abs=1e-9), f
        assert a.current_state["plutchik"] == pytest.approx(b.current_state["plutchik"], abs=1e-9)
        assert a.maybe_force_recover() == b.maybe_force_recover()
        for k in ("internal_state", "modifiers_apt", "plutchik"):
            assert a.current_state[k] == pytest.approx(b.current_state[k], abs=1e-9), k
