"""start.ps1 は常に --use_tensorrt_hybrid を付けるので、エンジンが無い・読めない時に PyTorch へ戻ること。"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer
from modules.live_portrait.tensorrt_hybrid import LivePortraitTensorRTHybrid


def load(engine_dir):
    return LivePortraitInferencer(use_tensorrt_hybrid=True, tensorrt_engine_dir=engine_dir).load_tensorrt_hybrid()


def test_missing_engines_fall_back():
    with tempfile.TemporaryDirectory() as d:
        assert load(d) is None


def test_unreadable_engines_fall_back():
    with tempfile.TemporaryDirectory() as d:
        for name in LivePortraitTensorRTHybrid.REQUIRED_ENGINES.values():
            (Path(d) / name).write_bytes(b"not an engine" * 100)
        assert load(d) is None


if __name__ == "__main__":
    test_missing_engines_fall_back()
    test_unreadable_engines_fall_back()
    print("ok")
