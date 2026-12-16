# -*- coding: utf-8 -*-
"""Build every TensorRT engine the face renderer (LivePortrait) can use, in one command.

    appearance / spade / stitching : fp16
    motion                         : fp32  (fp16 produced NaN -> unstable face)
    dense_motion hourglass         : fp16  (build_dense_motion_core_trt.py explains the split)

The rest of the warping module stays in PyTorch: TensorRT has no 5D GridSample.

Usage (run inside face-react, .venv python, with the stack stopped):
    .venv\\Scripts\\python.exe tools\\build_liveportrait_trt.py --image ..\\characters\\sample\\face.png

Everything is built in a temporary folder and the same poses are rendered with PyTorch
and with the engines. The engines are copied to --engine-dir only if the pictures match,
so a failed build never leaves a half-made set behind.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dense_motion_core_trt import build_engine  # noqa: E402
from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer  # noqa: E402

FP16 = {
    "appearance_feature_extractor": True,
    "motion_extractor": False,
    "spade_generator": True,
    "stitching_retargeting_module": True,
}
POSES = [
    {},
    {"rotate_yaw": 8, "rotate_pitch": -4, "pupil_x": 5},
    {"rotate_yaw": -8, "rotate_roll": 4, "blink": -15},
    {"aaa": 80, "smile": 0.5},
    {"woo": 10, "eyebrow": 8, "wink": 10},
]


def render(image: str, crop_factor: float, engine_dir: Path | None = None, capture: list | None = None):
    """Render POSES; returns (frames, p50 ms per frame). capture collects real hourglass inputs."""
    inf = LivePortraitInferencer(use_tensorrt_hybrid=engine_dir is not None,
                                 tensorrt_engine_dir=str(engine_dir) if engine_dir else None)
    inf.preload_chatbot_avatar(avatar_path=image, crop_factor=crop_factor, warmup=True)
    if engine_dir is not None and inf.tensorrt_hybrid is None:
        raise SystemExit("The new engines could not be loaded (see the message above).")
    if capture is not None:
        hook = inf.warping_module.dense_motion_network.hourglass.register_forward_pre_hook(
            lambda _module, args: capture.append(args[0][0].detach().float().cpu()))
    frames = [inf.render_chatbot_expression(**pose) for pose in POSES]
    if capture is not None:
        hook.remove()
    inf.use_cuda_graph = True  # what chatbot_api uses
    times = []
    for i in range(60):
        start = time.perf_counter()
        inf.render_chatbot_expression(**POSES[i % len(POSES)])
        times.append((time.perf_counter() - start) * 1000)
    return frames, float(np.median(times[10:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="face image used for the check, e.g. your character's")
    parser.add_argument("--crop-factor", type=float, default=2.0)
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--engine-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "engine_mixed"))
    parser.add_argument("--diff-limit", type=float, default=1.0,
                        help="reject the engines if the mean picture difference exceeds this (0-255 scale)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to build the engines.")
    if not Path(args.image).is_file():
        raise SystemExit(f"Image not found: {args.image}")

    captured: list[torch.Tensor] = []
    reference, torch_ms = render(args.image, args.crop_factor, capture=captured)
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="liveportrait_trt_") as tmp:
        onnx_dir, build_dir = Path(tmp) / "onnx", Path(tmp) / "engine"
        onnx_dir.mkdir()
        build_dir.mkdir()
        tools = Path(__file__).resolve().parent
        subprocess.run([sys.executable, str(tools / "export_liveportrait_onnx.py"),
                        "--model-dir", args.model_dir, "--out-dir", str(onnx_dir)], check=True)
        for name, fp16 in FP16.items():
            build_engine(onnx_dir / f"{name}.onnx", build_dir / f"{name}.engine", fp16=fp16)
        inputs = Path(tmp) / "hourglass_inputs.pt"
        torch.save(torch.stack(captured), inputs)
        subprocess.run([sys.executable, str(tools / "build_dense_motion_core_trt.py"),
                        "--model-dir", args.model_dir, "--engine-dir", str(build_dir),
                        "--onnx-dir", str(onnx_dir), "--verify-inputs", str(inputs),
                        # A few voxels (0.001%) reach 0.02-0.05 and move the picture by 5/255 at
                        # most; a really broken mask shows 0.2+. The picture check below decides.
                        "--mask-diff-limit", "0.1"], check=True)

        frames, trt_ms = render(args.image, args.crop_factor, engine_dir=build_dir)
        diffs = [np.abs(a.astype(int) - b.astype(int)) for a, b in zip(reference, frames)]
        mean_diff = max(float(d.mean()) for d in diffs)
        print(f"picture check: mean |diff| = {mean_diff:.3f}, max |diff| = {max(int(d.max()) for d in diffs)}"
              "  (worst pose, 0-255 scale)")
        print(f"render p50: PyTorch {torch_ms:.1f}ms -> TensorRT {trt_ms:.1f}ms")
        if mean_diff > args.diff_limit:
            raise SystemExit(f"mean diff {mean_diff:.3f} > limit {args.diff_limit}; engines were not installed.")

        engine_dir = Path(args.engine_dir)
        engine_dir.mkdir(parents=True, exist_ok=True)
        for path in build_dir.glob("*.engine"):
            shutil.copy2(path, engine_dir / path.name)
    print("OK: engines written and verified:", engine_dir)


if __name__ == "__main__":
    main()
