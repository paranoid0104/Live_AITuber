# -*- coding: utf-8 -*-
"""Export + build a TensorRT engine for RealESRGAN (realesr-general-x4v3).

Why this exact shape (RTX 5070, measured):
- The face restoration path feeds RealESRGAN with the spade generator output,
  which is always 1x3x512x512 (models.yaml spade upscale: 2, 256 -> 512) and
  does not depend on crop_factor. So a fixed 512 engine is enough; anything
  else falls back to PyTorch in real_esrgan_inferencer.restore_tensor().
- The model upscales x4, but the picture is shown at 1024. reduce_upscale(2) folds
  the 2048 -> 1024 shrink into the last conv, so the 2048 picture is never made.

The engine covers the bare network:

    input  (1, 3, 512, 512)   float32, 0..1, RGB
    output (1, 3, 1024, 1024) float32, 0..1, RGB

Engines are built and compared on this GPU: fp16, and INT8 for the middle layers (RTX
tensor cores run INT8 convolutions faster). INT8 is kept only if its picture is within
PSNR_LIMIT of the original model and it is faster; otherwise fp16 is kept.
RTX 3060: fp16 37.2ms, INT8 17.8ms, 44dB on faces that were not used for calibration.
INT8 is built INT8_TRIES times because TensorRT does not always pick the same kernels:
some builds return fp32 from every INT8 conv and take 31ms instead of 18ms.

Usage (run inside face-react, .venv python, with the stack stopped):
    .venv\\Scripts\\python.exe tools\\build_realesrgan_trt.py --verify-image ..\\characters\\sample\\face.png

--verify-image is a real face: it calibrates INT8 and checks both engines. Without it only
fp16 is built (random noise says nothing about the range of real pictures).
"""
import argparse
import contextlib
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.image_restoration.real_esrgan.wrapper.srvgg_net_compact import SRVGGNetCompact  # noqa: E402

ENGINE_NAME = "realesrgan_x4v3_512_to_1024.engine"
MODEL_NAME = "realesr-general-x4v3.pth"
INPUT_SIZE = 512
PSNR_LIMIT = 40.0  # dB, INT8 against the original model
INT8_TRIES = 3
FP16_EDGE_LAYERS = 4  # first and last convs stay fp16: INT8 errors there are the most visible
# No default verify image: pass --verify-image with a real portrait frame.
DEFAULT_VERIFY_IMAGE = None


def load_network(model_dir: Path, device: str):
    model_path = model_dir / "RealESRGAN" / MODEL_NAME
    if not model_path.exists():
        raise SystemExit(f"RealESRGAN weights not found: {model_path}")
    net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32,
                          upscale=4, act_type="prelu")
    loadnet = torch.load(model_path, map_location="cpu")
    keyname = "params" if "params" in loadnet else "params_ema"
    net.load_state_dict(loadnet[keyname], strict=True)
    return net.eval().to(device).float()


def build_engine(onnx_path: Path, engine_path: Path, fp16: bool, workspace_gb: float = 4.0):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        raise SystemExit(f"Failed to parse ONNX: {onnx_path}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024 ** 3)))
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("TensorRT build_serialized_network returned None")
    engine_path.write_bytes(bytes(serialized))
    print(f"Built {engine_path}")


def make_samples(device: str, verify_image: Path | None, n_random: int = 4):
    """Real avatar crops first; random noise only when no image is available."""
    if verify_image is not None and verify_image.exists():
        bgr = cv2.imread(str(verify_image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"Failed to read verify image: {verify_image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        side = min(h, w)
        # centre crop then resize: closest thing to what the face path produces
        top, left = (h - side) // 2, (w - side) // 2
        crop = rgb[top:top + side, left:left + side]
        crop = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(crop).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255.)
        print(f"verifying against a real avatar frame: {verify_image}")
        return [x]
    print("verify image not found; falling back to random noise (harsher than real inputs)")
    torch.manual_seed(1234)
    return [torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE, device=device) for _ in range(n_random)]


def best_scale(values: torch.Tensor) -> float:
    """INT8 step with the least 4th-power error (between clipping the peaks and coarse steps)."""
    peak = values.abs().max().item()
    errors = {}
    for ratio in np.linspace(0.15, 1, 60):
        step = float(peak * ratio / 127)
        errors[step] = ((values / step).round().clamp(-128, 127) * step - values).pow(4).mean().item()
    return min(errors, key=errors.get)


@contextlib.contextmanager
def quantized(net, image: torch.Tensor):
    """Inside the block the middle convs of net fake-quantize, so the ONNX export carries INT8 scales."""
    convs = [m for m in net.body if isinstance(m, torch.nn.Conv2d)][FP16_EDGE_LAYERS:-FP16_EDGE_LAYERS]
    seen = {conv: [] for conv in convs}
    hooks = [c.register_forward_pre_hook(lambda m, a: seen[m].append(a[0].flatten()[::11].clone())) for c in convs]
    with torch.inference_mode():
        # Mirrored, darker, brighter and inverted: the engine is also used for later avatars.
        for x in (image, image.flip(3), image * 0.6, (image * 1.4).clamp(0, 1), 1 - image):
            net(x)
    for hook in hooks:
        hook.remove()

    def make_forward(conv):
        step = best_scale(torch.cat(seen[conv]))
        w_step = conv.weight.detach().abs().amax((1, 2, 3)) / 127
        zero = torch.zeros(len(w_step), dtype=torch.int32, device=w_step.device)
        return lambda x: F.conv2d(
            torch.fake_quantize_per_tensor_affine(x, step, 0, -128, 127),
            torch.fake_quantize_per_channel_affine(conv.weight, w_step, zero, 0, -128, 127),
            conv.bias, padding=conv.padding)

    for conv in convs:
        conv.forward = make_forward(conv)
    try:
        yield
    finally:
        for conv in convs:
            del conv.forward


def export_onnx(net, x, onnx_path: Path, opset: int):
    print(f"Exporting {onnx_path}")
    with torch.no_grad():
        torch.onnx.export(
            net, (x,), str(onnx_path),
            input_names=["input"], output_names=["output"],
            # folding would bake the INT8 weights back into float
            opset_version=opset, do_constant_folding=False, dynamo=False,
        )


def verify_and_bench(original, engine_path: Path, samples):
    """(PSNR in dB, max uint8 difference, p50 ms) against the original x4 model shrunk to 1024."""
    from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner

    runner = TensorRTEngineRunner(engine_path)
    squared, max_diff = [], 0.0
    for x in samples:
        with torch.inference_mode():
            ref = F.avg_pool2d(original(x), 2).clamp(0, 1) * 255
            diff = (ref - runner(x)[0].float().clamp(0, 1) * 255).abs()
        squared.append(diff.pow(2).mean().item())
        max_diff = max(max_diff, diff.max().item())
    psnr = 10 * math.log10(255 ** 2 / max(max(squared), 1e-12))
    times = []
    for _ in range(50):
        torch.cuda.synchronize()
        start = time.perf_counter()
        runner(samples[0])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return psnr, max_diff, sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--engine-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "engine_mixed"))
    parser.add_argument("--onnx-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--fp32", action="store_true", help="build fp32 only")
    parser.add_argument("--fp16", action="store_true", help="build fp16 only (no INT8)")
    parser.add_argument("--diff-limit", type=float, default=4.0,
                        help="reject the fp16/fp32 engine if the output error exceeds this (0-255 scale)")
    parser.add_argument("--verify-image", default=DEFAULT_VERIFY_IMAGE,
                        help="real avatar image to verify against")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to build the engine.")
    device = "cuda:0"
    onnx_dir = Path(args.onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    engine_dir = Path(args.engine_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)

    original = load_network(Path(args.model_dir), device)
    net = load_network(Path(args.model_dir), "cpu").reduce_upscale(2).to(device).eval()

    verify_image = Path(args.verify_image) if args.verify_image else None
    if verify_image is not None and not verify_image.is_file():
        raise SystemExit(f"Image not found: {verify_image}")
    samples = make_samples(device, verify_image)
    engine_path = engine_dir / ENGINE_NAME
    name = "fp32" if args.fp32 else "fp16"
    results = {}
    with tempfile.TemporaryDirectory(prefix="realesrgan_trt_") as tmp:
        def build(kind: str, fp16: bool):
            onnx_path, path = onnx_dir / f"{Path(ENGINE_NAME).stem}_{kind}.onnx", Path(tmp) / f"{kind}.engine"
            export_onnx(net, samples[0], onnx_path, args.opset)
            build_engine(onnx_path, path, fp16=fp16)
            psnr, max_diff, ms = results[kind] = verify_and_bench(original, path, samples)
            print(f"{kind}: {ms:.2f}ms, PSNR {psnr:.1f}dB, max |diff| {max_diff:.1f} (0-255 scale)")
            return path

        chosen = build(name, fp16=not args.fp32)
        if results[name][1] > args.diff_limit:
            raise SystemExit(f"output diff {results[name][1]:.2f} > limit {args.diff_limit}; engine was not installed."
                             " Retry with --fp32.")
        if verify_image is not None and not (args.fp16 or args.fp32):
            for i in range(1, INT8_TRIES + 1):
                kind = f"int8_{i}"
                with quantized(net, samples[0]):
                    path = build(kind, fp16=True)
                if results[kind][0] >= PSNR_LIMIT and results[kind][2] < results[name][2]:
                    name, chosen = kind, path
        shutil.copy2(chosen, engine_path)
    print(f"OK: {name} engine written and verified: {engine_path}")


if __name__ == "__main__":
    main()
