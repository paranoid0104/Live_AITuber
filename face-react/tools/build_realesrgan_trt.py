# -*- coding: utf-8 -*-
"""Export + build a TensorRT engine for RealESRGAN (realesr-general-x4v3).

Why this exact shape (2026-08-18, RTX 5070, measured):
- The face restoration path feeds RealESRGAN with the spade generator output,
  which is always 1x3x512x512 (models.yaml spade upscale: 2, 256 -> 512) and
  does not depend on crop_factor. So a fixed 512 engine is enough; anything
  else falls back to PyTorch in real_esrgan_inferencer.restore_tensor().
- The old CPU path cost 99.6ms per call, and only 28.5ms of that was the net:
  66.6ms went into pulling the 2048x2048 fp32 output to the CPU and shrinking
  it back to 512 with cv2 LANCZOS4 (the pipeline runs at scale=1, so 15/16 of
  the upscaled pixels are thrown away). GPU-side avg_pool2d(4) removes it.
- Net alone: 28.5ms fp32-contig / 19.4ms channels_last / 8.2ms this engine.

The engine covers the bare network:

    input  (1, 3, 512, 512)   float32, 0..1, RGB
    output (1, 3, 2048, 2048) float32, 0..1, RGB

Downscaling to 512 stays outside the engine (one avg_pool2d, ~0.1ms), so the
same engine can serve other output scales later.

Usage (run inside Face-react, .venv python):
    .venv\\Scripts\\python.exe tools\\build_realesrgan_trt.py
        [--model-dir models] [--engine-dir tools\\onnx_tensorrt\\engine_mixed]
        [--verify-image path.png]  # a real avatar frame; random noise is a
                                   # harsher distribution than real inputs and
                                   # rejects fp16 unfairly

Verifies the end metric (the uint8 512x512 that the pipeline actually consumes)
and refuses to keep the engine if the error is large.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.image_restoration.real_esrgan.wrapper.srvgg_net_compact import SRVGGNetCompact  # noqa: E402

ENGINE_NAME = "realesrgan_x4v3_512.engine"
ONNX_NAME = "realesrgan_x4v3_512.onnx"
MODEL_NAME = "realesr-general-x4v3.pth"
INPUT_SIZE = 512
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


def verify_and_bench(net, engine_path: Path, device: str, samples):
    from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner

    runner = TensorRTEngineRunner(engine_path)

    def to_u8(out):
        """The end metric: what parse_output actually hands to the pipeline."""
        return F.avg_pool2d(out, 4).clamp_(0, 1).mul_(255).byte().float()

    max_u8_diff = 0.0
    mean_u8_diff = 0.0
    for x in samples:
        with torch.inference_mode():
            ref = to_u8(net(x))
            trt_out = to_u8(runner(x)[0].float())
        diff = (ref - trt_out).abs()
        max_u8_diff = max(max_u8_diff, diff.max().item())
        mean_u8_diff = max(mean_u8_diff, diff.mean().item())
    print(f"verify (uint8 512 output): max |diff| = {max_u8_diff:.2f},"
          f" mean |diff| = {mean_u8_diff:.4f}  (0-255 scale)")

    def bench(fn, n=50):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(n):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2], times[0]

    x = samples[0]
    net_half = net.half().to(memory_format=torch.channels_last)
    x_half = x.half().contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        p50, tmin = bench(lambda: net_half(x_half))
        print(f"pytorch fp16 channels_last : p50={p50:.2f}ms min={tmin:.2f}ms")
        p50, tmin = bench(lambda: runner(x))
        print(f"tensorrt fp16              : p50={p50:.2f}ms min={tmin:.2f}ms")
    net.float().to(memory_format=torch.contiguous_format)
    return max_u8_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--engine-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "engine_mixed"))
    parser.add_argument("--onnx-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--fp32", action="store_true", help="build fp32 instead of fp16")
    parser.add_argument("--diff-limit", type=float, default=4.0,
                        help="reject the engine if the uint8 output error exceeds this (0-255 scale)")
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

    net = load_network(Path(args.model_dir), device)

    onnx_path = onnx_dir / ONNX_NAME
    x = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    print(f"Exporting {onnx_path}")
    with torch.inference_mode():
        torch.onnx.export(
            net, (x,), str(onnx_path),
            input_names=["input"], output_names=["output"],
            opset_version=args.opset, do_constant_folding=True, dynamo=False,
        )

    engine_path = engine_dir / ENGINE_NAME
    start = time.perf_counter()
    build_engine(onnx_path, engine_path, fp16=not args.fp32)
    print(f"engine build took {time.perf_counter() - start:.0f}s")

    verify_image = Path(args.verify_image) if args.verify_image else None
    samples = make_samples(device, verify_image)
    diff = verify_and_bench(net, engine_path, device, samples)
    if diff > args.diff_limit:
        engine_path.unlink()
        raise SystemExit(
            f"output diff {diff:.2f} > limit {args.diff_limit}; engine removed."
            " Retry with --fp32."
        )
    print("OK: engine written and verified:", engine_path)


if __name__ == "__main__":
    main()
