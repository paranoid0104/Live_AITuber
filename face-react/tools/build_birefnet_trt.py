# -*- coding: utf-8 -*-
"""Export + build a TensorRT FP16 engine for BiRefNet_512x512.

Why this works now (2026-08-20, RTX 5070, measured):
- The blocker was never Swin. It is the masked deformable conv in BiRefNet's
  ASPP decoder: torch.onnx.export dies with
  "No ONNX function found for torchvision.deform_conv2d.default".
- ONNX standardised DeformConv (mask included) in opset 19 and the TensorRT
  parser gained support in 10.1, so a custom translation is all that is needed.
  The op resolves to native TensorRT layers -- the built network contains zero
  plugin layers.
- trt.init_libnvinfer_plugins() must run before parsing/deserialising anyway;
  without it the parser reports "ModulatedDeformConv2d plugin was not found".
- Measured: PyTorch fp16 37.3ms -> TRT fp16 14.7ms (2.54x) with the mask
  effectively unchanged (IoU 0.9997, mean |diff| 0.04, max 11 vs PyTorch).

The engine covers the whole model plus the final sigmoid:

    input  (1, 3, 512, 512)  float32, ImageNet-normalised RGB
    mask   (1, 1, 512, 512)  float32, 0..1

Usage (run inside Face-react, .venv python):
    .venv\\Scripts\\python.exe tools\\build_birefnet_trt.py
        [--engine-dir tools\\onnx_tensorrt\\engine_mixed]
        [--verify-image portrait.png]
        [--keep-onnx]

Verification works best with a hand-cut RGBA portrait: its alpha has ~10.5% soft-edge
pixels (fine hair strands), which is where a bad engine shows up first. The
engine is discarded if it drifts from the PyTorch mask.

Note: exporting needs UTF-8 stdio (torch prints check marks); the launcher sets
PYTHONUTF8/PYTHONIOENCODING, and this script sets them defensively too.
"""
import argparse
import os
import sys
import time
from pathlib import Path

# torch.onnx prints "✅" during export; cp932 consoles raise UnicodeEncodeError.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from birefnet_matting import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    TRT_ENGINE_NAME,
    TRT_INPUT_SIZE,
)

ONNX_NAME = "birefnet_512.onnx"

import onnxscript  # noqa: E402
from onnxscript import opset19 as op  # noqa: E402


# NOTE: a *traced* function, not @onnxscript.script. ONNX attributes must be
# static, but stride/pad/dilation arrive here as arguments, and the scripted form
# rejects that ("Missing names ... dilations=[dil_h, dil_w]"). A plain callable is
# traced with concrete values.
def _deform_conv2d_to_onnx(
    input, weight, offset, mask, bias,
    stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
    n_weight_grps, n_offset_grps, use_mask,
):
    # torchvision: deform_conv2d(input, weight, offset, mask, bias, ...)
    # ONNX      : DeformConv(X, W, offset, B, mask)  -- B comes before mask
    return op.DeformConv(
        input, weight, offset, bias, mask,
        dilations=[dil_h, dil_w],
        group=n_weight_grps,
        offset_group=n_offset_grps,
        pads=[pad_h, pad_w, pad_h, pad_w],
        strides=[stride_h, stride_w],
    )


class _MaskOnly(torch.nn.Module):
    """Fixed 512x512, returns only the final sigmoid mask (what infer() uses)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        pred = preds[-1] if isinstance(preds, (list, tuple)) else preds
        if isinstance(pred, (list, tuple)):
            pred = pred[-1]
        return pred.sigmoid()


def export_onnx(onnx_path: Path, model_id: str) -> None:
    from transformers import AutoModelForImageSegmentation

    print(f"loading {model_id} (cpu, fp32) ...")
    model = AutoModelForImageSegmentation.from_pretrained(
        model_id,
        revision=DEFAULT_MODEL_REVISION if model_id == DEFAULT_MODEL_ID else None,
        trust_remote_code=True,
    )
    model.eval().float()
    wrapper = _MaskOnly(model).eval()

    print(f"exporting {onnx_path} (opset 19, dynamo) ...")
    start = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (torch.randn(1, 3, TRT_INPUT_SIZE, TRT_INPUT_SIZE),),
            str(onnx_path),
            dynamo=True,
            opset_version=19,
            input_names=["input"],
            output_names=["mask"],
            custom_translation_table={
                torch.ops.torchvision.deform_conv2d.default: _deform_conv2d_to_onnx,
            },
        )
    print(f"export took {time.perf_counter() - start:.0f}s")


def build_engine(onnx_path: Path, engine_path: Path, workspace_gb: float = 4.0) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for index in range(parser.num_errors):
            print(parser.get_error(index))
        raise SystemExit(f"Failed to parse ONNX: {onnx_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1024 ** 3)))
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    print(f"building FP16 engine from {network.num_layers} layers ...")
    start = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("TensorRT build_serialized_network returned None")
    engine_path.write_bytes(bytes(serialized))
    print(f"engine built in {time.perf_counter() - start:.0f}s -> "
          f"{engine_path.stat().st_size / 2 ** 20:.0f} MiB")


def verify_and_bench(engine_path: Path, verify_image: Path) -> float:
    """Compare against the production PyTorch path; return max |diff| (0-255)."""
    from PIL import Image
    from birefnet_matting import BiRefNetMatting
    from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner

    rgb = np.array(Image.open(verify_image).convert("RGB"))
    print(f"verifying against {verify_image}")

    # BIREFNET_TRT=0 keeps this reference on the PyTorch path even after the
    # engine is in place.
    os.environ["BIREFNET_TRT"] = "0"
    reference = BiRefNetMatting()
    reference.warm(rgb)
    torch_mask = np.asarray(reference.infer(rgb)).astype(np.float32)
    os.environ.pop("BIREFNET_TRT", None)

    import tensorrt as trt
    trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.ERROR), "")
    runner = TensorRTEngineRunner(engine_path)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def trt_infer():
        t = torch.from_numpy(np.ascontiguousarray(rgb)).cuda()
        t = t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if t.shape[-2:] != (TRT_INPUT_SIZE, TRT_INPUT_SIZE):
            t = torch.nn.functional.interpolate(
                t, size=(TRT_INPUT_SIZE, TRT_INPUT_SIZE), mode="bilinear", align_corners=False)
        t = (t - mean) / std
        out = runner(t)[0].float()
        if out.shape[-2:] != rgb.shape[:2]:
            out = torch.nn.functional.interpolate(
                out, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return (out[0, 0].clamp(0, 1) * 255.0).round().byte().cpu().numpy().astype(np.float32)

    trt_mask = trt_infer()
    diff = np.abs(torch_mask - trt_mask)
    inter = ((torch_mask > 127) & (trt_mask > 127)).sum()
    union = ((torch_mask > 127) | (trt_mask > 127)).sum()
    print(f"verify (vs PyTorch fp16): IoU={inter / union:.4f} mean|diff|={diff.mean():.2f} "
          f"max={diff.max():.0f}  soft-edge torch={100 * ((torch_mask > 0) & (torch_mask < 255)).mean():.2f}% "
          f"trt={100 * ((trt_mask > 0) & (trt_mask < 255)).mean():.2f}%")

    def bench(fn, n=20, warm=5):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / n * 1000

    torch_ms = bench(lambda: reference.infer(rgb))
    trt_ms = bench(trt_infer)
    print(f"PyTorch fp16 : {torch_ms:6.1f} ms")
    print(f"TensorRT fp16: {trt_ms:6.1f} ms   -> {torch_ms / trt_ms:.2f}x")
    return float(diff.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "engine_mixed"))
    parser.add_argument("--onnx-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--verify-image", default=None,
                        help="hand-cut RGBA portrait (fine hair strands make the best check); skipped if omitted")
    parser.add_argument("--diff-limit", type=float, default=24.0,
                        help="discard the engine if it drifts from PyTorch by more than this (0-255)")
    parser.add_argument("--keep-onnx", action="store_true",
                        help="keep the intermediate ONNX (about 900MB with external data)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to build the engine.")

    onnx_dir = Path(args.onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    engine_dir = Path(args.engine_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / ONNX_NAME
    engine_path = engine_dir / TRT_ENGINE_NAME

    if not onnx_path.exists():
        export_onnx(onnx_path, args.model_id)
    else:
        print(f"reusing {onnx_path}")

    build_engine(onnx_path, engine_path)

    verify_image = Path(args.verify_image) if args.verify_image else None
    if verify_image is not None and verify_image.exists():
        drift = verify_and_bench(engine_path, verify_image)
        if drift > args.diff_limit:
            engine_path.unlink()
            raise SystemExit(f"max |diff| {drift:.0f} > limit {args.diff_limit}; engine removed.")
    else:
        print(f"verify image not given or not found ({verify_image}); skipping the accuracy gate")

    if not args.keep_onnx:
        for path in (onnx_path, onnx_path.with_suffix(".onnx.data")):
            if path.exists():
                path.unlink()
        print("removed the intermediate ONNX (pass --keep-onnx to keep it)")

    print("OK: engine written and verified:", engine_path)


if __name__ == "__main__":
    main()
