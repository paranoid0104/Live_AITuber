# -*- coding: utf-8 -*-
"""Export + build a TensorRT engine for the dense-motion hourglass.

Why this exact split (2026-07-13, RTX 5070, measured):
- The full warping_module can't go to TensorRT: its 5D GridSample ops are
  rejected by the ONNX parser (tools/onnx_tensorrt/README.md). But the
  grid_sample itself costs ~0.03ms - nearly all warping time is dense_motion.
- dense_motion splits as hourglass ~9.4ms / mask conv3d(k=7)+softmax ~6.4ms /
  occlusion ~0.7ms (autocast fp16, contended p50).
- TRT fp16 for hourglass+mask together is 1.6x faster BUT numerically breaks
  the softmax mask (max diff 0.42 random / 0.22 on captured real inputs;
  occlusion stays fine, so the broken part is TRT's fp16 mask conv). TRT fp32
  is accurate but slower than PyTorch (29.5ms vs 16.5ms).
- PyTorch autocast's cudnn fp16 mask conv is production-known-good, and the
  fp16 hourglass alone is numerically sound: computing the fp32 mask from a
  fp16-hourglass prediction differs from the full-fp32 path by only 0.004.

So the engine covers ONLY the hourglass:

    input      (1, (num_kp+1)*(compress+1)=110, 16, 64, 64)
    prediction (1, hourglass.out_filters, 16, 64, 64)

mask/softmax/occlusion stay in PyTorch (DenseMotionNetwork.forward uses the
engine when chatbot_api attaches it as `trt_core`; see tensorrt_hybrid.py).

Usage (run inside Face-react, .venv python):
    .venv\Scripts\python.exe tools\build_dense_motion_core_trt.py
        [--model-dir models] [--engine-dir tools\onnx_tensorrt\engine_mixed]
        [--verify-inputs captured.pt]  # real core inputs; random N(0,1) is
                                       # far harsher than the real distribution
                                       # (std ~0.03) and rejects fp16 unfairly

Verifies the end metric (fp32 mask computed from the TRT prediction vs the
fp32 reference) and refuses to keep the engine if the error is large.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.live_portrait.warping_network import WarpingNetwork  # noqa: E402
from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer  # noqa: E402

ENGINE_NAME = "dense_motion_hourglass.engine"


class HourglassOnly(torch.nn.Module):
    def __init__(self, dense_motion_network):
        super().__init__()
        self.hourglass = dense_motion_network.hourglass

    def forward(self, core_input):
        return self.hourglass(core_input)


def load_network(model_dir: Path, device: str):
    with (REPO_ROOT / "modules" / "config" / "models.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["model_params"]
    warping_params = cfg["warping_module_params"]
    warping = WarpingNetwork(**warping_params).to(device).eval()
    warping = LivePortraitInferencer.load_safe_tensor(
        warping, str(model_dir / "warping_module.safetensors")
    ).eval()
    in_ch = (warping_params["num_kp"] + 1) * (warping_params["dense_motion_params"]["compress"] + 1)
    return warping.dense_motion_network, in_ch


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


def verify_and_bench(dm, engine_path: Path, device: str, in_ch: int,
                     n_inputs: int = 8, verify_inputs: Path | None = None):
    from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner

    runner = TensorRTEngineRunner(engine_path)
    torch.manual_seed(1234)
    if verify_inputs is not None:
        samples = [t.unsqueeze(0).to(device) for t in torch.load(verify_inputs)]
        print(f"verifying against {len(samples)} captured real inputs: {verify_inputs}")
    else:
        samples = [torch.randn(1, in_ch, 16, 64, 64, device=device) for _ in range(n_inputs)]

    max_mask_diff = 0.0
    max_occ_diff = 0.0
    for x in samples:
        with torch.inference_mode():
            ref_pred = dm.hourglass(x.float())
            trt_pred = runner(x)[0].float()
            # end metric: what the fp32 downstream actually consumes
            ref_mask = torch.softmax(dm.mask(ref_pred), dim=1)
            trt_mask = torch.softmax(dm.mask(trt_pred), dim=1)
            bs, _, d, h, w = ref_pred.shape
            ref_occ = torch.sigmoid(dm.occlusion(ref_pred.reshape(bs, -1, h, w)))
            trt_occ = torch.sigmoid(dm.occlusion(trt_pred.reshape(bs, -1, h, w)))
        max_mask_diff = max(max_mask_diff, (ref_mask - trt_mask).abs().max().item())
        max_occ_diff = max(max_occ_diff, (ref_occ - trt_occ).abs().max().item())
    print(f"verify (downstream fp32): max |mask diff| = {max_mask_diff:.5f},"
          f" max |occlusion diff| = {max_occ_diff:.5f}")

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
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", enabled=True):
            p50, tmin = bench(lambda: dm.hourglass(x))
            print(f"pytorch hourglass (autocast fp16): p50={p50:.2f}ms min={tmin:.2f}ms")
        p50, tmin = bench(lambda: runner(x))
        print(f"tensorrt hourglass               : p50={p50:.2f}ms min={tmin:.2f}ms")
    return max_mask_diff, max_occ_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--engine-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "engine_mixed"))
    parser.add_argument("--onnx-dir", default=str(REPO_ROOT / "tools" / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--fp32", action="store_true", help="build fp32 instead of fp16")
    parser.add_argument("--mask-diff-limit", type=float, default=0.02,
                        help="reject the engine if the downstream fp32 mask error exceeds this")
    parser.add_argument("--verify-inputs", default=None,
                        help=".pt file of captured real core inputs (stacked, NxCxDxHxW)")
    args = parser.parse_args()

    device = "cuda:0"
    model_dir = Path(args.model_dir)
    onnx_dir = Path(args.onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    engine_dir = Path(args.engine_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)

    dm, in_ch = load_network(model_dir, device)
    core = HourglassOnly(dm).to(device).eval()

    onnx_path = onnx_dir / "dense_motion_hourglass.onnx"
    x = torch.randn(1, in_ch, 16, 64, 64, device=device)
    print(f"Exporting {onnx_path}")
    with torch.inference_mode():
        torch.onnx.export(
            core, (x,), str(onnx_path),
            input_names=["core_input"], output_names=["prediction"],
            opset_version=args.opset, do_constant_folding=True, dynamo=False,
        )

    engine_path = engine_dir / ENGINE_NAME
    start = time.perf_counter()
    build_engine(onnx_path, engine_path, fp16=not args.fp32)
    print(f"engine build took {time.perf_counter() - start:.0f}s")

    mask_diff, _occ_diff = verify_and_bench(
        dm, engine_path, device, in_ch,
        verify_inputs=Path(args.verify_inputs) if args.verify_inputs else None,
    )
    if mask_diff > args.mask_diff_limit:
        engine_path.unlink()
        raise SystemExit(
            f"mask diff {mask_diff:.5f} > limit {args.mask_diff_limit}; engine removed."
            " Retry with --fp32."
        )
    print("OK: engine written and verified:", engine_path)


if __name__ == "__main__":
    main()
