# LivePortrait ONNX / TensorRT Conversion

This folder contains the current no-C++ conversion output for Face-react.

## Commands

Export ONNX:

```powershell
.\.venv\Scripts\python.exe tools\export_liveportrait_onnx.py --device cuda --opset 20
```

Build TensorRT FP32 engines:

```powershell
.\.venv\Scripts\python.exe tools\build_tensorrt_engines.py --engine-dir tools\onnx_tensorrt\engine_fp32 --summary tools\onnx_tensorrt\tensorrt_build_summary_fp32.json --continue-on-error
```

Build TensorRT FP16 engines:

```powershell
.\.venv\Scripts\python.exe tools\build_tensorrt_engines.py --engine-dir tools\onnx_tensorrt\engine --summary tools\onnx_tensorrt\tensorrt_build_summary.json --fp16 --continue-on-error
```

## Current Result

ONNX export succeeded for all five LivePortrait submodels:

- `appearance_feature_extractor.onnx`
- `motion_extractor.onnx`
- `warping_module.onnx`
- `spade_generator.onnx`
- `stitching_retargeting_module.onnx`

TensorRT engine build succeeded for four models:

- `appearance_feature_extractor.engine`
- `motion_extractor.engine`
- `spade_generator.engine`
- `stitching_retargeting_module.engine`

TensorRT engine build failed for:

- `warping_module.engine`

Reason: TensorRT rejected the 5D `GridSample` operation used in the LivePortrait warping module. TensorRT's parser error requires `GridSample` input dimensions to be 4D. This is the model's core 3D feature warp step, so using TensorRT for this module without a plugin or model rewrite is not currently available in this no-C++ path.

## Practical Next Step

The safe next optimization path is a hybrid runtime:

- Keep `warping_module` in PyTorch.
- Use TensorRT engines for appearance, motion, spade generator, and stitching.
- Benchmark the hybrid path against the current pure PyTorch path before switching production.

## Accuracy Note

The FP16 TensorRT `motion_extractor.engine` produced NaN values for some inputs and caused unstable face motion and contour distortion. The runtime should use `engine_mixed`, which keeps only the motion engine in FP32.

## Production Hybrid

The production hybrid engine folder is:

`tools\onnx_tensorrt\engine_mixed`

It uses:

- FP16 appearance engine
- FP32 motion engine
- FP16 spade engine
- FP16 stitching engine
- PyTorch warping module

This avoids the FP16 motion instability while keeping most of the speedup.

## Dense-Motion Hourglass Engine (2026-07-13)

The warping module's cost was profiled as: hourglass ~9.4ms, mask conv3d(k=7)
+softmax ~6.4ms, occlusion ~0.7ms, while the 5D GridSample that blocks the
full-module conversion costs only ~0.03ms. So the hourglass alone (no
GridSample inside) is exported and built separately:

```powershell
.\.venv\Scripts\python.exe tools\build_dense_motion_core_trt.py --verify-inputs <captured.pt>
```

Findings:

- FP16 hourglass+mask in one engine: 1.6x faster but the softmax mask breaks
  (max diff 0.22 on captured real inputs) - same failure family as the FP16
  motion engine. FP32 is accurate but slower than PyTorch (29.5ms vs 16.5ms).
- FP16 hourglass alone is numerically sound: downstream fp32 mask differs by
  only 0.018. TensorRT hourglass runs ~3.0ms vs PyTorch autocast ~9.3ms (3.1x).
- Runtime: `engine_mixed\dense_motion_hourglass.engine` is optional; when
  present, chatbot_api attaches it as `DenseMotionNetwork.trt_core`
  (mask/softmax/occlusion stay in PyTorch). Disable with `DENSE_MOTION_TRT=0`
  or by removing the engine file.

## FP8 Test

The experimental FP8 build output is:

`tools\onnx_tensorrt\engine_fp8_test`

Command:

```powershell
.\.venv\Scripts\python.exe tools\build_tensorrt_engines.py --engine-dir tools\onnx_tensorrt\engine_fp8_test --summary tools\onnx_tensorrt\tensorrt_build_summary_fp8_test.json --fp8 --continue-on-error
```

Result:

- TensorRT built engines for appearance, motion, spade, and stitching.
- Warping still failed because of 5D `GridSample`.
- Output quality was close to PyTorch in the fixed test frame, but runtime performance was worse than `engine_mixed`.

Measured API `/perf` comparison:

- `engine_mixed`: avg total `33.27ms`, estimated `30.06fps`
- `engine_fp8_test`: avg total `81.57ms`, estimated `12.26fps`

Conclusion: keep production on `engine_mixed`. Do not use `engine_fp8_test` for production unless a calibrated explicit FP8/Quantize-Dequantize model is created and benchmarked again.
