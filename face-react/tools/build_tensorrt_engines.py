import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", default=str(Path("tools") / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--engine-dir", default=str(Path("tools") / "onnx_tensorrt" / "engine"))
    parser.add_argument("--summary", default=str(Path("tools") / "onnx_tensorrt" / "tensorrt_build_summary.json"))
    parser.add_argument("--workspace-gb", type=float, default=4.0)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--fp8", action="store_true", default=False)
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    try:
        import tensorrt as trt
    except Exception as exc:
        raise SystemExit(
            "TensorRT Python package is not available. Install TensorRT first, then rerun this script."
        ) from exc

    onnx_dir = Path(args.onnx_dir)
    engine_dir = Path(args.engine_dir)
    engine_dir.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    summary = []

    for onnx_path in sorted(onnx_dir.glob("*.onnx")):
        engine_path = engine_dir / f"{onnx_path.stem}.engine"
        print(f"Building TensorRT engine: {onnx_path} -> {engine_path}")
        network = builder.create_network(flag)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_path.read_bytes()):
            errors = []
            for idx in range(parser.num_errors):
                error = str(parser.get_error(idx))
                errors.append(error)
                print(error)
            summary.append({"onnx": str(onnx_path), "engine": str(engine_path), "ok": False, "errors": errors})
            if args.continue_on_error:
                continue
            raise SystemExit(f"Failed to parse ONNX: {onnx_path}")

        config = builder.create_builder_config()
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1024 ** 3)))
        else:
            config.max_workspace_size = int(args.workspace_gb * (1024 ** 3))

        if args.fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if args.fp8:
            if hasattr(trt.BuilderFlag, "FP8"):
                config.set_flag(trt.BuilderFlag.FP8)
            else:
                summary.append({
                    "onnx": str(onnx_path),
                    "engine": str(engine_path),
                    "ok": False,
                    "errors": ["This TensorRT build does not expose BuilderFlag.FP8."],
                })
                if args.continue_on_error:
                    continue
                raise SystemExit("This TensorRT build does not expose BuilderFlag.FP8.")

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            summary.append({
                "onnx": str(onnx_path),
                "engine": str(engine_path),
                "ok": False,
                "errors": ["TensorRT build_serialized_network returned None."],
            })
            if args.continue_on_error:
                continue
            raise SystemExit(f"TensorRT failed to build engine: {onnx_path}")
        engine_path.write_bytes(bytes(serialized))
        print(f"Built {engine_path}")
        summary.append({"onnx": str(onnx_path), "engine": str(engine_path), "ok": True, "errors": []})

    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote TensorRT build summary: {args.summary}")


if __name__ == "__main__":
    main()
