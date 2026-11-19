from pathlib import Path

import torch


class TensorRTEngineRunner:
    def __init__(self, engine_path: str | Path):
        try:
            import tensorrt as trt
        except Exception as exc:
            raise RuntimeError("TensorRT Python package is not available.") from exc

        self.trt = trt
        self.engine_path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.input_names = []
        self.output_names = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    @staticmethod
    def _torch_dtype(trt_dtype):
        import tensorrt as trt

        if trt_dtype == trt.float32:
            return torch.float32
        if trt_dtype == trt.float16:
            return torch.float16
        if trt_dtype == trt.int32:
            return torch.int32
        if trt_dtype == trt.int8:
            return torch.int8
        raise RuntimeError(f"Unsupported TensorRT dtype: {trt_dtype}")

    def __call__(self, *inputs: torch.Tensor) -> list[torch.Tensor]:
        if len(inputs) != len(self.input_names):
            raise RuntimeError(f"{self.engine_path.name} expected {len(self.input_names)} inputs, got {len(inputs)}")

        bound_inputs = []
        for name, tensor in zip(self.input_names, inputs):
            expected_dtype = self._torch_dtype(self.engine.get_tensor_dtype(name))
            if not tensor.is_cuda:
                tensor = tensor.cuda()
            if tensor.dtype != expected_dtype:
                tensor = tensor.to(expected_dtype)
            tensor = tensor.contiguous()
            self.context.set_input_shape(name, tuple(tensor.shape))
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
            bound_inputs.append(tensor)

        outputs = []
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self._torch_dtype(self.engine.get_tensor_dtype(name))
            output = torch.empty(shape, device="cuda", dtype=dtype)
            self.context.set_tensor_address(name, int(output.data_ptr()))
            outputs.append(output)

        stream = torch.cuda.current_stream().cuda_stream
        ok = self.context.execute_async_v3(stream_handle=stream)
        if not ok:
            raise RuntimeError(f"TensorRT execution failed: {self.engine_path}")
        return outputs


class LivePortraitTensorRTHybrid:
    REQUIRED_ENGINES = {
        "appearance": "appearance_feature_extractor.engine",
        "motion": "motion_extractor.engine",
        "spade": "spade_generator.engine",
        "stitching": "stitching_retargeting_module.engine",
    }
    # dense_motion の hourglass 部のみ (grid_sample 非含有・fp16 数値健全)。
    # mask conv は TRT fp16 で破綻するため PyTorch 側に残す。
    # tools/build_dense_motion_core_trt.py で生成。無ければ PyTorch 経路のまま。
    OPTIONAL_DENSE_MOTION_CORE = "dense_motion_hourglass.engine"

    def __init__(self, engine_dir: str | Path):
        self.engine_dir = Path(engine_dir)
        missing = [name for name in self.REQUIRED_ENGINES.values() if not (self.engine_dir / name).exists()]
        if missing:
            raise FileNotFoundError(f"Missing TensorRT engine files in {self.engine_dir}: {missing}")
        self.appearance = TensorRTEngineRunner(self.engine_dir / self.REQUIRED_ENGINES["appearance"])
        self.motion = TensorRTEngineRunner(self.engine_dir / self.REQUIRED_ENGINES["motion"])
        self.spade = TensorRTEngineRunner(self.engine_dir / self.REQUIRED_ENGINES["spade"])
        self.stitching = TensorRTEngineRunner(self.engine_dir / self.REQUIRED_ENGINES["stitching"])
        dense_motion_core_path = self.engine_dir / self.OPTIONAL_DENSE_MOTION_CORE
        self.dense_motion_core = (
            TensorRTEngineRunner(dense_motion_core_path) if dense_motion_core_path.exists() else None
        )
