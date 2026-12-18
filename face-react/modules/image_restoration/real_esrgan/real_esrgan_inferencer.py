import os.path
import gradio as gr
import torch
import torch.nn.functional as F
import cv2
from typing import Optional, Literal

from modules.utils.paths import *
from modules.utils.image_helper import save_image
from .model_downloader import download_resrgan_model, MODELS_REALESRGAN_URL, MODELS_REALESRGAN_SCALABILITY
from .wrapper.rrdb_net import RRDBNet
from .wrapper.real_esrganer import RealESRGANer
from .wrapper.srvgg_net_compact import SRVGGNetCompact


class RealESRGANInferencer:
    # restore_tensor() 用の TensorRT エンジン。tools/build_realesrgan_trt.py で生成する。
    # 無ければ PyTorch fp16 (channels_last) 経路にそのまま落ちる。
    TRT_ENGINE_NAME = "realesrgan_x4v3_512_to_1024.engine"
    # spade generator の出力は 256 -> 512 固定 (models.yaml upscale: 2) なので、
    # エンジンは 512 固定形状。他のサイズで呼ばれたら PyTorch 経路を使う。
    TRT_INPUT_SIZE = 512

    def __init__(self,
                 model_dir: str = MODELS_REAL_ESRGAN_DIR,
                 output_dir: str = OUTPUTS_DIR,
                 engine_dir: Optional[str] = None):
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.device = self.get_device()
        self.arc = None
        self.model = None
        self.face_enhancer = None
        # face モードの GPU 完結パス (restore_tensor) 用。CPU 経路の self.model とは別に持つ。
        self.engine_dir = engine_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "tools",
            "onnx_tensorrt",
            "engine_mixed",
        )
        self.trt_runner = None
        self.trt_unavailable = False
        self.tensor_nets = {}

        self.available_models = list(MODELS_REALESRGAN_URL.keys())
        self.default_model = self.available_models[0]
        self.model_config = {
            "model_name": self.default_model,
            "scale": 1,
            "half_precision": True
        }

    def load_model(self,
                   model_name: Optional[str] = None,
                   scale: Literal[1, 2, 4] = 1,
                   half_precision: bool = True,
                   progress: gr.Progress = gr.Progress()):
        if model_name is None:
            model_name = self.default_model
        model_config = {
            "model_name": model_name,
            "scale": scale,
            "half_precision": half_precision
        }
        if model_config == self.model_config and self.model is not None:
            return
        else:
            self.model_config = model_config

        model_path = os.path.join(self.model_dir, model_name)
        if not model_name.endswith(".pth"):
            model_path += ".pth"

        if not os.path.exists(model_path):
            progress(0, f"Downloading RealESRGAN model to : {model_path}")
            download_resrgan_model(model_path, MODELS_REALESRGAN_URL[model_name])

        name, ext = os.path.splitext(model_name)
        assert scale in MODELS_REALESRGAN_SCALABILITY[name]
        if name == 'RealESRGAN_x2':  # x4 RRDBNet model
            arc = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            netscale = 4
        else:  # x4 VGG-style model (S size) : "realesr-general-x4v3"
            arc = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
            netscale = 4

        self.model = RealESRGANer(
            scale=netscale,
            model_path=model_path,
            model=arc,
            half=half_precision,
            device=torch.device(self.get_device())
        )

    def restore_image(self,
                      img_path: str,
                      model_name: Optional[str] = None,
                      scale: int = 1,
                      half_precision: Optional[bool] = None,
                      overwrite: bool = True):
        model_name = self.default_model if model_name is None else model_name
        half_precision = True if half_precision is None and self.device == "cuda" else bool(half_precision)
        model_config = {
            "model_name": model_name,
            "scale": scale,
            "half_precision": half_precision
        }

        if self.model is None or self.model_config != model_config:
            self.load_model(
                model_name=model_name,
                scale=scale,
                half_precision=half_precision
            )

        try:
            with torch.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                output, img_mode = self.model.enhance(img_path, outscale=scale)
            if img_mode == "RGB":
                output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

            if overwrite:
                output_path = img_path
            else:
                output_path = get_auto_incremental_file_path(self.output_dir, extension="png")

            output_path = save_image(output, output_path=output_path)
            return output_path
        except Exception as e:
            raise

    def restore_array(self,
                      image_rgb,
                      model_name: Optional[str] = None,
                      scale: int = 1,
                      half_precision: Optional[bool] = None):
        model_name = self.default_model if model_name is None else model_name
        half_precision = True if half_precision is None and self.device == "cuda" else bool(half_precision)
        model_config = {
            "model_name": model_name,
            "scale": scale,
            "half_precision": half_precision
        }

        if self.model is None or self.model_config != model_config:
            self.load_model(
                model_name=model_name,
                scale=scale,
                half_precision=half_precision
            )

        try:
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            with torch.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                output, img_mode = self.model.enhance(image_bgr, outscale=scale)
            if img_mode == "RGB":
                output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            return output
        except Exception as e:
            raise

    def _load_trt_runner(self):
        """restore_tensor 用の TRT エンジンを遅延ロードする。

        使えない理由 (RESRGAN_TRT=0 / エンジン欠如 / ロード失敗) は 1 回だけ報告して
        以後は PyTorch 経路に固定する。
        """
        if self.trt_runner is not None or self.trt_unavailable:
            return self.trt_runner
        if os.environ.get("RESRGAN_TRT", "1").strip().lower() in ("0", "false", "off"):
            print("RealESRGAN TensorRT disabled by RESRGAN_TRT; using PyTorch.")
            self.trt_unavailable = True
            return None
        engine_path = os.path.join(self.engine_dir, self.TRT_ENGINE_NAME)
        if not os.path.exists(engine_path):
            print(f"RealESRGAN TensorRT engine not found ({engine_path}); using PyTorch."
                  " Build it with tools/build_realesrgan_trt.py")
            self.trt_unavailable = True
            return None
        try:
            from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner
            self.trt_runner = TensorRTEngineRunner(engine_path)
            print(f"Loaded RealESRGAN TensorRT engine: {engine_path}")
        except Exception as e:
            print(f"Failed to load RealESRGAN TensorRT engine ({e}); using PyTorch.")
            self.trt_unavailable = True
        return self.trt_runner

    def _load_tensor_net(self, upscale: int):
        """restore_tensor の PyTorch フォールバック。CUDA では fp16 + channels_last。"""
        if upscale in self.tensor_nets:
            return self.tensor_nets[upscale]
        model_path = os.path.join(self.model_dir, self.default_model)
        if not model_path.endswith(".pth"):
            model_path += ".pth"
        if not os.path.exists(model_path):
            download_resrgan_model(model_path, MODELS_REALESRGAN_URL[self.default_model])
        net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32,
                              upscale=4, act_type='prelu')
        loadnet = torch.load(model_path, map_location="cpu")
        keyname = "params" if "params" in loadnet else "params_ema"
        net.load_state_dict(loadnet[keyname], strict=True)
        net = net.reduce_upscale(upscale).eval().to(torch.device(self.device))
        if self.device == "cuda":
            # channels_last だけで 28.5ms -> 19.4ms (RTX 5070 実測)
            net = net.half().to(memory_format=torch.channels_last)
        self.tensor_nets[upscale] = net
        return net

    @torch.no_grad()
    def restore_tensor(self, image_tensor: torch.Tensor, out_size: Optional[tuple] = None) -> torch.Tensor:
        """GPU 上で完結する復元 (face モード用)。入出力とも (1, 3, H, W) の 0-1 RGB。

        restore_array と違い CPU 往復も cv2 の色順変換も挟まない。out_size (H, W) で返す
        (省略時は入力と同じ大きさ)。モデルは x4 だが、2 倍までで足りる時は最初から 2 倍で出す
        (reduce_upscale。x4 を縮めたのと同じ絵)。
        """
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError(f"restore_tensor expects (1, 3, H, W), got {tuple(image_tensor.shape)}")

        h, w = image_tensor.shape[2], image_tensor.shape[3]
        out_size = tuple(out_size or (h, w))
        upscale = 2 if out_size[0] <= h * 2 and out_size[1] <= w * 2 else 4
        x = image_tensor.clamp(0, 1)
        runner = None
        if self.device == "cuda" and upscale == 2 and h == w == self.TRT_INPUT_SIZE:
            runner = self._load_trt_runner()

        if runner is not None:
            out = runner(x.float())[0]
        else:
            net = self._load_tensor_net(upscale)
            if self.device == "cuda":
                x = x.half().contiguous(memory_format=torch.channels_last)
            out = net(x)
        out = out.float()
        if tuple(out.shape[2:]) != out_size:
            out = F.interpolate(out, size=out_size, mode="area")
        return out.clamp_(0, 1).to(image_tensor.dtype)

    @staticmethod
    def get_device():
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
