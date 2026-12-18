import logging
import time
import copy
import dill
from ultralytics import YOLO
import safetensors.torch
import torch.nn.functional as F
import gradio as gr
from ultralytics.utils import LOGGER as ultralytics_logger

from modules.utils.paths import *
from modules.utils.image_helper import *
from modules.utils.video_helper import *
from modules.live_portrait.model_downloader import *
from modules.live_portrait.live_portrait_wrapper import LivePortraitWrapper
from modules.utils.camera import get_rotation_matrix
from modules.utils.helper import load_yaml
from modules.utils.constants import *
from modules.config.inference_config import InferenceConfig
from modules.live_portrait.spade_generator import SPADEDecoder
from modules.live_portrait.warping_network import WarpingNetwork
from modules.live_portrait.motion_extractor import MotionExtractor
from modules.live_portrait.appearance_feature_extractor import AppearanceFeatureExtractor
from modules.live_portrait.stitching_retargeting_network import StitchingRetargetingNetwork
from modules.live_portrait.tensorrt_hybrid import LivePortraitTensorRTHybrid
from modules.image_restoration.real_esrgan.real_esrgan_inferencer import RealESRGANInferencer


# Direct per-keypoint offset params (yp{N}_{axis} -> (keypoint index, axis index)).
# Mirrors config_store.KP_OFFSET_PARAM_KEYS; kept here too since this module has
# no dependency on config_store and calc_fe/x_d_new indexing lives here.
KP_OFFSET_PARAMS = {
    "yp3_X": (3, 0),
    "yp7_X": (7, 0),
    "yp7_Y": (7, 1),
    "yp14_X": (14, 0),
    "yp14_Z": (14, 2),
    "yp19_Z": (19, 2),
}
KP_OFFSET_SCALE = 0.001


class LivePortraitInferencer:
    # Image Restoration がオンの時の出力の長辺。オフの時は元画像の大きさのまま。
    RESTORED_SIZE = 1024

    def __init__(self,
                 model_dir: str = MODELS_DIR,
                 output_dir: str = OUTPUTS_DIR,
                 use_tensorrt_hybrid: bool = False,
                 tensorrt_engine_dir: str | None = None):
        self.configure_torch_for_realtime()
        self.model_dir = model_dir
        self.output_dir = output_dir
        relative_dirs = [
            os.path.join(self.model_dir, "animal"),
            os.path.join(self.output_dir, "videos"),
            os.path.join(self.output_dir, "temp"),
            os.path.join(self.output_dir, "temp", "video_frames"),
            os.path.join(self.output_dir, "temp", "video_frames", "out"),
        ]
        for dir_path in relative_dirs:
            os.makedirs(dir_path, exist_ok=True)

        self.model_config = load_yaml(MODEL_CONFIG)["model_params"]

        self.appearance_feature_extractor = None
        self.motion_extractor = None
        self.warping_module = None
        self.spade_generator = None
        self.stitching_retargeting_module = None
        self.pipeline = None
        self.use_tensorrt_hybrid = use_tensorrt_hybrid
        self.tensorrt_engine_dir = tensorrt_engine_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "tools",
            "onnx_tensorrt",
            "engine_mixed",
        )
        self.tensorrt_hybrid = None
        self.detect_model = None
        self.device = self.get_device()
        self.model_type = ModelType.HUMAN.value

        self.mask_img = None
        self.temp_img_idx = 0
        self.src_image = None
        self.src_image_list = None
        self.sample_image = None
        self.driving_images = None
        self.driving_values = None
        self.crop_factor = None
        self.psi = None
        self.psi_list = None
        self.d_info = None
        # hybrid_alpha.py 用: 直近 edit_expression() 呼び出しの dense flow を保持する。
        # 毎フレーム BiRefNet を回す代わりに、この deformation でソースアルファを
        # ワープして合成アルファを作る (HYBRID_ALPHA=1 時のみ chatbot_api が参照)。
        self.last_warp_meta = None
        # stitching -> warp_decode -> paste-back を CUDA Graph で再生する (CudaGraphRenderer)。
        # chatbot_api が LIVEPORTRAIT_CUDA_GRAPH / PUT /debug/cuda_graph で切り替える。
        self.use_cuda_graph = False
        self.cuda_graph = None

        self.resrgan_inferencer = RealESRGANInferencer(
            model_dir=os.path.join(self.model_dir, "RealESRGAN"),
            output_dir=self.output_dir,
            engine_dir=self.tensorrt_engine_dir
        )

    def load_tensorrt_hybrid(self):
        if not self.use_tensorrt_hybrid:
            return None
        if self.tensorrt_hybrid is None:
            # エンジンは任意。未作成・GPU を替えた・CUDA なしの時は PyTorch のまま動かす。
            try:
                if self.device != "cuda":
                    raise RuntimeError("TensorRT requires CUDA.")
                self.tensorrt_hybrid = LivePortraitTensorRTHybrid(self.tensorrt_engine_dir)
                print(f"Loaded LivePortrait TensorRT hybrid engines: {self.tensorrt_engine_dir}")
            except Exception as e:
                print(f"LivePortrait TensorRT engines not used ({e}); using PyTorch."
                      " Build them with tools/build_liveportrait_trt.py")
        return self.tensorrt_hybrid

    @staticmethod
    def configure_torch_for_realtime():
        if not torch.cuda.is_available():
            return
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def load_models(self,
                    model_type: str = ModelType.HUMAN.value,
                    progress=gr.Progress()):
        if isinstance(model_type, ModelType):
            model_type = model_type.value
        if model_type not in [mode.value for mode in ModelType]:
            model_type = ModelType.HUMAN.value

        self.model_type = model_type
        if model_type == ModelType.ANIMAL.value:
            model_dir = os.path.join(self.model_dir, "animal")
        else:
            model_dir = self.model_dir

        self.download_if_no_models(
            model_type=model_type
        )

        total_models_num = 5
        progress(0/total_models_num, desc="Loading Appearance Feature Extractor model...")
        appearance_feat_config = self.model_config["appearance_feature_extractor_params"]
        self.appearance_feature_extractor = AppearanceFeatureExtractor(**appearance_feat_config).to(self.device)
        self.appearance_feature_extractor = self.load_safe_tensor(
            self.appearance_feature_extractor,
            os.path.join(model_dir, "appearance_feature_extractor.safetensors")
        )

        progress(1/total_models_num, desc="Loading Motion Extractor model...")
        motion_ext_config = self.model_config["motion_extractor_params"]
        self.motion_extractor = MotionExtractor(**motion_ext_config).to(self.device)
        self.motion_extractor = self.load_safe_tensor(
            self.motion_extractor,
            os.path.join(model_dir, "motion_extractor.safetensors")
        )

        progress(2/total_models_num, desc="Loading Warping Module model...")
        warping_module_config = self.model_config["warping_module_params"]
        self.warping_module = WarpingNetwork(**warping_module_config).to(self.device)
        self.warping_module = self.load_safe_tensor(
            self.warping_module,
            os.path.join(model_dir, "warping_module.safetensors")
        )

        progress(3/total_models_num, desc="Loading Spade generator model...")
        spaded_decoder_config = self.model_config["spade_generator_params"]
        self.spade_generator = SPADEDecoder(**spaded_decoder_config).to(self.device)
        self.spade_generator = self.load_safe_tensor(
            self.spade_generator,
            os.path.join(model_dir, "spade_generator.safetensors")
        )

        progress(4/total_models_num, desc="Loading Stitcher model...")
        stitcher_config = self.model_config["stitching_retargeting_module_params"]
        self.stitching_retargeting_module = StitchingRetargetingNetwork(**stitcher_config.get('stitching')).to(self.device)
        self.stitching_retargeting_module = self.load_safe_tensor(
            self.stitching_retargeting_module,
            os.path.join(model_dir, "stitching_retargeting_module.safetensors"),
            True
        )
        self.stitching_retargeting_module = {"stitching": self.stitching_retargeting_module}

        if self.pipeline is None or model_type != self.model_type:
            tensorrt_hybrid = self.load_tensorrt_hybrid()
            self.pipeline = LivePortraitWrapper(
                InferenceConfig(),
                self.appearance_feature_extractor,
                self.motion_extractor,
                self.warping_module,
                self.spade_generator,
                self.stitching_retargeting_module,
                tensorrt_hybrid=tensorrt_hybrid,
            )
            # dense_motion コアの TRT エンジン (任意)。DENSE_MOTION_TRT=0 で無効化可。
            # エンジンは HUMAN の重みから生成しているので HUMAN 以外には付けない。
            if (
                tensorrt_hybrid is not None
                and tensorrt_hybrid.dense_motion_core is not None
                and model_type == ModelType.HUMAN.value
                and os.environ.get("DENSE_MOTION_TRT", "1").strip().lower() not in ("0", "false", "off")
                and self.warping_module.dense_motion_network is not None
            ):
                self.warping_module.dense_motion_network.trt_core = tensorrt_hybrid.dense_motion_core
                print("Attached TensorRT dense_motion_core engine to warping module.")

        det_model_name = "yolo_v5s_animal_det" if model_type == ModelType.ANIMAL else "face_yolov8n"
        self.detect_model = YOLO(MODEL_PATHS[det_model_name]).to(self.device)

    def edit_expression(self,
                        model_type: str = ModelType.HUMAN.value,
                        rotate_pitch: float = 0,
                        rotate_yaw: float = 0,
                        rotate_roll: float = 0,
                        blink: float = 0,
                        eyebrow: float = 0,
                        wink: float = 0,
                        pupil_x: float = 0,
                        pupil_y: float = 0,
                        aaa: float = 0,
                                  eee: float = 0,
                                  woo: float = 0,
                                  smile: float = 0,
                                  src_ratio: float = 1,
                                  sample_ratio: float = 1,
                                  sample_parts: str = SamplePart.ALL.value,
                                  crop_factor: float = 2.3,
                                  enable_image_restoration: bool = False,
                                  image_restoration_mode: str = "full",
                                  src_image: Optional[str] = None,
                                  sample_image: Optional[str] = None,
                                  save_outputs: bool = True,
                                  kp_offsets: Optional[dict] = None,
                                  defer_download: bool = False,) -> None:
        if isinstance(model_type, ModelType):
            model_type = model_type.value
        if model_type not in [mode.value for mode in ModelType]:
            model_type = ModelType.HUMAN

        if self.pipeline is None or model_type != self.model_type:
            self.load_models(
                model_type=model_type
            )

        try:
            with torch.inference_mode(), torch.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                rotate_yaw = -rotate_yaw

                if src_image is not None:
                    if id(src_image) != id(self.src_image) or self.crop_factor != crop_factor:
                        self.crop_factor = crop_factor
                        self.psi = self.prepare_source(src_image, crop_factor)
                        self.src_image = src_image
                else:
                    if self.psi is None:
                        return None

                psi = self.psi
                s_info = psi.x_s_info
                #delta_new = copy.deepcopy()
                s_exp = s_info['exp'] * src_ratio
                s_exp[0, 5] = s_info['exp'][0, 5]
                s_exp += s_info['kp']

                es = ExpressionSet()

                if isinstance(sample_image, np.ndarray) and sample_image:
                    if id(self.sample_image) != id(sample_image):
                        self.sample_image = sample_image
                        d_image_np = (sample_image * 255).byte().numpy()
                        d_face = self.crop_face(d_image_np[0], 1.7)
                        i_d = self.prepare_src_image(d_face)
                        self.d_info = self.pipeline.get_kp_info(i_d)
                        self.d_info['exp'][0, 5, 0] = 0
                        self.d_info['exp'][0, 5, 1] = 0

                    # "OnlyExpression", "OnlyRotation", "OnlyMouth", "OnlyEyes", "All"
                    if sample_parts == SamplePart.ONLY_EXPRESSION.value or sample_parts == SamplePart.ONLY_EXPRESSION.ALL.value:
                        es.e += self.d_info['exp'] * sample_ratio
                    if sample_parts == SamplePart.ONLY_ROTATION.value or sample_parts == SamplePart.ONLY_ROTATION.ALL.value:
                        rotate_pitch += self.d_info['pitch'] * sample_ratio
                        rotate_yaw += self.d_info['yaw'] * sample_ratio
                        rotate_roll += self.d_info['roll'] * sample_ratio
                    elif sample_parts == SamplePart.ONLY_MOUTH.value:
                        self.retargeting(es.e, self.d_info['exp'], sample_ratio, (14, 17, 19, 20))
                    elif sample_parts == SamplePart.ONLY_EYES.value:
                        self.retargeting(es.e, self.d_info['exp'], sample_ratio, (1, 2, 11, 13, 15, 16))

                es.r = self.calc_fe(es.e, blink, eyebrow, wink, pupil_x, pupil_y, aaa, eee, woo, smile,
                                    rotate_pitch, rotate_yaw, rotate_roll)
                self.apply_kp_offsets(es.e, kp_offsets)

                new_rotate = get_rotation_matrix(s_info['pitch'] + es.r[0], s_info['yaw'] + es.r[1],
                                                 s_info['roll'] + es.r[2])
                x_d_new = (s_info['scale'] * (1 + es.s)) * ((s_exp + es.e) @ new_rotate) + s_info['t']

                # チャットボットの通常経路 (保存なし・復元なし・CUDA): stitching から GPU paste-back までを
                # 1 関数 (_render_core) で行い、use_cuda_graph なら CUDA Graph で再生する。
                if self.device == "cuda" and not save_outputs and not enable_image_restoration:
                    hwc, deformation, occlusion = self._render_gpu(psi, x_d_new)
                    # hybrid_alpha.py 用の dense flow。Graph では次の再生で上書きされる静的バッファ。
                    self.last_warp_meta = {"deformation": deformation, "occlusion": occlusion, "psi": psi}
                    return self._download(hwc, defer_download)

                x_d_new = self.pipeline.stitching(psi.x_s_user, x_d_new)

                warp_ret = self.pipeline.warp_decode(psi.f_s_user, psi.x_s_user, x_d_new)
                # hybrid_alpha.py 用に dense flow を保存する (detach のみ、コピー不要)。
                deformation = warp_ret.get('deformation')
                occlusion = warp_ret.get('occlusion_map')
                self.last_warp_meta = {
                    "deformation": deformation.detach() if deformation is not None else None,
                    "occlusion": occlusion.detach() if occlusion is not None else None,
                    "psi": psi,
                }
                warp_out = warp_ret['out']
                if enable_image_restoration and self.device == "cuda" and not save_outputs:
                    # チャットボットの復元あり経路。拡大した絵を縮めずに RESTORED_SIZE で返す。
                    return self._download(self._render_restored(psi, warp_out, image_restoration_mode), defer_download)
                if enable_image_restoration and image_restoration_mode == "face":
                    # parse_output より前に GPU テンソルのまま復元する。CPU 往復と
                    # cv2 の色順変換が消えて 99.6ms -> 約9ms (RTX 5070 実測)。
                    warp_out = self.resrgan_inferencer.restore_tensor(warp_out)
                out_img_path = None
                # full モードの restore_image はファイルパス渡しなので保存が要る。face モードは
                # GPU 経路で完結するので不要 — 毎フレーム PNG 2 枚を書いていて、しかも
                # get_auto_incremental_file_path が os.listdir するため枚数が増えるほど
                # 遅くなっていた (実測 +13ms/frame)。
                need_out_img_path = enable_image_restoration and image_restoration_mode != "face"
                # crop_out (クロップ空間のままの絵) は保存にしか使わない。要らないなら
                # paste-back ごと GPU で済ませて転送を完成画像 1 回に減らす。
                need_crop_out = save_outputs or need_out_img_path

                if not need_crop_out and isinstance(warp_out, torch.Tensor) and warp_out.is_cuda:
                    out = self._paste_back_gpu(psi, warp_out, defer_download=defer_download)
                else:
                    crop_out = self.pipeline.parse_output(warp_out)[0]

                    crop_with_fullsize = cv2.warpAffine(crop_out, psi.crop_trans_m, get_rgb_size(psi.src_rgb), cv2.INTER_LINEAR)
                    # (1 - mask) * src はフレーム間で不変なので psi に遅延キャッシュする
                    # (毎フレーム再計算すると全画素 float 演算が 2 回余計に走る)。
                    inv_masked_src = getattr(psi, 'inv_masked_src', None)
                    if inv_masked_src is None:
                        inv_masked_src = ((1 - psi.mask_ori) * psi.src_rgb).astype(np.float32)
                        psi.inv_masked_src = inv_masked_src
                    out = np.clip(psi.mask_ori * crop_with_fullsize + inv_masked_src, 0, 255).astype(np.uint8)

                    if need_crop_out:
                        temp_out_img_path = get_auto_incremental_file_path(TEMP_DIR, "png")
                        out_img_path = get_auto_incremental_file_path(OUTPUTS_DIR, "png")
                        save_image(numpy_array=crop_out, output_path=temp_out_img_path)
                        out_img_path = save_image(numpy_array=out, output_path=out_img_path)

                if enable_image_restoration and image_restoration_mode != "face":
                    out = self.resrgan_inferencer.restore_image(out_img_path)

                return out
        except Exception as e:
            raise

    def _restored_size(self, psi) -> tuple[int, int]:
        """Image Restoration がオンの時の出力 (H, W)。長辺を RESTORED_SIZE に揃え、元から大きい絵は縮めない。"""
        height, width = psi.src_rgb.shape[:2]
        scale = max(1.0, self.RESTORED_SIZE / max(height, width))
        return round(height * scale), round(width * scale)

    def _render_restored(self, psi, warp_out: torch.Tensor, mode: str) -> torch.Tensor:
        """復元した (H, W, 3) uint8 の GPU テンソルを _restored_size で返す。"""
        size = self._restored_size(psi)
        if mode == "face":
            crop = self.resrgan_inferencer.restore_tensor(warp_out, (self.RESTORED_SIZE, self.RESTORED_SIZE))
            return self._paste_back_tensor(crop, self._paste_back_cache(psi, *crop.shape[2:], crop.device, size))
        full = self._paste_back_tensor(warp_out, self._paste_back_cache(psi, *warp_out.shape[2:], warp_out.device))
        restored = self.resrgan_inferencer.restore_tensor(self._to_unit_nchw(full), size)
        return (restored[0] * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous()

    @staticmethod
    def _to_unit_nchw(hwc: torch.Tensor) -> torch.Tensor:
        return hwc.permute(2, 0, 1).unsqueeze(0).float() / 255.0

    def _paste_back_cache(self, psi, crop_h: int, crop_w: int, device, out_size: Optional[tuple] = None):
        """paste-back を GPU で行うための静的テンソルを psi に遅延キャッシュする。

        out_size (H, W) が元画像より大きい時は、元画像の側も復元モデルで拡大して合成する
        (単なる引き伸ばしだと、顔の周りだけぼけて境目が見える)。

        crop_trans_m と mask_ori はアバターが変わるまで不変なので、grid_sample 用の
        格子と合成用テンソルは 1 度だけ作れば足りる (アバター切替時は prepare_source が
        psi を作り直すので自然に無効化される)。
        """
        cache = getattr(psi, '_paste_back_gpu_cache', None)
        src_h, src_w = psi.src_rgb.shape[:2]
        height, width = out_size or (src_h, src_w)
        if (cache is not None and cache['crop'] == (crop_h, crop_w) and cache['grid'].device == device
                and cache['grid'].shape[1:3] == (height, width)):
            return cache

        # grid_sample は「出力画素 -> 入力画素」の対応を正規化座標 [-1, 1] で要求する。
        # crop_trans_m は crop -> full なので、逆行列を作って画素座標系から変換する。
        # crop_trans_m は 512x512 のクロップと元画像の対応なので、拡大した分を前後に掛ける
        # (画素の中心は +0.5 の位置。等倍なら単位行列で、値は変わらない)。
        inv_m = np.vstack([cv2.invertAffineTransform(psi.crop_trans_m).astype(np.float64), [0, 0, 1]])
        inv_m = self._resize_matrix(crop_w / 512, crop_h / 512) @ inv_m @ self._resize_matrix(src_w / width, src_h / height)
        sx, sy = width - 1, height - 1
        theta = torch.tensor([[
            [inv_m[0, 0] * sx / (crop_w - 1),
             inv_m[0, 1] * sy / (crop_w - 1),
             2.0 / (crop_w - 1) * (inv_m[0, 0] * sx / 2 + inv_m[0, 1] * sy / 2 + inv_m[0, 2]) - 1],
            [inv_m[1, 0] * sx / (crop_h - 1),
             inv_m[1, 1] * sy / (crop_h - 1),
             2.0 / (crop_h - 1) * (inv_m[1, 0] * sx / 2 + inv_m[1, 1] * sy / 2 + inv_m[1, 2]) - 1],
        ]], dtype=torch.float32, device=device)
        grid = F.affine_grid(theta, (1, 3, height, width), align_corners=True)

        mask_ori, src_rgb = psi.mask_ori, psi.src_rgb
        if (height, width) != (src_h, src_w):
            mask_ori = cv2.resize(mask_ori, (width, height), interpolation=cv2.INTER_LINEAR)
            src_t = self._to_unit_nchw(torch.from_numpy(np.ascontiguousarray(src_rgb)).to(device))
            src_rgb = self.resrgan_inferencer.restore_tensor(src_t, (height, width))[0].permute(1, 2, 0).cpu().numpy() * 255.0
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_ori, dtype=np.float32)).to(device)
        mask_t = mask_t.permute(2, 0, 1).unsqueeze(0) if mask_t.ndim == 3 else mask_t.view(1, 1, height, width)
        inv_src = np.ascontiguousarray(((1 - mask_ori) * src_rgb).astype(np.float32))
        inv_src_t = torch.from_numpy(inv_src).to(device).permute(2, 0, 1).unsqueeze(0)

        cache = {'crop': (crop_h, crop_w), 'grid': grid, 'mask': mask_t, 'inv_src': inv_src_t}
        psi._paste_back_gpu_cache = cache
        return cache

    @staticmethod
    def _resize_matrix(scale_x: float, scale_y: float) -> np.ndarray:
        """画像を scale 倍した時に、元の画素座標を新しい画素座標へ移す 3x3 行列。"""
        return np.array([[scale_x, 0, (scale_x - 1) / 2], [0, scale_y, (scale_y - 1) / 2], [0, 0, 1]], dtype=np.float64)

    def _paste_back_gpu(self, psi, warp_out: torch.Tensor, defer_download: bool = False):
        """クロップ結果を元画像の座標へ戻してマスク合成するまでを GPU で行う。

        CPU 版 (parse_output -> cv2.warpAffine -> numpy 合成) は 3.3ms かかっていた
        (RTX 5070 実測)。GPU 版は 0.22ms で、CPU への転送も完成画像 1 回だけになる。
        補間を uint8 化前の float で行うので量子化誤差は CPU 版より小さいが、その分
        cv2 の固定小数点補間とはビット一致しない (実測 PSNR 50.7dB / max 10)。

        defer_download=True なら GPU の完了を待たずに PendingDownload を返す (待つのは呼び出し側)。
        """
        cache = self._paste_back_cache(psi, warp_out.shape[2], warp_out.shape[3], warp_out.device)
        return self._download(self._paste_back_tensor(warp_out, cache), defer_download)

    @staticmethod
    def _paste_back_tensor(warp_out: torch.Tensor, cache: dict) -> torch.Tensor:
        """paste-back の GPU 合成部分。(H, W, 3) uint8 の GPU テンソルを返す。"""
        scaled = warp_out.clamp(0, 1) * 255.0
        warped = F.grid_sample(scaled, cache['grid'], mode='bilinear', align_corners=True)
        out = (cache['mask'] * warped + cache['inv_src']).clamp_(0, 255).to(torch.uint8)
        return out[0].permute(1, 2, 0).contiguous()

    @staticmethod
    def _download(hwc: torch.Tensor, defer_download: bool):
        if not defer_download:
            return hwc.cpu().numpy()
        # pinned (caching host allocator なので毎回確保し直さない) への非同期コピー。
        host = torch.empty(hwc.shape, dtype=hwc.dtype, pin_memory=True)
        host.copy_(hwc, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return PendingDownload(host, event)

    def _render_core(self, f_s, x_s, x_d, paste_cache):
        """stitching -> warp_decode -> GPU paste-back。eager でも CUDA Graph の中でも同じこの関数を通す。

        paste_cache(warp_out) は grid/mask/inv_src の dict を返す関数。autocast の cast キャッシュは
        Graph の撮影中に使うと、撮影後に解放されたメモリを Graph が参照し続けるので切る
        (PyTorch の CUDA Graphs の注意事項。重みは描画ごとに cast し直すだけで値は同じ)。
        戻り値は (hwc uint8, deformation, occlusion)。
        """
        with torch.autocast(device_type="cuda", cache_enabled=False):
            x_d = self.pipeline.stitching(x_s, x_d)
            warp_ret = self.pipeline.warp_decode(f_s, x_s, x_d)
            warp_out = warp_ret['out']
            hwc = self._paste_back_tensor(warp_out, paste_cache(warp_out))
        return hwc, warp_ret.get('deformation'), warp_ret.get('occlusion_map')

    def _render_gpu(self, psi, x_d):
        if self.use_cuda_graph:
            if self.cuda_graph is None:
                self.cuda_graph = CudaGraphRenderer(self)
            out = self.cuda_graph.run(psi, x_d)
            if out is not None:
                return out
        return self._render_core(
            psi.f_s_user, psi.x_s_user, x_d,
            lambda w: self._paste_back_cache(psi, w.shape[2], w.shape[3], w.device),
        )

    def preload_chatbot_avatar(self,
                               avatar_path: str = DEFAULT_CHATBOT_AVATAR,
                               crop_factor: float = 2.0,
                               warmup: bool = True):
        self.load_models(ModelType.HUMAN.value)
        self.crop_factor = crop_factor
        self.src_image = avatar_path
        self.psi = self.prepare_source(avatar_path, crop_factor)
        if warmup:
            self.render_chatbot_expression()

    def render_chatbot_expression(self,
                                  rotate_pitch: float = 0,
                                  rotate_yaw: float = 0,
                                  rotate_roll: float = 0,
                                  blink: float = 0,
                                  eyebrow: float = 0,
                                  wink: float = 0,
                                  pupil_x: float = 0,
                                  pupil_y: float = 0,
                                  aaa: float = 0,
                                  eee: float = 0,
                                  woo: float = 0,
                                  smile: float = 0,
                                  src_ratio: float = 1,
                                  enable_image_restoration: bool = False,
                                  defer_download: bool = False,
                                  **kp_offsets):
        image_restoration_mode = "face" if enable_image_restoration == "face" else "full"
        return self.edit_expression(
            model_type=ModelType.HUMAN.value,
            rotate_pitch=rotate_pitch,
            rotate_yaw=rotate_yaw,
            rotate_roll=rotate_roll,
            blink=blink,
            eyebrow=eyebrow,
            wink=wink,
            pupil_x=pupil_x,
            pupil_y=pupil_y,
            aaa=aaa,
            eee=eee,
            woo=woo,
            smile=smile,
            src_ratio=src_ratio,
            sample_ratio=1,
            sample_parts=SamplePart.ALL.value,
            crop_factor=self.crop_factor or 2.0,
            enable_image_restoration=bool(enable_image_restoration),
            image_restoration_mode=image_restoration_mode,
            src_image=None,
            sample_image=None,
            save_outputs=False,
            kp_offsets=kp_offsets,
            defer_download=defer_download,
        )

    def create_video(self,
                     model_type: str = ModelType.HUMAN.value,
                     retargeting_eyes: float = 1,
                     retargeting_mouth: float = 1,
                     crop_factor: float = 2.3,
                     enable_image_restoration: bool = False,
                     src_image: Optional[str] = None,
                     driving_vid_path: Optional[str] = None,
                     progress: gr.Progress = gr.Progress()
                     ):
        if self.pipeline is None or model_type != self.model_type:
            self.load_models(
                model_type=model_type
            )

        try:
            vid_info = get_video_info(vid_input=driving_vid_path)

            if src_image is not None:
                if id(src_image) != id(self.src_image) or self.crop_factor != crop_factor:
                    self.crop_factor = crop_factor
                    self.src_image = src_image

                    self.psi_list = [self.prepare_source(src_image, crop_factor)]

            progress(0, desc="Extracting frames from the video..")
            driving_images, vid_sound = extract_frames(driving_vid_path, os.path.join(self.output_dir, "temp", "video_frames")), extract_sound(driving_vid_path)

            driving_length = 0
            if driving_images is not None:
                if id(driving_images) != id(self.driving_images):
                    self.driving_images = driving_images
                    self.driving_values = self.prepare_driving_video(driving_images)
                driving_length = len(self.driving_values)

            total_length = len(driving_images)

            c_i_es = ExpressionSet()
            c_o_es = ExpressionSet()
            d_0_es = None

            psi = None
            with torch.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                for i in range(total_length):

                    if i == 0:
                        psi = self.psi_list[i]
                        s_info = psi.x_s_info
                        s_es = ExpressionSet(erst=(s_info['kp'] + s_info['exp'], torch.Tensor([0, 0, 0]), s_info['scale'], s_info['t']))

                    new_es = ExpressionSet(es=s_es)

                    if i < driving_length:
                        d_i_info = self.driving_values[i]
                        d_i_r = torch.Tensor([d_i_info['pitch'], d_i_info['yaw'], d_i_info['roll']]) # .float().to(device="cuda:0")

                        if d_0_es is None:
                            d_0_es = ExpressionSet(erst = (d_i_info['exp'], d_i_r, d_i_info['scale'], d_i_info['t']))

                            self.retargeting(s_es.e, d_0_es.e, retargeting_eyes, (11, 13, 15, 16))
                            self.retargeting(s_es.e, d_0_es.e, retargeting_mouth, (14, 17, 19, 20))

                        new_es.e += d_i_info['exp'] - d_0_es.e
                        new_es.r += d_i_r - d_0_es.r
                        new_es.t += d_i_info['t'] - d_0_es.t

                    r_new = get_rotation_matrix(
                        s_info['pitch'] + new_es.r[0], s_info['yaw'] + new_es.r[1], s_info['roll'] + new_es.r[2])
                    d_new = new_es.s * (new_es.e @ r_new) + new_es.t
                    d_new = self.pipeline.stitching(psi.x_s_user, d_new)
                    crop_out = self.pipeline.warp_decode(psi.f_s_user, psi.x_s_user, d_new)
                    crop_out = self.pipeline.parse_output(crop_out['out'])[0]

                    crop_with_fullsize = cv2.warpAffine(crop_out, psi.crop_trans_m, get_rgb_size(psi.src_rgb),
                                                        cv2.INTER_LINEAR)
                    out = np.clip(psi.mask_ori * crop_with_fullsize + (1 - psi.mask_ori) * psi.src_rgb, 0, 255).astype(
                        np.uint8)

                    out_frame_path = get_auto_incremental_file_path(os.path.join(self.output_dir, "temp", "video_frames", "out"), "png")
                    out_frame_path = save_image(out, out_frame_path)

                    if enable_image_restoration:
                        out_frame_path = self.resrgan_inferencer.restore_image(out_frame_path)

                    progress(i/total_length, desc=f"Generating frames {i}/{total_length} ..")

                video_path = create_video_from_frames(
                    TEMP_VIDEO_OUT_FRAMES_DIR,
                    frame_rate=vid_info.frame_rate,
                    output_dir=os.path.join(self.output_dir, "videos")
                )

                return video_path
        except Exception as e:
            raise

    def download_if_no_models(self,
                              model_type: str = ModelType.HUMAN.value,
                              progress=gr.Progress(), ):
        progress(0, desc="Downloading models...")

        if isinstance(model_type, ModelType):
            model_type = model_type.value
        if model_type == ModelType.ANIMAL.value:
            models_urls_dic = MODELS_ANIMAL_URL
            model_dir = os.path.join(self.model_dir, "animal")
        else:
            models_urls_dic = MODELS_URL
            model_dir = self.model_dir

        for model_name, model_url in models_urls_dic.items():
            if model_url.endswith(".pt"):
                model_name += ".pt"
            elif model_url.endswith(".n2x"):
                model_name += ".n2x"
            else:
                model_name += ".safetensors"
            model_path = os.path.join(model_dir, model_name)
            if not os.path.exists(model_path):
                download_model(model_path, model_url)

    @staticmethod
    def load_safe_tensor(model, file_path, is_stitcher=False):
        def filter_stitcher(checkpoint, prefix):
            filtered_checkpoint = {key.replace(prefix + "_module.", ""): value for key, value in checkpoint.items() if
                                   key.startswith(prefix)}
            return filtered_checkpoint

        if is_stitcher:
            model.load_state_dict(filter_stitcher(safetensors.torch.load_file(file_path), 'retarget_shoulder'))
        else:
            model.load_state_dict(safetensors.torch.load_file(file_path))
        model.eval()
        return model

    @staticmethod
    def get_device():
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def get_temp_img_name(self):
        self.temp_img_idx += 1
        return "expression_edit_preview" + str(self.temp_img_idx) + ".png"

    @staticmethod
    def parsing_command(command, motoin_link):
        command.replace(' ', '')
        lines = command.split('\n')

        cmd_list = []

        total_length = 0

        i = 0
        for line in lines:
            i += 1
            if not line:
                continue
            try:
                cmds = line.split('=')
                idx = int(cmds[0])
                if idx == 0: es = ExpressionSet()
                else: es = ExpressionSet(es = motoin_link[idx])
                cmds = cmds[1].split(':')
                change = int(cmds[0])
                keep = int(cmds[1])
            except Exception as e:
                print(f"(AdvancedLivePortrait) Command Err Line {i}: {line}, :{e}")
                return None, None

            total_length += change + keep
            es.div(change)
            cmd_list.append(Command(es, change, keep))

        return cmd_list, total_length

    def get_face_bboxes(self, image_rgb):
        pred = self.detect_model(image_rgb, conf=0.7, device=self.device)
        return pred[0].boxes.xyxy.cpu().numpy()

    def detect_face(self, image_rgb, crop_factor, sort = True):
        original_logger_level = ultralytics_logger.level
        ultralytics_logger.setLevel(logging.CRITICAL + 1)

        bboxes = self.get_face_bboxes(image_rgb)
        w, h = get_rgb_size(image_rgb)

        # print(f"w, h:{w, h}")

        cx = w / 2
        min_diff = w
        best_box = None
        for x1, y1, x2, y2 in bboxes:
            bbox_w = x2 - x1
            if bbox_w < 30: continue
            diff = abs(cx - (x1 + bbox_w / 2))
            if diff < min_diff:
                best_box = [x1, y1, x2, y2]
                # print(f"diff, min_diff, best_box:{diff, min_diff, best_box}")
                min_diff = diff

        if best_box == None:
            print("Failed to detect face!!")
            return [0, 0, w, h]

        x1, y1, x2, y2 = best_box

        #for x1, y1, x2, y2 in bboxes:
        bbox_w = x2 - x1
        bbox_h = y2 - y1

        crop_w = bbox_w * crop_factor
        crop_h = bbox_h * crop_factor

        crop_w = max(crop_h, crop_w)
        crop_h = crop_w

        kernel_x = int(x1 + bbox_w / 2)
        kernel_y = int(y1 + bbox_h / 2)

        new_x1 = int(kernel_x - crop_w / 2)
        new_x2 = int(kernel_x + crop_w / 2)
        new_y1 = int(kernel_y - crop_h / 2)
        new_y2 = int(kernel_y + crop_h / 2)

        if not sort:
            return [int(new_x1), int(new_y1), int(new_x2), int(new_y2)]

        if new_x1 < 0:
            new_x2 -= new_x1
            new_x1 = 0
        elif w < new_x2:
            new_x1 -= (new_x2 - w)
            new_x2 = w
            if new_x1 < 0:
                new_x2 -= new_x1
                new_x1 = 0

        if new_y1 < 0:
            new_y2 -= new_y1
            new_y1 = 0
        elif h < new_y2:
            new_y1 -= (new_y2 - h)
            new_y2 = h
            if new_y1 < 0:
                new_y2 -= new_y1
                new_y1 = 0

        if w < new_x2 and h < new_y2:
            over_x = new_x2 - w
            over_y = new_y2 - h
            over_min = min(over_x, over_y)
            new_x2 -= over_min
            new_y2 -= over_min

        ultralytics_logger.setLevel(original_logger_level)
        return [int(new_x1), int(new_y1), int(new_x2), int(new_y2)]

    @staticmethod
    def retargeting(delta_out, driving_exp, factor, idxes):
        for idx in idxes:
            delta_out[0, idx] += driving_exp[0, idx] * factor

    @staticmethod
    def calc_face_region(square, dsize):
        region = copy.deepcopy(square)
        is_changed = False
        if dsize[0] < region[2]:
            region[2] = dsize[0]
            is_changed = True
        if dsize[1] < region[3]:
            region[3] = dsize[1]
            is_changed = True

        return region, is_changed

    @staticmethod
    def expand_img(rgb_img, square):
        crop_trans_m = create_transform_matrix(max(-square[0], 0), max(-square[1], 0), 1, 1)
        new_img = cv2.warpAffine(rgb_img, crop_trans_m, (square[2] - square[0], square[3] - square[1]),
                                        cv2.INTER_LINEAR)
        return new_img

    def prepare_src_image(self, img):
        if isinstance(img, str):
            img = image_path_to_array(img)

        if len(img.shape) <= 3:
            img = img[np.newaxis, ...]

        d, h, w, c = img.shape
        img = img[0] # Select first dimension
        input_shape = [256, 256]
        if h != input_shape[0] or w != input_shape[1]:
            if 256 < h: interpolation = cv2.INTER_AREA
            else: interpolation = cv2.INTER_LINEAR
            x = cv2.resize(img, (input_shape[0], input_shape[1]), interpolation = interpolation)
        else:
            x = img.copy()

        if x.ndim == 3:
            x = x[np.newaxis].astype(np.float32) / 255.  # HxWx3 -> 1xHxWx3, normalized to 0~1
        elif x.ndim == 4:
            x = x.astype(np.float32) / 255.  # BxHxWx3, normalized to 0~1
        else:
            raise ValueError(f'img ndim should be 3 or 4: {x.ndim}')
        x = np.clip(x, 0, 1)  # clip to 0~1
        x = torch.from_numpy(x).permute(0, 3, 1, 2)  # 1xHxWx3 -> 1x3xHxW
        x = x.to(self.device)
        return x

    def get_mask_img(self):
        if self.mask_img is None:
            self.mask_img = cv2.imread(MASK_TEMPLATES, cv2.IMREAD_COLOR)
        return self.mask_img

    def crop_face(self, img_rgb, crop_factor):
        crop_region = self.detect_face(img_rgb, crop_factor)
        face_region, is_changed = self.calc_face_region(crop_region, get_rgb_size(img_rgb))
        face_img = rgb_crop(img_rgb, face_region)
        if is_changed: face_img = self.expand_img(face_img, crop_region)
        return face_img

    def prepare_source(self, source_image, crop_factor, is_video=False, tracking=False):
        # source_image_np = (source_image * 255).byte().numpy()
        # img_rgb = source_image_np[0]
        # print("Prepare source...")
        if isinstance(source_image, str):
            source_image = image_path_to_array(source_image)

        if len(source_image.shape) <= 3:
            source_image = source_image[np.newaxis, ...]

        psi_list = []
        for img_rgb in source_image:
            if tracking or len(psi_list) == 0:
                crop_region = self.detect_face(img_rgb, crop_factor)
                face_region, is_changed = self.calc_face_region(crop_region, get_rgb_size(img_rgb))

                s_x = (face_region[2] - face_region[0]) / 512.
                s_y = (face_region[3] - face_region[1]) / 512.
                crop_trans_m = create_transform_matrix(crop_region[0], crop_region[1], s_x, s_y)
                mask_ori = cv2.warpAffine(self.get_mask_img(), crop_trans_m, get_rgb_size(img_rgb), cv2.INTER_LINEAR)
                mask_ori = mask_ori.astype(np.float32) / 255.

                if is_changed:
                    s = (crop_region[2] - crop_region[0]) / 512.
                    crop_trans_m = create_transform_matrix(crop_region[0], crop_region[1], s, s)

            face_img = rgb_crop(img_rgb, face_region)
            if is_changed: face_img = self.expand_img(face_img, crop_region)
            i_s = self.prepare_src_image(face_img)
            x_s_info = self.pipeline.get_kp_info(i_s)
            f_s_user = self.pipeline.extract_feature_3d(i_s)
            x_s_user = self.pipeline.transform_keypoint(x_s_info)
            psi = PreparedSrcImg(img_rgb, crop_trans_m, x_s_info, f_s_user, x_s_user, mask_ori)
            if is_video == False:
                return psi
            psi_list.append(psi)

        return psi_list

    def prepare_driving_video(self, face_images):
        # print("Prepare driving video...")
        out_list = []
        for f_img in face_images:
            i_d = self.prepare_src_image(f_img)
            d_info = self.pipeline.get_kp_info(i_d)
            out_list.append(d_info)

        return out_list

    @staticmethod
    def calc_fe(x_d_new, eyes, eyebrow, wink, pupil_x, pupil_y, mouth, eee, woo, smile,
                rotate_pitch, rotate_yaw, rotate_roll):

        x_d_new[0, 20, 1] += smile * -0.01
        x_d_new[0, 14, 1] += smile * -0.02
        x_d_new[0, 17, 1] += smile * 0.0065
        x_d_new[0, 17, 2] += smile * 0.003
        x_d_new[0, 13, 1] += smile * -0.00275
        x_d_new[0, 16, 1] += smile * -0.00275
        x_d_new[0, 3, 1] += smile * -0.0035
        x_d_new[0, 7, 1] += smile * -0.0035

        x_d_new[0, 19, 1] += mouth * 0.001
        x_d_new[0, 19, 2] += mouth * 0.0001
        x_d_new[0, 17, 1] += mouth * -0.0001
        rotate_pitch -= mouth * 0.05

        x_d_new[0, 20, 2] += eee * -0.001
        x_d_new[0, 20, 1] += eee * -0.001
        #x_d_new[0, 19, 1] += eee * 0.0006
        x_d_new[0, 14, 1] += eee * -0.001

        x_d_new[0, 14, 1] += woo * 0.001
        x_d_new[0, 3, 1] += woo * -0.0005
        x_d_new[0, 7, 1] += woo * -0.0005
        x_d_new[0, 17, 2] += woo * -0.0005

        x_d_new[0, 11, 1] += wink * 0.001
        x_d_new[0, 13, 1] += wink * -0.0003
        x_d_new[0, 17, 0] += wink * 0.0003
        x_d_new[0, 17, 1] += wink * 0.0003
        x_d_new[0, 3, 1] += wink * -0.0003
        rotate_roll -= wink * 0.1
        rotate_yaw -= wink * 0.1

        if 0 < pupil_x:
            x_d_new[0, 11, 0] += pupil_x * 0.0007
            x_d_new[0, 15, 0] += pupil_x * 0.001
        else:
            x_d_new[0, 11, 0] += pupil_x * 0.001
            x_d_new[0, 15, 0] += pupil_x * 0.0007

        x_d_new[0, 11, 1] += pupil_y * -0.001
        x_d_new[0, 15, 1] += pupil_y * -0.001
        eyes -= pupil_y / 2.

        x_d_new[0, 11, 1] += eyes * -0.001
        x_d_new[0, 13, 1] += eyes * 0.0003
        x_d_new[0, 15, 1] += eyes * -0.001
        x_d_new[0, 16, 1] += eyes * 0.0003
        x_d_new[0, 1, 1] += eyes * -0.00025
        x_d_new[0, 2, 1] += eyes * 0.00025

        if 0 < eyebrow:
            x_d_new[0, 1, 1] += eyebrow * 0.001
            x_d_new[0, 2, 1] += eyebrow * -0.001
        else:
            x_d_new[0, 1, 0] += eyebrow * -0.001
            x_d_new[0, 2, 0] += eyebrow * 0.001
            x_d_new[0, 1, 1] += eyebrow * 0.0003
            x_d_new[0, 2, 1] += eyebrow * -0.0003

        return torch.Tensor([rotate_pitch, rotate_yaw, rotate_roll])

    @staticmethod
    def apply_kp_offsets(x_d_new, offsets):
        """Add direct per-keypoint offsets (yp{N}_{axis}, see KP_OFFSET_PARAMS) to x_d_new.

        1 unit = KP_OFFSET_SCALE in keypoint space. Unknown keys are ignored.
        """
        if not offsets:
            return
        for name, value in offsets.items():
            kp_axis = KP_OFFSET_PARAMS.get(name)
            if kp_axis is None:
                continue
            kp, axis = kp_axis
            x_d_new[0, kp, axis] += float(value) * KP_OFFSET_SCALE


class CudaGraphRenderer:
    """_render_core (stitching -> warp_decode -> GPU paste-back) を 1 本の CUDA Graph で再生する。

    eager だと PyTorch と TRT の小さな投入が 1 フレームに数百回並び、CPU の投入 (約 12ms) が
    律速になっていた。Graph なら毎フレーム「x_d を静的バッファへコピー -> replay()」だけ。
    psi (アバター) の f_s / x_s / paste-back キャッシュも静的バッファに写すので、同じ形状なら
    idle / lip / 髪型違いで 1 本の Graph を共有する (形状が変わった時だけ撮り直す)。
    撮った直後に eager と完全一致するかを検査し、一致しなければ以後 eager に戻す (failed に理由)。

    静的出力は次の replay() で上書きされる。読み出し (.cpu() / 非同期コピー) は次の replay より
    前に同じストリームへ積むこと (edit_expression の _download がそうしている)。
    """

    def __init__(self, inferencer):
        self.inf = inferencer
        self.graph = None
        self.static = None
        self.out = None
        self.sig = None
        self.bound_psi = None
        self.failed = None
        self.capture_ms = None
        self.captures = 0
        self.replays = 0

    def status(self) -> dict:
        return {
            "captured": self.graph is not None,
            "failed": self.failed,
            "capture_ms": self.capture_ms,
            "captures": self.captures,
            "replays": self.replays,
        }

    def run(self, psi, x_d):
        """Graph を再生して (hwc, deformation, occlusion) を返す。使えない時は None (呼び出し側が eager)。"""
        if self.failed:
            return None
        cache = getattr(psi, '_paste_back_gpu_cache', None)
        if cache is None:
            return None  # このアバターの初回は eager で paste-back キャッシュを作らせる
        sig = (tuple(psi.f_s_user.shape), psi.f_s_user.dtype, tuple(psi.x_s_user.shape),
               tuple(x_d.shape), x_d.dtype, tuple(cache['grid'].shape), tuple(cache['inv_src'].shape))
        if self.graph is None or sig != self.sig:
            self._capture(psi, x_d, cache, sig)
            if self.graph is None:
                return None
        elif psi is not self.bound_psi:
            for key, src in (('f_s', psi.f_s_user), ('x_s', psi.x_s_user), ('grid', cache['grid']),
                             ('mask', cache['mask']), ('inv_src', cache['inv_src'])):
                self.static[key].copy_(src)
            self.bound_psi = psi
        self.static['x_d'].copy_(x_d)
        self.graph.replay()
        self.replays += 1
        return self.out

    def _capture(self, psi, x_d, cache, sig) -> None:
        start = time.perf_counter()
        self.graph = self.out = self.static = None  # 古い Graph のメモリを先に手放す
        static = {'x_d': x_d.clone(), 'f_s': psi.f_s_user.clone(), 'x_s': psi.x_s_user.clone(),
                  'grid': cache['grid'].clone(), 'mask': cache['mask'].clone(), 'inv_src': cache['inv_src'].clone()}
        paste = {'grid': static['grid'], 'mask': static['mask'], 'inv_src': static['inv_src']}

        def core():
            return self.inf._render_core(static['f_s'], static['x_s'], static['x_d'], lambda w: paste)

        try:
            # 別ストリームでウォームアップ (cudnn.benchmark の選択と TRT の遅延初期化を撮影前に済ませる)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    reference = core()
                reference = reference[0].clone()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            # thread_local: BiRefNet ワーカーが別スレッドで CUDA を使っていても撮影を壊さない
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                out = core()
            graph.replay()
            if not torch.equal(out[0], reference):
                diff = (out[0].int() - reference.int()).abs().max().item()
                raise RuntimeError(f"graph output differs from eager (max diff {diff})")
        except Exception as exc:
            self.failed = f"{type(exc).__name__}: {exc}"
            print(f"[cuda_graph] disabled, falling back to eager: {self.failed}")
            return
        self.graph, self.out, self.static, self.sig, self.bound_psi = graph, out, static, sig, psi
        self.captures += 1
        # eager 経路のキャッシュ (Graph と別プールの中間テンソル) を返して VRAM を空ける
        torch.cuda.empty_cache()
        self.capture_ms = round((time.perf_counter() - start) * 1000, 1)
        print(f"[cuda_graph] captured in {self.capture_ms} ms (verified identical to eager)")


class PendingDownload:
    """GPU から pinned メモリへの非同期コピー 1 枚分。wait() で完了を待って numpy を返す。

    待つのはコピー直後に記録したイベントだけ -- .cpu() (ストリーム全体の同期) だと、その後に
    同じストリームへ積まれた次フレームのカーネルの完了まで待ってしまう。別スレッドで待てば
    イベントループは次の要求を処理できる (chatbot_api.finish_deferred_frame)。
    """

    def __init__(self, host: torch.Tensor, event: "torch.cuda.Event"):
        self.host = host
        self.event = event

    def wait(self) -> np.ndarray:
        # event.synchronize() は Event(blocking=True) でも本番 (RTX 5070) では待機中にスピンし、
        # 待ちスレッド 3 本で約 1.5 コアを使っていた (2026-09-28、スレッド別 CPU 実測)。
        # query() と短い sleep で待つ (完了に気づく遅れは 0.5ms 程度)。
        while not self.event.query():
            time.sleep(0.0005)
        return self.host.numpy()


class ExpressionSet:
    def __init__(self, erst=None, es=None):
        if es is not None:
            self.e = copy.deepcopy(es.e)  # [:, :, :]
            self.r = copy.deepcopy(es.r)  # [:]
            self.s = copy.deepcopy(es.s)
            self.t = copy.deepcopy(es.t)
        elif erst is not None:
            self.e = erst[0]
            self.r = erst[1]
            self.s = erst[2]
            self.t = erst[3]
        else:
            # device 上で直接作る (CPU から .to すると毎フレーム同期コピーで CPU が GPU を待つ)
            self.e = torch.zeros((1, 21, 3), device=self.get_device())
            self.r = torch.Tensor([0, 0, 0])
            self.s = 0
            self.t = 0

    def div(self, value):
        self.e /= value
        self.r /= value
        self.s /= value
        self.t /= value

    def add(self, other):
        self.e += other.e
        self.r += other.r
        self.s += other.s
        self.t += other.t

    def sub(self, other):
        self.e -= other.e
        self.r -= other.r
        self.s -= other.s
        self.t -= other.t

    def mul(self, value):
        self.e *= value
        self.r *= value
        self.s *= value
        self.t *= value

    @staticmethod
    def get_device():
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"


def logging_time(original_fn):
    def wrapper_fn(*args, **kwargs):
        start_time = time.time()
        result = original_fn(*args, **kwargs)
        end_time = time.time()
        print("WorkingTime[{}]: {} sec".format(original_fn.__name__, end_time - start_time))
        return result

    return wrapper_fn


def save_exp_data(file_name: str, save_exp: ExpressionSet = None):
    if save_exp is None or not file_name:
        return file_name

    with open(os.path.join(EXP_OUTPUT_DIR, file_name + ".exp"), "wb") as f:
        dill.dump(save_exp, f)

    return file_name


def load_exp_data(self, file_name, ratio):
    file_list = [os.path.splitext(file)[0] for file in os.listdir(EXP_OUTPUT_DIR) if file.endswith('.exp')]
    with open(os.path.join(EXP_OUTPUT_DIR, file_name + ".exp"), 'rb') as f:
        es = dill.load(f)
    es.mul(ratio)
    return es


def handle_exp_data(code1, value1, code2, value2, code3, value3, code4, value4, code5, value5, add_exp=None):
    if add_exp is None:
        es = ExpressionSet()
    else:
        es = ExpressionSet(es=add_exp)

    codes = [code1, code2, code3, code4, code5]
    values = [value1, value2, value3, value4, value5]
    for i in range(5):
        idx = int(codes[i] / 10)
        r = codes[i] % 10
        es.e[0, idx, r] += values[i] * 0.001

    return es


def print_exp_data(cut_noise, exp=None):
    if exp is None:
        return exp

    cuted_list = []
    e = exp.exp * 1000
    for idx in range(21):
        for r in range(3):
            a = abs(e[0, idx, r])
            if (cut_noise < a): cuted_list.append((a, e[0, idx, r], idx * 10 + r))

    sorted_list = sorted(cuted_list, reverse=True, key=lambda item: item[0])
    print(f"sorted_list: {[[item[2], round(float(item[1]), 1)] for item in sorted_list]}")
    return exp


class Command:
    def __init__(self,
                 es: ExpressionSet,
                 change,
                 keep):
        self.es = es
        self.change = change
        self.keep = keep

