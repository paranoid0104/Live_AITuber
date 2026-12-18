"""u2netp per-frame TensorRT background matting for the chatbot portrait server.

A third alpha source alongside birefnet_matting.py (sync/async BiRefNet) and
hybrid_alpha.py (warped source alpha). Where hybrid_alpha avoids per-frame
inference by warping a once-computed source alpha through the LivePortrait
dense flow, this module runs a *real* per-frame inference -- but on a much
smaller model (u2netp, 320x320 input) via a pre-built TensorRT engine, so the
cost stays low enough (~5ms, 2026-08 bench on RTX 5070/sm_120) to pay every
frame. No flow-warp artifacts, no seedfill/gate tuning: whatever the model
says, this frame, is the mask.

fp32 is mandatory. The fp16-built engine (u2netp_fp16_sm120.engine) was
benched and produces numerically broken output -- values far outside [0,1]
(observed range approx +-512) instead of a sigmoid mask. Only the fp32
engine (u2netp_fp32_sm120.engine) is safe to load; there is no fp16 knob
here on purpose.

The ONNX graph already applies sigmoid to its outputs, so infer() does not
apply any additional activation -- just clamp(0, 1) as a numerical safety
net. u2netp has 7 side outputs (deep supervision); the first one (engine
output index 0, i.e. the first OUTPUT tensor after the single INPUT) is the
final full-resolution mask -- the other 6 are coarser deep-supervision heads
that this module never reads.

Input/output contract matches BiRefNetMatting.infer(): a (H, W, 3) uint8 RGB
frame in, a (H, W) uint8 mask out, so chatbot_api.py can select either
backend behind the same call shape.

Inference runs at 320 because that is where the model works: benched at
352 the right twin-tail already disappears and by 416 only the face
survives, on both a static 512 engine and a dynamic one, so this is the
model's scale sensitivity rather than an export problem. The 320 -> 512
bilinear upscale that follows softens hair edges, so the mask is refined
with a guided filter using the frame's own luma as guide -- the edges snap
back onto the image's edges. It runs on the GPU alongside the upscale and
measured free (9.45ms -> 9.01ms end to end, i.e. inside the noise).

Env:
    U2NETP_MATTING   "1" to construct this backend at all (read by
                     chatbot_api; this module itself reads no env vars).
                     Combined with BIREFNET_ENABLED it decides whether
                     BiRefNet stays resident for live A/B -- see
                     chatbot_api's init.
    U2NETP_GUIDED    "0" to skip the guided-filter refinement (default on)
    U2NETP_GUIDED_RADIUS  box radius in px, default 8
    U2NETP_GUIDED_EPS     regularisation, default 1e-4 (larger = smoother)
    U2NETP_WHITE_PRIOR    "0" to skip the white-background prior (default on)
    U2NETP_OPAQUE_BELOW   min(R,G,B) under this is pinned opaque, default 235
    U2NETP_WHITE_AT       min(R,G,B) at/over this counts as background-coloured,
                          default 250
    U2NETP_MAX_ENCLOSED   largest enclosed white island to cut, px, default 6000
    U2NETP_ENCLOSED_DOUBT only cut islands whose mean alpha is under this,
                          default 0.97

The white-background prior exists because the model alone is wrong in two
directions on a white-background avatar. Measured on one test avatar: 6.6% of the genuinely
dark hair pixels came back under alpha 0.9 (a see-through ponytail), and
the small gaps between the twin-tails and the neck -- 145 to 327px, so 6
to 11px across at the 320 the model actually sees -- stayed fully opaque.
Since this背景 is pure white (253-255), a non-white pixel can never be
background, and a white island enclosed by the subject can only be
background trapped behind hair. Pinning those two cases fixed the hair
(10929 translucent px -> 0) and cut all the trapped gaps, while the white
collar survived on every avatar.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

# 320 入力 -> 512 出力(飽和1回のbilinear拡大)。ベンチ済みの既定値。
INPUT_SIZE = 320
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GUIDED_RADIUS = 8
GUIDED_EPS = 1e-4
OPAQUE_BELOW = 235      # min(R,G,B) がこれ未満なら実体 (背景は純白なのであり得ない)
WHITE_AT = 250          # min(R,G,B) がこれ以上なら背景色
MAX_ENCLOSED = 6000     # これより大きい白島は被写体扱い (襟や白シャツを守る)
ENCLOSED_DOUBT = 0.97   # モデルが確信している白島は切らない
DEFAULT_ENGINE_PATH = Path(__file__).resolve().parent / "models" / "u2net" / "u2netp_fp32_sm120.engine"


def apply_white_prior(frame_rgb: np.ndarray, alpha: np.ndarray, *,
                      opaque_below: int = OPAQUE_BELOW, white_at: int = WHITE_AT,
                      max_enclosed: int = MAX_ENCLOSED,
                      enclosed_doubt: float = ENCLOSED_DOUBT) -> np.ndarray:
    """純白背景という既知事実でモデルの取りこぼしを直す (float32 0..1 in/out)。

    1. 非白画素は背景になり得ないので不透明に固定 (髪の内部が透けるのを防ぐ)。
    2. フレーム端に接しない白島は髪に囲まれた背景なので抜く。ただし面積が大きい
       もの (襟・白シャツ) と、モデルが被写体だと確信しているものは残す。
    """
    import cv2

    # 全画素走査は最小限にする。ラベルごとに 512^2 の boolean マスクを作ると +12ms、
    # 全画素 bincount でも +5ms 掛かったので、候補は stats のバウンディングボックス
    # だけで絞り込み、平均アルファも各候補の bbox 内でしか計算しない。
    whiteness = cv2.min(cv2.min(frame_rgb[:, :, 0], frame_rgb[:, :, 1]), frame_rgb[:, :, 2])
    out = alpha.copy()
    out[whiteness < opaque_below] = 1.0

    _, white = cv2.threshold(whiteness, white_at - 1, 1, cv2.THRESH_BINARY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    if count <= 1:
        return out

    height, width = whiteness.shape
    area_scale = height * width / 512**2  # しきい値は 512x512 での画素数。Image Restoration がオンなら 1024
    areas = stats[:, cv2.CC_STAT_AREA]
    left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    box_w, box_h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    candidates = np.nonzero(
        (left > 0) & (top > 0)                       # 外周に繋がる白は通常の背景、
        & (left + box_w < width)                     # モデルの判定に任せる
        & (top + box_h < height)
        & (areas >= 40 * area_scale) & (areas <= max_enclosed * area_scale)
    )[0]

    for index in candidates:
        if index == 0:
            continue
        y0, y1 = top[index], top[index] + box_h[index]
        x0, x1 = left[index], left[index] + box_w[index]
        region = labels[y0:y1, x0:x1] == index
        if float(alpha[y0:y1, x0:x1][region].mean()) < enclosed_doubt:
            out[y0:y1, x0:x1][region] = 0.0
    return out


def _box(x, radius: int):
    """半径 radius の箱平均。conv ではなく avg_pool2d で 1 発。"""
    import torch.nn.functional as F

    return F.avg_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius,
                        count_include_pad=False)


def _guided_filter(guide, src, radius: int, eps: float):
    """He et al. のガイデッドフィルタ (単チャンネル)。guide/src とも (1,1,H,W) の 0..1。"""
    mean_g = _box(guide, radius)
    mean_s = _box(src, radius)
    cov = _box(guide * src, radius) - mean_g * mean_s
    var = _box(guide * guide, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return _box(a, radius) * guide + _box(b, radius)


class U2NetPMatting:
    """Synchronous per-frame u2netp matting via a pre-built TensorRT engine.

    No cache: every call to infer() re-runs the model, same contract as
    BiRefNetMatting. Frame-rate is already cheap enough (~5ms) that the
    caller doesn't need a reuse/async layer on top.
    """

    def __init__(self, engine_path: str | Path | None = None, device: str = "cuda:0"):
        self.device = device
        self.engine_path = Path(engine_path) if engine_path else DEFAULT_ENGINE_PATH
        if not self.engine_path.exists():
            raise FileNotFoundError(f"u2netp TensorRT engine not found: {self.engine_path}")

        self.input_size = INPUT_SIZE
        self.enabled = True
        self.stats_infer_count = 0
        self.stats_last_infer_ms = 0.0
        self.guided = os.environ.get("U2NETP_GUIDED", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        self.guided_radius = int(os.environ.get("U2NETP_GUIDED_RADIUS", str(GUIDED_RADIUS)))
        self.guided_eps = float(os.environ.get("U2NETP_GUIDED_EPS", str(GUIDED_EPS)))
        self.white_prior = os.environ.get("U2NETP_WHITE_PRIOR", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        self.opaque_below = int(os.environ.get("U2NETP_OPAQUE_BELOW", str(OPAQUE_BELOW)))
        self.white_at = int(os.environ.get("U2NETP_WHITE_AT", str(WHITE_AT)))
        self.max_enclosed = int(os.environ.get("U2NETP_MAX_ENCLOSED", str(MAX_ENCLOSED)))
        self.enclosed_doubt = float(os.environ.get("U2NETP_ENCLOSED_DOUBT", str(ENCLOSED_DOUBT)))

        self._runner = None
        self._mean = None
        self._std = None
        self._load_engine()

    # -- model ---------------------------------------------------------------

    def _load_engine(self) -> None:
        import torch

        # tensorrt_hybrid.TensorRTEngineRunner を再利用: deserialize -> execution
        # context -> set_tensor_address -> execute_async_v3 は LivePortrait の
        # TRT 化と同じパターンなので車輪の再発明をしない。
        from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner

        with torch.cuda.device(self.device):
            self._runner = TensorRTEngineRunner(self.engine_path)

        dtype = torch.float32
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device, dtype=dtype).view(1, 3, 1, 1)
        print(f"[u2netp] loaded {self.engine_path.name} on {self.device}")

    def infer(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Run u2netp on an RGB uint8 frame, return a uint8 mask at frame size.

        Always recomputes -- there is no cache to invalidate when the
        underlying avatar image changes.
        """
        import torch

        start = time.perf_counter()
        height, width = frame_rgb.shape[:2]
        with torch.inference_mode():
            frame = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(self.device)
            frame = frame.permute(2, 0, 1).unsqueeze(0).float() / 255.0
            t = frame
            if (height, width) != (self.input_size, self.input_size):
                t = torch.nn.functional.interpolate(t, size=(self.input_size, self.input_size), mode="area")
            t = (t - self._mean) / self._std
            outputs = self._runner(t)
            # 出力7本(deep supervision)の先頭が最終フル解像度マスク。ONNX側で
            # 既にsigmoid適用済みなので追加の正規化はしない(clampは数値保険)。
            pred = outputs[0]
            if pred.shape[-2:] != (height, width):
                pred = torch.nn.functional.interpolate(
                    pred, size=(height, width), mode="bilinear", align_corners=False
                )
            pred = pred.clamp(0, 1)
            if self.guided:
                # 320 からの拡大でなまった輪郭を、フレーム自身の輝度をガイドに
                # 引き戻す。GPU 上の box filter だけなので実測コストは誤差内。
                luma = (0.299 * frame[:, 0:1] + 0.587 * frame[:, 1:2] + 0.114 * frame[:, 2:3])
                pred = _guided_filter(luma, pred, self.guided_radius, self.guided_eps).clamp(0, 1)
            mask = pred[0, 0]
            if self.white_prior:
                mask = mask.cpu().numpy()
                mask = apply_white_prior(
                    frame_rgb, mask,
                    opaque_below=self.opaque_below, white_at=self.white_at,
                    max_enclosed=self.max_enclosed, enclosed_doubt=self.enclosed_doubt,
                )
                result = (mask * 255.0).round().astype(np.uint8)
            else:
                result = (mask * 255.0).round().byte().cpu().numpy()
        self.stats_infer_count += 1
        self.stats_last_infer_ms = (time.perf_counter() - start) * 1000.0
        return result

    def warm(self, frame_rgb: np.ndarray) -> None:
        """Run one throwaway inference at boot to trigger CUDA kernel warmup."""
        self.infer(frame_rgb)

    # -- introspection -----------------------------------------------------------

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "backend": "u2netp_trt",
            "device": self.device,
            "engine": str(self.engine_path),
            "input_size": self.input_size,
            "guided": self.guided,
            "guided_radius": self.guided_radius,
            "guided_eps": self.guided_eps,
            "white_prior": self.white_prior,
            "infer_count": self.stats_infer_count,
            "last_infer_ms": round(self.stats_last_infer_ms, 2),
        }
