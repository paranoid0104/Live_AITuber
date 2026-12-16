"""BiRefNet background matting for the chatbot portrait server.

Replaces the frontend's soft-white chroma key (which punches holes in
near-white hair/highlights) with a semantic alpha mask computed server-side.

This class itself has no cache: `infer()` always runs the model. Frame-rate
management lives in the caller (ChatbotPortraitServer.pack_with_mask), which
reuses the most recent mask for up to BIREFNET_REUSE_FRAMES-1 frames between
inferences. A pose-keyed cache remains off the table: the idle/lip avatar
image can be swapped at runtime (PUT /debug/idle_avatar, via
ChatbotPortraitServer.set_idle_avatar), and pose alone
doesn't identify which avatar is active, so such a cache would keep serving
a mask shaped for the previous hair image indefinitely. The time-based reuse
self-corrects within a few frames and is explicitly invalidated on avatar
swaps.

Model choice: BiRefNet_lite @512 (~40-90ms) is fastest but doesn't resolve
thin gaps well -- e.g. twin-tails can leave the sliver of
background between a loose strand and the jaw fully opaque (white patch
bleeding through). BiRefNet_512x512 (despite the name, a larger swin-large
backbone, ~85-140ms @512) correctly cuts that gap with no regression on
gap-free avatars, so it's the default; BIREFNET_MODEL_ID can still override
it for a leaner deployment where such thin gaps don't matter.

Env:
    BIREFNET_ENABLED       "1" to create the matting model (read by chatbot_api)
    BIREFNET_ASYNC         "1" (default) to run inference on a background
                           worker (AsyncBiRefNetMatting): frames use the
                           latest completed mask immediately and never wait.
                           Pair with BIREFNET_DEVICE=cuda:1 to fully offload
                           matting from the render GPU. (read by chatbot_api)
    BIREFNET_REUSE_FRAMES  sync mode only: infer once per N frames, reuse the
                           mask otherwise (default 2, "1" = every frame; read
                           by chatbot_api, runtime-tunable via PUT
                           /debug/birefnet)
    BIREFNET_DEVICE     e.g. "cuda:0" / "cuda:1" (default "cuda:0")
    BIREFNET_MODEL_ID   HF repo id (default "ZhengPeng7/BiRefNet_512x512")
    BIREFNET_FP16       "1" (default) to run in half precision
    BIREFNET_INPUT_SIZE model input size (default 512; frames are 512)
"""

from __future__ import annotations

import os
import threading
import time
import traceback

import cv2
import numpy as np

DEFAULT_MODEL_ID = "ZhengPeng7/BiRefNet_512x512"
# trust_remote_code でモデル側の Python も実行するので、確認済みの版に固定する
# (BIREFNET_MODEL_ID で別のモデルを指定したときは固定しない)。
DEFAULT_MODEL_REVISION = "678c37f9158280a2b3000b566ecd12bfbfd1a09c"
# マスクは64x64 flow由来の低周波情報なので、幅256への縮小でも視覚劣化はない。
MASK_PACK_WIDTH = 256

# TensorRT fp16 エンジン (tools/build_birefnet_trt.py で生成、固定 512 入出力)。
TRT_ENGINE_NAME = "birefnet_512_fp16.engine"
TRT_INPUT_SIZE = 512


def _to_host(tensor) -> np.ndarray:
    """GPU テンソルを numpy に落とす。.cpu() はストリーム同期で、RTX 5070 では待つ間スピンして
    CPU を食っていた (ワーカー 1 本で約 40%、2026-09-28 のスレッド別実測)。pinned への非同期コピーの
    完了を、イベントの問い合わせと短い sleep で待つ (live_portrait_inferencer.PendingDownload と同じ方式)。
    イベントは今のストリーム (TRT 経路なら専用ストリーム) に積まれるので、推論の完了も含めて待てる。
    """
    import torch

    if not tensor.is_cuda:
        return tensor.numpy()
    host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    event = torch.cuda.Event()
    event.record()
    while not event.query():
        time.sleep(0.0005)
    return host.numpy()


def pack_frame_with_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pack RGB frame and its mask (downsized to MASK_PACK_WIDTH) side by side
    into one (H, W + MASK_PACK_WIDTH, 3) image."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    small_mask = cv2.resize(mask, (MASK_PACK_WIDTH, mask.shape[0]), interpolation=cv2.INTER_AREA)
    return np.concatenate([image, np.repeat(small_mask[..., None], 3, axis=2)], axis=1)


def whiten_background(frame_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """背景を白に置き換えたフレームを返す (縁の半透明画素は、混ざった背景色の分だけ白へ寄せる)。

    縁の de-fringe (composite_frame_with_alpha とフロントの applyServerAlphaMask) は「背景は白」を
    前提に元の色を逆算するので、灰色や写真の背景のままだと縁が黒ずむ。ここで白い背景の上の絵に
    直しておけば、どちらの式もそのまま使える。背景色は近くの背景画素の平均 (元から白なら無変化)。
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    background = mask == 0
    if not background.any():
        return frame_rgb
    # 背景色はなだらかに変わる前提で、4 画素おきに拾って見積もる
    weight = background[::4, ::4].astype(np.float32)
    small = cv2.resize(frame_rgb[::4, ::4] * weight[..., None], (64, 64), interpolation=cv2.INTER_AREA)
    small_weight = cv2.resize(weight, (64, 64), interpolation=cv2.INTER_AREA)
    total = cv2.GaussianBlur(small_weight, (15, 15), 0)[..., None]
    # 近くに背景画素が無い場所は白とみなす (補正なし)
    local = np.where(total > 1e-3, cv2.GaussianBlur(small, (15, 15), 0) / np.maximum(total, 1e-3), 255.0)

    out = frame_rgb.copy()
    out[background] = 255
    rows, cols = np.nonzero((mask > 0) & (mask < 255))
    if rows.size:
        height, width = mask.shape
        bg = local[rows * 64 // height, cols * 64 // width]
        transparency = 1.0 - mask[rows, cols].astype(np.float32)[:, None] / 255.0
        mixed = frame_rgb[rows, cols] + (255.0 - bg) * transparency
        out[rows, cols] = np.clip(mixed, 0.0, 255.0).round().astype(np.uint8)
    return out


def composite_frame_with_alpha(
    frame_rgb: np.ndarray, mask: np.ndarray, defringe: bool = True
) -> np.ndarray:
    """RGB フレームとマスクを (H, W, 4) の RGBA に合成する。

    pack_frame_with_mask (マスクを右に連結する packed 形式) は JPEG 用 --
    JPEG はアルファを持てないのでこの形で運んでフロントの JS ループで
    乗算していた。PNG はアルファチャンネルをそのまま持てるので、ここで
    サーバ側に焼き込む方が正確 (フロントは JPEG 圧縮で壊れた画素に
    de-fringe をかけていた) かつ軽い (512x512x4 RGBA は 768x512x3 packed
    よりペイロードが小さい。実測: packed PNG 1153KB vs RGBA PNG 1025KB)。

    defringe=True (既定) では部分アルファ画素 (0 < a < 255) について、
    入力 RGB を「白背景の上で src*a + 255*(1-a) として合成済み」とみなし
    src を逆算する (フロント canvasDraw.ts の applyServerAlphaMask と同じ式
    だが、そちらは uint8 近似 + JPEG 劣化後の画素に適用していたため精度が
    低かった。ここは float32 かつ可逆な入力に対して行うので正確)。
    a=0 の画素は逆算がゼロ除算になる (かつ見えないので無意味) ため RGB に
    触れず、a=255 の画素もそのまま (乗算の必要がない) にする。
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    height, width = frame_rgb.shape[:2]
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., 3] = mask

    if not defringe:
        rgba[..., :3] = frame_rgb
        return rgba

    # 逆算は部分アルファ画素だけで行う。全画素を float32 に起こすと 512x512 で
    # 8ms 掛かるのに対し、実際に対象となるのは数千画素しかない (実測: 半透明
    # 6,200px / 262,144px)。ゼロ除算になる a=0 もここで自然に除外される。
    rgba[..., :3] = frame_rgb
    rows, cols = np.nonzero((mask > 0) & (mask < 255))
    if rows.size:
        alpha = mask[rows, cols].astype(np.float32)[:, None] / 255.0
        src = (frame_rgb[rows, cols].astype(np.float32) - 255.0 * (1.0 - alpha)) / alpha
        rgba[rows, cols, :3] = np.clip(src, 0.0, 255.0).round().astype(np.uint8)
    return rgba


class BiRefNetMatting:
    """Synchronous BiRefNet background matting. No cache: every call re-infers."""

    def __init__(
        self,
        device: str | None = None,
        model_id: str | None = None,
        fp16: bool | None = None,
        input_size: int | None = None,
        autoload: bool = True,
    ):
        self.device = device or os.environ.get("BIREFNET_DEVICE", "cuda:0")
        self.model_id = model_id or os.environ.get("BIREFNET_MODEL_ID", DEFAULT_MODEL_ID)
        if fp16 is None:
            fp16 = os.environ.get("BIREFNET_FP16", "1").strip().lower() in ("1", "true", "yes", "on")
        self.fp16 = fp16
        self.input_size = int(input_size or os.environ.get("BIREFNET_INPUT_SIZE", "512"))

        self.enabled = True
        self._model = None
        self._mean = None
        self._std = None

        # TensorRT fp16 エンジン (tools/build_birefnet_trt.py で生成)。
        # 実測 2026-08-20 RTX 5070: PyTorch fp16 37.3ms -> TRT 14.7ms (2.54x)、
        # マスクは PyTorch とほぼ一致 (IoU 0.9997 / mean|diff| 0.04 / max 11)。
        # 無ければ PyTorch 経路のまま動く。BIREFNET_TRT=0 で明示的に無効化できる。
        self._trt_runner = None
        self._trt_unavailable = False

        # 推論専用の CUDA ストリーム (_load_model で作る)。None なら既定ストリーム。
        self._stream = None

        self.stats_infer_count = 0
        self.stats_last_infer_ms = 0.0

        if autoload:
            self._load_model()

    # -- model ---------------------------------------------------------------

    def _load_model(self) -> None:
        import torch

        if self.device.startswith("cuda"):
            index = int(self.device.split(":")[1]) if ":" in self.device else 0
            available = torch.cuda.device_count()
            if index >= available:
                fallback = "cuda:0" if available > 0 else "cpu"
                print(
                    f"[birefnet] device {self.device} not visible"
                    f" (cuda count={available}), falling back to {fallback}"
                )
                self.device = fallback

        self.fp16 = self.fp16 and self.device.startswith("cuda")
        # TensorRT エンジンがあれば PyTorch の重みは使わないので読み込まない (VRAM 約 440MB と準備時間の節約)
        if self._load_trt_runner() is None:
            from transformers import AutoModelForImageSegmentation

            model = AutoModelForImageSegmentation.from_pretrained(
                self.model_id,
                revision=DEFAULT_MODEL_REVISION if self.model_id == DEFAULT_MODEL_ID else None,
                trust_remote_code=True,
                # 省略すると読み込み中だけ torch の既定 dtype が (プロセス全体で) float16 になり、
                # 同時に走っている顔の描画を壊す。半精度化は下の half() で行う。
                dtype=torch.float32,
            )
            model.eval()
            if self.fp16:
                model.half()
            model.to(self.device)
            self._model = model
        dtype = torch.float16 if self.fp16 else torch.float32
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=dtype).view(1, 3, 1, 1)
        # LivePortrait と同じ既定ストリームに積むと、推論 1 回分 (~15ms) のカーネル列が
        # 描画の途中に丸ごと割り込み、その後ろの描画カーネルが全部待たされる
        # (2026-09-28 実測: render p50 26.7ms / p90 38.4ms、BiRefNet 停止時は p90 27.2ms)。
        # 専用ストリームなら両者のカーネルが GPU 上で並行に進む。BIREFNET_SIDE_STREAM=0 で従来動作。
        if self.device.startswith("cuda") and os.environ.get(
            "BIREFNET_SIDE_STREAM", "1"
        ).strip().lower() not in ("0", "false", "off"):
            self._stream = torch.cuda.Stream(device=self.device)
            # 重み・mean/std の転送 (既定ストリーム) を追い越さない
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        print(
            f"[birefnet] loaded {self.model_id} on {self.device} fp16={self.fp16}"
            f" tensorrt={self._trt_runner is not None} side_stream={self._stream is not None}"
        )

    def _load_trt_runner(self):
        """TensorRT fp16 エンジンを遅延ロードする。

        使えない理由 (BIREFNET_TRT=0 / エンジン欠如 / 入力サイズ不一致 / ロード失敗) は
        1 度だけ報告して、以後は PyTorch 経路に固定する。
        """
        if self._trt_runner is not None or self._trt_unavailable:
            return self._trt_runner
        if not self.device.startswith("cuda"):
            self._trt_unavailable = True
            return None
        if os.environ.get("BIREFNET_TRT", "1").strip().lower() in ("0", "false", "off"):
            print("[birefnet] TensorRT disabled by BIREFNET_TRT; using PyTorch.")
            self._trt_unavailable = True
            return None
        if self.model_id != DEFAULT_MODEL_ID:
            print(f"[birefnet] the TensorRT engine is built from {DEFAULT_MODEL_ID}; using PyTorch for {self.model_id}.")
            self._trt_unavailable = True
            return None
        if self.input_size != TRT_INPUT_SIZE:
            print(f"[birefnet] input_size={self.input_size} != engine {TRT_INPUT_SIZE}; using PyTorch.")
            self._trt_unavailable = True
            return None
        engine_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tools", "onnx_tensorrt", "engine_mixed", TRT_ENGINE_NAME,
        )
        if not os.path.exists(engine_path):
            print(f"[birefnet] TensorRT engine not found ({engine_path}); using PyTorch."
                  " Build it with tools/build_birefnet_trt.py")
            self._trt_unavailable = True
            return None
        try:
            import tensorrt as trt
            from modules.live_portrait.tensorrt_hybrid import TensorRTEngineRunner
            # ASPP decoder の masked DeformConv は標準プラグインを登録してからでないと
            # deserialize できない (未登録だと ModulatedDeformConv2d plugin not found)。
            trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.ERROR), "")
            self._trt_runner = TensorRTEngineRunner(engine_path)
            print(f"[birefnet] TensorRT engine loaded: {engine_path}")
        except Exception as exc:
            print(f"[birefnet] TensorRT engine load failed ({exc}); using PyTorch.")
            self._trt_unavailable = True
        return self._trt_runner

    def infer(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Run BiRefNet on an RGB uint8 frame, return a uint8 mask at frame size.

        Always recomputes -- there is no cache to invalidate when the
        underlying avatar image changes.
        """
        import torch

        start = time.perf_counter()
        height, width = frame_rgb.shape[:2]
        runner = self._load_trt_runner()
        # 専用ストリームは TensorRT 経路だけ。PyTorch 経路の DeformableConv2d (torchvision
        # deform_conv2d) は現在のストリームを無視して既定ストリームで走るため、専用ストリームだと
        # 前段を待たずに読んでマスクが壊れる (2026-09-28 実測、ASPP で差 9.45 / マスク差 255)。
        # stream(None) は何もしない。末尾の _to_host はこのストリームだけを待つ。
        stream = self._stream if runner is not None else None
        with torch.inference_mode(), torch.cuda.stream(stream):
            frame_t = torch.from_numpy(np.ascontiguousarray(frame_rgb))
            if self.device.startswith("cuda"):
                # pageable からの .to() は同期コピー (ストリーム同期付き) で、5070 では待つ間スピンする
                frame_t = frame_t.pin_memory()
            t = frame_t.to(self.device, non_blocking=True)
            t = t.permute(2, 0, 1).unsqueeze(0)
            t = t.to(self._mean.dtype) / 255.0
            if (height, width) != (self.input_size, self.input_size):
                t = torch.nn.functional.interpolate(
                    t, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
                )
            t = (t - self._mean) / self._std
            if runner is not None:
                # エンジンは fp32 入出力で固定 512。sigmoid までグラフに含まれている。
                mask = runner(t.float())[0].float()
                if mask.shape[-2:] != (height, width):
                    mask = torch.nn.functional.interpolate(
                        mask, size=(height, width), mode="bilinear", align_corners=False
                    )
                result = _to_host((mask[0, 0].clamp(0, 1) * 255.0).round().byte())
                self.stats_infer_count += 1
                self.stats_last_infer_ms = (time.perf_counter() - start) * 1000.0
                return result
            preds = self._model(t)
            pred = preds[-1] if isinstance(preds, (list, tuple)) else preds
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]
            mask = pred.sigmoid().float()
            if mask.shape[-2:] != (height, width):
                mask = torch.nn.functional.interpolate(
                    mask, size=(height, width), mode="bilinear", align_corners=False
                )
            result = _to_host((mask[0, 0].clamp(0, 1) * 255.0).round().byte())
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
            "device": self.device,
            "model_id": self.model_id,
            "fp16": self.fp16,
            "tensorrt": self._trt_runner is not None,
            "input_size": self.input_size,
            "infer_count": self.stats_infer_count,
            "last_infer_ms": round(self.stats_last_infer_ms, 2),
        }


class AsyncBiRefNetMatting:
    """Background-refreshed matting: frames never wait for BiRefNet.

    One or more worker threads continuously infer the mask for the newest
    submitted frame (intermediate frames are skipped); get_mask() returns the
    most recently completed mask immediately.

    With a single worker the mask refresh rate is bounded by one inference
    (~65-135ms on the render GPU under live load). Passing extra BiRefNet
    instances (BIREFNET_WORKERS=2) pipelines inferences ping-pong style:
    while worker 0 is mid-inference, worker 1 picks up the next frame, so the
    mask refresh interval approaches half the single-inference latency. The
    latency of any one mask is unchanged -- only its freshness improves.
    Completion order is guarded by a submission sequence number so a slower,
    older inference never overwrites a newer completed mask.

    Cold start (no mask yet) and shape changes block the caller until a worker
    has finished the mask for that frame (None if that inference failed).
    invalidate() (avatar swaps) drops the cached mask so the next get_mask()
    blocks for a fresh one instead of serving a mask shaped for the previous
    avatar; the sequence guard also rejects any in-flight result from before
    the swap.

    Inference only ever runs on the worker threads. cudnn.benchmark keeps its
    per-layer measurements per thread, and taking them while the face is being
    rendered on the same GPU costs ~20 s: pass warm_frame to have every worker
    do that before the constructor returns, and never call infer() from the
    render thread.
    """

    def __init__(
        self,
        matting: BiRefNetMatting,
        extra: list[BiRefNetMatting] | None = None,
        warm_frame: np.ndarray | None = None,
    ):
        self.mattings = [matting] + list(extra or [])
        self.matting = matting  # instance 0; kept for device/model introspection
        # 推論完了から次の推論開始までの最小間隔。TensorRT 化で 1 推論が 250ms から
        # 19ms になった結果、ワーカーがほぼ毎フレーム走って GPU を埋め、LivePortrait の
        # render が 24 -> 32ms に悪化し配信 fps が 28 -> 23.8 に落ちた (2026-08-20 実測)。
        # マスクの鮮度より配信 fps を優先するためのスロットル。0 で無効。
        self._min_interval = max(0.0, float(os.environ.get("BIREFNET_MIN_INTERVAL_MS", "100"))) / 1000.0
        self._last_done = 0.0
        self._state_lock = threading.Condition()
        self._new_frame = threading.Event()
        self._pending: tuple[int, np.ndarray] | None = None
        self._mask: np.ndarray | None = None
        self._mask_seq = 0
        self._submit_seq = 0
        self._failed_seq = 0
        self._warm_frame = warm_frame
        self._warmed = 0
        self._warm_error: Exception | None = None
        self._threads = []
        for index in range(len(self.mattings)):
            thread = threading.Thread(
                target=self._loop, args=(index,), daemon=True, name=f"birefnet-async-{index}"
            )
            thread.start()
            self._threads.append(thread)
        if warm_frame is not None:
            with self._state_lock:
                self._state_lock.wait_for(
                    lambda: self._warm_error is not None or self._warmed == len(self.mattings)
                )
            if self._warm_error is not None:
                raise self._warm_error

    def get_mask(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        with self._state_lock:
            self._submit_seq += 1
            seq = self._submit_seq
            self._pending = (seq, frame_rgb)
        self._new_frame.set()

        def fits(mask: np.ndarray | None) -> bool:
            return mask is not None and mask.shape == frame_rgb.shape[:2]

        mask = self._mask
        if not fits(mask):
            with self._state_lock:
                self._state_lock.wait_for(lambda: fits(self._mask) or self._failed_seq >= seq)
                mask = self._mask
        return mask if fits(mask) else None

    def invalidate(self) -> None:
        with self._state_lock:
            self._mask = None
            # reject in-flight results submitted before the swap
            self._mask_seq = self._submit_seq

    def _loop(self, index: int) -> None:
        matting = self.mattings[index]
        if self._warm_frame is not None:
            error = None
            try:
                matting.infer(self._warm_frame)
            except Exception as exc:
                error = exc
            with self._state_lock:
                self._warmed += 1
                self._warm_error = self._warm_error or error
                self._state_lock.notify_all()
            if error is not None:
                return
        while True:
            self._new_frame.wait()
            # スロットル。ここで待つのは _pending を取り出す前なので、待っている間に
            # 届いたフレームで _pending が上書きされ、常に最新フレームを推論できる。
            # マスクがまだ無いときは描画側が待っているので、すぐ推論する。
            if self._min_interval > 0.0 and self._mask is not None:
                remaining = self._min_interval - (time.perf_counter() - self._last_done)
                if remaining > 0.0:
                    time.sleep(remaining)
            with self._state_lock:
                item = self._pending
                self._pending = None
                self._new_frame.clear()
            if item is None:
                continue
            seq, frame = item
            try:
                mask = matting.infer(frame)
                self._last_done = time.perf_counter()
            except Exception:
                print("[birefnet] async worker inference failed:")
                traceback.print_exc()
                with self._state_lock:
                    self._failed_seq = max(self._failed_seq, seq)
                    self._state_lock.notify_all()
                continue
            with self._state_lock:
                if seq > self._mask_seq:
                    self._mask = mask
                    self._mask_seq = seq
                    self._state_lock.notify_all()

    def stats(self) -> dict:
        merged = self.mattings[0].stats()
        merged["infer_count"] = sum(m.stats_infer_count for m in self.mattings)
        merged["last_infer_ms"] = round(
            max(m.stats_last_infer_ms for m in self.mattings), 2
        )
        return {
            "async": True,
            "workers": len(self.mattings),
            "min_interval_ms": round(self._min_interval * 1000.0, 1),
            **merged,
        }
