# -*- coding: utf-8 -*-
"""hybrid_alpha.py — ワープアルファ×白キーのハイブリッドマッティング。

毎フレーム BiRefNet を回す代わりに、アバター切替時に一度だけ計算したソース
アルファを LivePortrait の dense flow (edit_expression が捨てていた
deformation) でワープし、erode/dilate ゲート + 帯域のみの白キーで合成アルファ
を作る。paste-back 領域外 (mask_ori が 0 に近い画素) はレンダー結果がソース
画像そのものなので、ソースアルファをそのまま使う。

ソースアルファの入手元は2通り (compute_src_alpha / load_avatar_alpha):
手作業で切り抜いた RGBA PNG (PNG のアバター等) があればそれを
優先し、無ければ従来通り BiRefNet 推定にフォールバックする。手作業 PNG の方が
推定より遥かに正確 (肩の削れ・毛先の潰れが無い) なうえ、BiRefNet 自体を
ロードしなくて済む (VRAM 節約)。

プロトタイプ検証: 全ポーズ IoU 0.95-0.98 (scratchpad/verify_warp_alpha.py,
verify_hybrid_alpha.py)。白キーのセマンティクスはフロントの
applySoftWhiteKey (canvasDraw.ts) と一致させてある (high=252 固定)。

シードフィル方式 (HYBRID_ALPHA_SEEDFILL=1) は帯域判定そのものを置き換える。
BiRefNet マスクは「どの白領域が背景か」を決めるシードの供給だけに使い、輪郭は
フレームの画素連結で決める。BiRefNet が肩を最大 15px 削る問題 (2026-07-18 実測)
と、外周 Flood Fill が髪に囲まれた閉領域を抜けない問題の両方を回避できる。

Env:
    HYBRID_ALPHA_RADIUS    erode/dilate ゲートの半径 px (既定 12)
    HYBRID_ALPHA_KEY_BAND  白キーのランプ帯域 (既定 40)
    HYBRID_ALPHA_SEEDFILL  1 でシードフィル方式 (既定 0 = 従来のゲート方式)
    HYBRID_ALPHA_WHITE_MIN シードフィルが背景候補とする明度 (既定 240)
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

KEY_HIGH = 252.0
DEFAULT_RADIUS = 12
DEFAULT_KEY_BAND = 40.0
DEFAULT_WHITE_MIN = 240   # シードフィルが背景候補として連結する明度の下限
SEED_EDGE_BAND = 2        # 背景との境界から数えて白キーに委ねる px 数
SEED_MIN_REGION = 40      # これ未満の白領域はシードにしない (ノイズ除け)


def _default_radius() -> int:
    return int(os.environ.get("HYBRID_ALPHA_RADIUS", str(DEFAULT_RADIUS)))


def _default_key_band() -> float:
    return float(os.environ.get("HYBRID_ALPHA_KEY_BAND", str(DEFAULT_KEY_BAND)))


def _seedfill_enabled() -> bool:
    return os.environ.get("HYBRID_ALPHA_SEEDFILL", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _white_min() -> int:
    return int(os.environ.get("HYBRID_ALPHA_WHITE_MIN", str(DEFAULT_WHITE_MIN)))


def _whiteness(rgb: np.ndarray) -> np.ndarray:
    # numpy の min(axis=2) は 512x512 で 3.8ms かかる。cv2 のペアワイズ min は 0.4ms。
    return cv2.min(cv2.min(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])


def _white_regions(whiteness: np.ndarray) -> tuple[np.ndarray, int]:
    _, white = cv2.threshold(whiteness, _white_min() - 1, 1, cv2.THRESH_BINARY)
    count, labels = cv2.connectedComponents(white, connectivity=8)
    return labels, count


def build_bg_seeds(src_rgb: np.ndarray, src_alpha: np.ndarray) -> list[tuple[int, int]]:
    """ソース画像の白領域のうち BiRefNet が背景と判定したものを列挙し、各領域の
    最深部 (距離変換の最大点) をシードにする。外周の背景に加えて、髪に囲まれた
    閉領域 (ツインテールの隙間) もここで拾えるので、外周 Flood Fill と違って
    閉領域を取り残さない。"""
    labels, count = _white_regions(_whiteness(src_rgb))
    seeds: list[tuple[int, int, int]] = []
    for index in range(1, count):
        region = labels == index
        area = int(region.sum())
        if area < SEED_MIN_REGION or src_alpha[region].mean() > 0.5:
            continue
        dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(dist.argmax()), dist.shape)
        seeds.append((int(x), int(y), area))
    seeds.sort(key=lambda seed: -seed[2])
    return [(x, y) for x, y, _ in seeds]


def seedfill_mask(frame_rgb: np.ndarray, seeds: list[tuple[int, int]],
                  key_band: float | None = None) -> np.ndarray:
    """毎フレーム: レンダー結果の白領域をラベリングし、シードを含む領域だけを
    背景として抜く。輪郭は画素の連結で決まるので BiRefNet の肩削れを受けない。
    シードが前景に乗ってしまった場合その領域は残る (穴が開くより安全)。"""
    if key_band is None:
        key_band = _default_key_band()
    whiteness = _whiteness(frame_rgb)
    labels, count = _white_regions(whiteness)
    lut = np.zeros(count, dtype=bool)
    for x, y in seeds:
        label = labels[y, x]
        if label > 0:
            lut[label] = True
    bg = lut[labels]

    alpha = (~bg).astype(np.float32)
    # 切り口のアンチエイリアス: 背景に接する数 px だけ白キーのランプに委ねる。
    kernel = np.ones((2 * SEED_EDGE_BAND + 1, 2 * SEED_EDGE_BAND + 1), np.uint8)
    near = cv2.dilate(bg.astype(np.uint8), kernel).astype(bool) & ~bg
    ramp = np.clip((KEY_HIGH - whiteness.astype(np.float32)) / key_band, 0.0, 1.0)
    alpha[near] = np.minimum(alpha[near], ramp[near])
    return alpha


def load_avatar_alpha(avatar_path: str | None) -> np.ndarray | None:
    """アバターファイルから手作業で切り抜いた RGBA の α を読む。BiRefNet 推定
    より遥かに正確 (2026-08 実測) なので、使えるならこちらを
    ソースアルファに採用する (compute_src_alpha から呼ぶ)。

    PNG 化されただけで実際は矩形いっぱいに不透明 (α全255) なファイルは「アルファ
    情報なし」とみなして None を返す (JPG アバターとの区別がファイル拡張子では
    できないため、中身の分布で判定する)。

    Returns: float32 (H,W) 0..1 の α。ファイルが無い/開けない/RGBA でない/
    α に実データが無い場合は None (呼び出し側は BiRefNet 推定にフォールバック)。
    """
    if not avatar_path:
        return None
    try:
        image = Image.open(avatar_path)
    except (FileNotFoundError, OSError):
        return None
    if image.mode != "RGBA":
        return None
    alpha = np.array(image.getchannel("A"))
    if int(alpha.min()) >= 255:
        return None  # 全画素不透明 = 実質アルファ情報なし
    return alpha.astype(np.float32) / 255.0


def compute_src_alpha(matting, psi, avatar_path: str | None = None) -> None:
    """アバター切替時に一度だけ呼ぶ。psi.src_alpha (full size, float32 0..1) と
    psi.src_alpha_crop64 (torch tensor, shape (1,1,64,64)) を psi に付与する。
    以後の毎フレーム合成は hybrid_mask() がこの2つだけを使う。

    ソースアルファの入手元は2通りあり、avatar_path の手作業切り抜き PNG が
    優先される (load_avatar_alpha が非 None を返す場合、BiRefNet は呼ばない)。
    PNG が使えない場合のみ従来通り matting.infer(psi.src_rgb) で推定する
    (matting が None ならここで例外になり、呼び出し側 _compute_hybrid_src_alpha
    の except で握りつぶされて psi.src_alpha は未設定のまま = hybrid_mask が
    None を返す旧経路にフォールバックする)。どちらを使ったかは
    psi.src_alpha_from_png に記録する。
    """
    h, w = psi.src_rgb.shape[:2]
    png_alpha = load_avatar_alpha(avatar_path)
    if png_alpha is not None:
        if png_alpha.shape != (h, w):
            png_alpha = cv2.resize(png_alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = png_alpha
        psi.src_alpha_from_png = True
        print(f"[hybrid_alpha] src alpha source: png ({avatar_path})")
    else:
        if matting is None:
            raise RuntimeError(
                f"compute_src_alpha: no usable PNG alpha ({avatar_path}) and no BiRefNet matting available"
            )
        mask = matting.infer(psi.src_rgb)  # uint8, (H,W) が期待値だが念のため正規化
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[..., 0]
        alpha = mask.astype(np.float32) / 255.0
        psi.src_alpha_from_png = False
        print("[hybrid_alpha] src alpha source: birefnet")
    psi.src_alpha = alpha

    # クロップ空間 (512x512) へ逆ワープしてから 64x64 へダウンサンプルし、
    # deformation (16x64x64x3) と同じ解像度で grid_sample できるようにする。
    # matting が無い (PNGのみで運用中) 場合は cpu に置く -- hybrid_mask が
    # 毎フレーム deformation.device へ .to() するので初期デバイスは問わない。
    inv_m = cv2.invertAffineTransform(psi.crop_trans_m)
    alpha_crop = cv2.warpAffine(alpha, inv_m, (512, 512), cv2.INTER_LINEAR)

    device = matting.device if matting is not None else "cpu"
    t = torch.from_numpy(np.ascontiguousarray(alpha_crop)).to(device)
    t = t.view(1, 1, 512, 512).to(torch.float32)
    t64 = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)
    psi.src_alpha_crop64 = t64

    # シードフィル方式用。方式を切り替えても再計算が要らないよう常に作る。
    psi.bg_seeds = build_bg_seeds(psi.src_rgb, alpha)

    # ソースαが変わったので静的ゲートのキャッシュを捨てる (_static_gate が作り直す)。
    psi._hybrid_static_gate = None


def _static_gate(psi, src_alpha: np.ndarray, radius: int) -> dict:
    """psi と radius にしか依存しない部分を psi に遅延キャッシュする。

    ソースαの erode (25x25 楕円で 0.73ms)、paste-back 領域外の判定とその位置の
    ソースα値は毎フレーム同じ結果になる。edit_expression の inv_masked_src と
    同じ方針で、アバター切替 (compute_src_alpha) まで使い回す。
    """
    cache = getattr(psi, "_hybrid_static_gate", None)
    if cache is not None and cache["radius"] == radius:
        return cache
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    src_bin = (src_alpha > 0.5).astype(np.uint8)
    m = psi.mask_ori[..., 0] if psi.mask_ori.ndim == 3 else psi.mask_ori
    outside = m < 0.05
    cache = {
        "radius": radius,
        "kernel": kernel,
        "src_eroded": cv2.erode(src_bin, kernel).astype(bool),
        "outside": outside,
        "src_alpha_outside": src_alpha[outside],
    }
    psi._hybrid_static_gate = cache
    return cache


def hybrid_mask(frame_rgb: np.ndarray, warp_meta: dict | None,
                 radius: int | None = None, key_band: float | None = None) -> np.ndarray | None:
    """毎フレーム呼ぶ。warp_meta は LivePortraitInferencer.last_warp_meta。

    psi.src_alpha / src_alpha_crop64 が未計算 (compute_src_alpha 未実行) か
    deformation が無い場合は None を返し、呼び出し側 (pack_with_mask) は
    従来の同期/非同期 BiRefNet 経路にフォールバックする。
    """
    if not warp_meta:
        return None
    psi = warp_meta.get("psi")
    deformation = warp_meta.get("deformation")
    if psi is None or deformation is None:
        return None
    src_alpha = getattr(psi, "src_alpha", None)
    src_alpha_crop64 = getattr(psi, "src_alpha_crop64", None)
    if src_alpha is None or src_alpha_crop64 is None:
        return None
    if frame_rgb.shape[:2] != src_alpha.shape:  # Image Restoration で拡大したフレーム
        height, width = frame_rgb.shape[:2]
        small = cv2.resize(frame_rgb, src_alpha.shape[::-1], interpolation=cv2.INTER_AREA)
        return cv2.resize(hybrid_mask(small, warp_meta, radius, key_band), (width, height), interpolation=cv2.INTER_LINEAR)

    if radius is None:
        radius = _default_radius()
    if key_band is None:
        key_band = _default_key_band()

    seeds = getattr(psi, "bg_seeds", None)
    if _seedfill_enabled() and seeds:
        alpha = seedfill_mask(frame_rgb, seeds, key_band)
        return (np.clip(alpha, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    dev = deformation.device
    depth = deformation.shape[1]
    crop64 = src_alpha_crop64.to(device=dev, dtype=deformation.dtype)
    vol = crop64.view(1, 1, 1, 64, 64).expand(1, 1, depth, 64, 64)
    with torch.inference_mode():
        warped = F.grid_sample(vol, deformation, align_corners=False)  # (1,1,depth,64,64)
        red = warped.mean(dim=2)  # プロトタイプの reduce="mean" (大角度で安定)
        up = F.interpolate(red, size=(512, 512), mode="bilinear", align_corners=False)
    alpha_crop_warped = up[0, 0].clamp(0, 1).detach().to("cpu").numpy()

    h, w = frame_rgb.shape[:2]
    alpha_warp_full = cv2.warpAffine(alpha_crop_warped, psi.crop_trans_m, (w, h), cv2.INTER_LINEAR)

    static = _static_gate(psi, src_alpha, radius)
    k = static["kernel"]
    warp_bin = (alpha_warp_full > 0.5).astype(np.uint8)
    # FG ゲートはワープαとソースαの erode 和集合。クロップ下端(襟) や
    # シルエット近傍の明色ディテール(星ピン等) はワープαが頼りないが、ほぼ
    # 動かないのでソースαが静的に保証できる。頭部が動いた跡の誤保護は、後段の
    # bg (ワープαのdilate外=確実背景) が上書きして消すので白ハローにはならない。
    # ソースα側の erode は psi が変わるまで不変なので _static_gate がキャッシュする。
    fg = cv2.erode(warp_bin, k).astype(bool) | static["src_eroded"]
    bg = ~cv2.dilate(warp_bin, k).astype(bool)

    # _whiteness() の cv2 版を使う (同ヘルパーのコメント通り numpy の min(axis=2) は
    # 512x512 で 3.8ms、cv2 のペアワイズ min は 0.46ms。出力はビット一致)。
    whiteness = _whiteness(frame_rgb).astype(np.float32)
    alpha = np.clip((KEY_HIGH - whiteness) / key_band, 0.0, 1.0)
    alpha[fg] = 1.0
    alpha[bg] = 0.0

    # paste-back 領域外 (mask_ori≈0) はレンダー結果がソース画像そのものなので、
    # ワープ/白キーではなくソースアルファをそのまま使う (正確な値)。
    alpha[static["outside"]] = static["src_alpha_outside"]

    alpha = np.clip(alpha, 0.0, 1.0)
    return (alpha * 255.0).round().astype(np.uint8)
