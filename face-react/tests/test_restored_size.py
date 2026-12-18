"""Image Restoration がオンの時、顔を 1024 のまま出すことの検査 (モデルも GPU も使わない)。"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.image_restoration.real_esrgan.real_esrgan_inferencer import RealESRGANInferencer
from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer


def _smooth(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x / width, y / height, (x + y) / (width + height)], axis=2) * 200 + 20


def _inferencer() -> LivePortraitInferencer:
    inf = LivePortraitInferencer.__new__(LivePortraitInferencer)
    inf.resrgan_inferencer = SimpleNamespace(
        restore_tensor=lambda t, size=None: F.interpolate(t, size=size, mode="bilinear", align_corners=False))
    return inf


def _psi(height: int, width: int) -> SimpleNamespace:
    mask = np.zeros((height, width, 3), np.float32)
    mask[height // 4: -height // 4, width // 4: -width // 4] = 1
    # クロップ (512) は元画像の左上 (30, 20) から 0.8 倍の範囲
    matrix = np.array([[0.8, 0, 30.0], [0, 0.8, 20.0]], np.float32)
    return SimpleNamespace(src_rgb=_smooth(height, width).astype(np.uint8), mask_ori=mask, crop_trans_m=matrix)


def test_restored_frames_are_1024_and_stay_in_place():
    inf, psi = _inferencer(), _psi(512, 512)
    crop = torch.from_numpy(_smooth(512, 512)).permute(2, 0, 1)[None].float() / 255
    plain = inf._paste_back_tensor(crop, inf._paste_back_cache(psi, 512, 512, crop.device)).numpy()
    assert plain.shape == (512, 512, 3)
    for mode in ("face", "full"):
        out = inf._render_restored(psi, crop, mode)
        assert out.shape == (1024, 1024, 3) and out.dtype == torch.uint8, mode
        small = F.avg_pool2d(out.permute(2, 0, 1)[None].float(), 2)[0].permute(1, 2, 0).numpy()
        diff = np.abs(small - plain.astype(np.float32))
        diff[126:130] = diff[382:386] = 0  # マスクの縁は補間で変わる
        diff[:, 126:130] = diff[:, 382:386] = 0
        assert diff.max() <= 2, (mode, diff.max())  # 半画素ずれても 1 段は動かない滑らかな絵で、位置の取り違えを見る
    again = inf._paste_back_tensor(crop, inf._paste_back_cache(psi, 512, 512, crop.device)).numpy()
    assert np.array_equal(again, plain)  # オフに戻した時の絵は変わらない


def test_larger_and_non_square_avatars():
    inf = _inferencer()
    assert inf._restored_size(_psi(1536, 1536)) == (1536, 1536)
    assert inf._restored_size(_psi(512, 384)) == (1024, 768)
    crop = torch.zeros(1, 3, 512, 512)
    assert inf._render_restored(_psi(512, 384), crop, "face").shape == (1024, 768, 3)


def test_restore_tensor_keeps_the_input_size_unless_asked():
    esrgan = RealESRGANInferencer.__new__(RealESRGANInferencer)
    esrgan.device = "cpu"
    esrgan._load_tensor_net = lambda: (lambda x: F.interpolate(x, scale_factor=4, mode="nearest"))
    image = torch.rand(1, 3, 32, 32)
    assert torch.allclose(esrgan.restore_tensor(image), image, atol=1e-6)
    assert torch.allclose(esrgan.restore_tensor(image, (64, 64)), F.interpolate(image, scale_factor=2), atol=1e-6)


if __name__ == "__main__":
    test_restored_frames_are_1024_and_stay_in_place()
    test_larger_and_non_square_avatars()
    test_restore_tensor_keeps_the_input_size_unless_asked()
    print("OK")
