# -*- coding: utf-8 -*-
"""test_hybrid_alpha.py — ワープアルファ×白キーのハイブリッドマッティング
(hybrid_alpha.py) のテスト。

GPU 不要 (torch CPU で grid_sample/interpolate が動く)。compute_src_alpha は
BiRefNet 推論が要るのでテスト対象外 (プラン記載の通り)。hybrid_mask() のゲート
ロジックだけを、恒等 deformation (dense flow を素通しする grid) を手組みして
検証する:
  - 明色 (240,240,240) の前景中央ブロックが fg ゲートで alpha=1 に保護される
    (単純な白キーだけなら 0.3 相当の半透明になってしまうケース)
  - 白背景 (255) 領域は 0 になる
  - mask_ori<0.05 (paste-back 領域外) は src_alpha をそのまま通す
  - psi.src_alpha が未計算のときは hybrid_mask が None を返す (呼び出し側の
    フォールバックに委ねる)

実行: python tests/test_hybrid_alpha.py
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybrid_alpha import hybrid_mask  # noqa: E402

SIZE = 512
# 明色前景ブロック (フル/クロップ座標、恒等変換なので両方同じ)
FG_LO, FG_HI = 200, 312
# ダウンサンプル (512 -> 64, 1/8) 後の対応ブロック
FG64_LO, FG64_HI = FG_LO // 8, FG_HI // 8
# mask_ori<0.05 の paste-back 領域外ブロック (src_alpha パススルー確認用)
OUTSIDE_LO, OUTSIDE_HI = 0, 50
OUTSIDE_SRC_ALPHA = 0.42


def identity_deformation() -> torch.Tensor:
    """dense flow を素通しする恒等 grid (1,16,64,64,3)。

    x,y は 64x64 の恒等 affine_grid、z は全 depth スライスが同一画素を持つ
    (hybrid_mask 側で crop64 を depth 次元へ expand するため) のでどの値でも
    同じ結果になる -- 0.0 に固定する。
    """
    theta = torch.eye(2, 3).unsqueeze(0)
    grid_xy = F.affine_grid(theta, size=(1, 1, 64, 64), align_corners=False)  # (1,64,64,2)
    deformation = torch.zeros(1, 16, 64, 64, 3)
    deformation[..., 0:2] = grid_xy.unsqueeze(1).expand(1, 16, 64, 64, 2)
    return deformation


def make_psi() -> SimpleNamespace:
    frame_shape = (SIZE, SIZE, 3)

    # クロップ空間の 64x64 ソースアルファ: 前景ブロックのみ 1.0
    crop64 = torch.zeros(1, 1, 64, 64)
    crop64[:, :, FG64_LO:FG64_HI, FG64_LO:FG64_HI] = 1.0

    # フルサイズのソースアルファ (paste-back 領域外パススルー確認用に一様値)
    src_alpha = np.full((SIZE, SIZE), OUTSIDE_SRC_ALPHA, dtype=np.float32)

    # mask_ori: 3ch、既定 1.0 (paste-back 有効)。左上ブロックだけ 0 (領域外扱い)。
    mask_ori = np.ones((SIZE, SIZE, 3), dtype=np.float32)
    mask_ori[OUTSIDE_LO:OUTSIDE_HI, OUTSIDE_LO:OUTSIDE_HI, :] = 0.0

    crop_trans_m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)  # 恒等

    return SimpleNamespace(
        src_rgb=np.zeros(frame_shape, dtype=np.uint8),  # hybrid_mask では未使用
        src_alpha=src_alpha,
        src_alpha_crop64=crop64,
        mask_ori=mask_ori,
        crop_trans_m=crop_trans_m,
    )


def make_frame() -> np.ndarray:
    """白背景 + 明色 (白ではない) 前景ブロックのフレーム。"""
    frame = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    frame[FG_LO:FG_HI, FG_LO:FG_HI, :] = 240
    return frame


class HybridMaskTests(unittest.TestCase):
    def setUp(self):
        self.psi = make_psi()
        self.frame = make_frame()
        self.warp_meta = {
            "deformation": identity_deformation(),
            "occlusion": None,
            "psi": self.psi,
        }

    def test_bright_foreground_block_is_protected_by_gate(self):
        mask = hybrid_mask(self.frame, self.warp_meta)
        self.assertIsNotNone(mask)
        # ブロック中心: 白キーだけなら (252-240)/40=0.3 相当の半透明になるはず
        # だが、warp ゲートの erode 内側 (fg) なので alpha=1 に保護される。
        center = (FG_LO + FG_HI) // 2
        self.assertEqual(int(mask[center, center]), 255)

    def test_white_background_becomes_transparent(self):
        mask = hybrid_mask(self.frame, self.warp_meta)
        self.assertIsNotNone(mask)
        # ブロックからも paste-back 領域外ブロックからも十分離れた白背景画素。
        self.assertEqual(int(mask[500, 500]), 0)

    def test_paste_back_outside_region_passes_through_src_alpha(self):
        mask = hybrid_mask(self.frame, self.warp_meta)
        self.assertIsNotNone(mask)
        expected = round(OUTSIDE_SRC_ALPHA * 255.0)
        self.assertEqual(int(mask[10, 10]), expected)

    def test_missing_src_alpha_returns_none(self):
        psi = make_psi()
        del psi.src_alpha
        warp_meta = {"deformation": identity_deformation(), "occlusion": None, "psi": psi}
        self.assertIsNone(hybrid_mask(self.frame, warp_meta))

    def test_missing_src_alpha_crop64_returns_none(self):
        psi = make_psi()
        del psi.src_alpha_crop64
        warp_meta = {"deformation": identity_deformation(), "occlusion": None, "psi": psi}
        self.assertIsNone(hybrid_mask(self.frame, warp_meta))

    def test_no_warp_meta_returns_none(self):
        self.assertIsNone(hybrid_mask(self.frame, None))

    def test_warp_meta_without_deformation_returns_none(self):
        warp_meta = {"deformation": None, "occlusion": None, "psi": self.psi}
        self.assertIsNone(hybrid_mask(self.frame, warp_meta))


if __name__ == "__main__":
    unittest.main(verbosity=2)
