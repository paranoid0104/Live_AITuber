# -*- coding: utf-8 -*-
"""conftest.py — pytest collection 設定 (Face-react/tests)

collect_ignore = ["test_config.py", "test_expression_editing.py",
                   "test_image_restoration.py", "test_video_creation.py"]

上流 LivePortrait フォーク由来の e2e テスト。skimage/moviepy が未導入の環境では
import 時点で collection error になる (ModuleNotFoundError)。本体
(chatbot_api.py) は触らず、pytest 収集対象からこの4ファイルだけ除外する。

ファイル自体は削除せず残す (上流 diff 追跡のため)。skimage/moviepy を導入すれば
このリストから外して収集対象に戻せる。
"""

collect_ignore = [
    "test_config.py",
    "test_expression_editing.py",
    "test_image_restoration.py",
    "test_video_creation.py",
]
