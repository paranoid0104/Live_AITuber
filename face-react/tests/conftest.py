# -*- coding: utf-8 -*-
"""conftest.py — pytest collection 設定 (Face-react/tests)

collect_ignore = ["test_config.py", "test_expression_editing.py",
                   "test_image_restoration.py", "test_video_creation.py"]

上流 LivePortrait フォーク由来の e2e テスト。skimage/moviepy が未導入の環境では
import 時点で collection error になる (ModuleNotFoundError) ので、その時だけ収集から外す。
`pip install pytest scikit-image "moviepy<2"` を入れれば自動で走る
(LivePortrait の重みと、ドライブ動画のダウンロードにネットが要る)。
"""

from importlib.util import find_spec

# test_config.py is the shared helper module, never a test file of its own
collect_ignore = ["test_config.py"]
if find_spec("skimage") is None or find_spec("moviepy") is None:
    collect_ignore += [
        "test_expression_editing.py",
        "test_image_restoration.py",
        "test_video_creation.py",
    ]
