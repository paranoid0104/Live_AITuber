"""Every bundled resource file that modules/utils/paths.py points at must exist in the repo."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.utils import paths


class BundledResourceTests(unittest.TestCase):
    def test_bundled_files_exist(self):
        bundled = {
            "MASK_TEMPLATES": paths.MASK_TEMPLATES,
            "MODEL_CONFIG": paths.MODEL_CONFIG,
            "I18N_YAML_PATH": paths.I18N_YAML_PATH,
        }
        for name, value in bundled.items():
            with self.subTest(name=name):
                self.assertTrue(Path(value).is_file(), f"{name} missing: {value}")


if __name__ == "__main__":
    unittest.main()
