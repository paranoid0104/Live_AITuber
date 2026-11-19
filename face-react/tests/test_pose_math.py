"""Characterization tests for the extracted pose_math module.

Guards the verbatim extraction of the quaternion / easing math out of
chatbot_api.py. Asserts both the module directly and the names re-exported
from chatbot_api (so the import surface the rest of the app relies on stays
intact).
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pose_math as pm
import chatbot_api as c


def _almost(a, b, tol=1e-9):
    return abs(a - b) <= tol


class PoseMathTests(unittest.TestCase):
    def test_reexported_from_chatbot_api(self):
        # The rest of chatbot_api calls these by bare name; confirm re-export.
        for name in (
            "smoothstep",
            "quat_normalize",
            "quat_multiply",
            "axis_quat",
            "euler_xyz_to_quat",
            "quat_to_euler_xyz",
            "params_to_quat",
            "apply_quat_to_params",
            "quat_slerp",
        ):
            self.assertIs(getattr(c, name), getattr(pm, name), name)

    def test_smoothstep_endpoints_and_midpoint(self):
        self.assertEqual(pm.smoothstep(0.0), 0.0)
        self.assertEqual(pm.smoothstep(1.0), 1.0)
        self.assertEqual(pm.smoothstep(0.5), 0.5)
        # clamps out-of-range input
        self.assertEqual(pm.smoothstep(-3.0), 0.0)
        self.assertEqual(pm.smoothstep(3.0), 1.0)

    def test_quat_normalize_degenerate(self):
        self.assertEqual(pm.quat_normalize((0.0, 0.0, 0.0, 0.0)), (0.0, 0.0, 0.0, 1.0))

    def test_axis_quat_known_values(self):
        # 90 deg about x: sin45 ~ cos45 ~ 0.70710678
        x, y, z, w = pm.axis_quat("x", 90.0)
        self.assertTrue(_almost(x, math.sqrt(0.5)))
        self.assertEqual((y, z), (0.0, 0.0))
        self.assertTrue(_almost(w, math.sqrt(0.5)))

    def test_euler_quat_roundtrip(self):
        for pitch, yaw, roll in [(0, 0, 0), (10, -5, 3), (-12.5, 8, -20), (30, 15, -10)]:
            q = pm.euler_xyz_to_quat(pitch, yaw, roll)
            p2, y2, r2 = pm.quat_to_euler_xyz(q)
            self.assertTrue(_almost(p2, pitch, 1e-6), (pitch, p2))
            self.assertTrue(_almost(y2, yaw, 1e-6), (yaw, y2))
            self.assertTrue(_almost(r2, roll, 1e-6), (roll, r2))

    def test_params_quat_roundtrip(self):
        params = {"rotate_pitch": 7.0, "rotate_yaw": -4.0, "rotate_roll": 11.0, "aaa": 5.0}
        q = pm.params_to_quat(params)
        out = pm.apply_quat_to_params(params, q)
        self.assertTrue(_almost(out["rotate_pitch"], 7.0, 1e-6))
        self.assertTrue(_almost(out["rotate_yaw"], -4.0, 1e-6))
        self.assertTrue(_almost(out["rotate_roll"], 11.0, 1e-6))
        # untouched key survives
        self.assertEqual(out["aaa"], 5.0)

    def test_slerp_endpoints(self):
        a = pm.euler_xyz_to_quat(0, 0, 0)
        b = pm.euler_xyz_to_quat(20, 10, -5)
        at0 = pm.quat_slerp(a, b, 0.0)
        at1 = pm.quat_slerp(a, b, 1.0)
        for u, v in zip(at0, pm.quat_normalize(a)):
            self.assertTrue(_almost(u, v, 1e-9))
        for u, v in zip(at1, pm.quat_normalize(b)):
            self.assertTrue(_almost(u, v, 1e-9))

    def test_slerp_midpoint_is_unit(self):
        a = pm.euler_xyz_to_quat(0, 0, 0)
        b = pm.euler_xyz_to_quat(40, 0, 0)
        mid = pm.quat_slerp(a, b, 0.5)
        norm = math.sqrt(sum(component * component for component in mid))
        self.assertTrue(_almost(norm, 1.0, 1e-9))


if __name__ == "__main__":
    unittest.main()
