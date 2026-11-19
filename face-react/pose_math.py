"""Pure pose / quaternion math utilities.

Extracted verbatim from chatbot_api.py to isolate the dependency-free
animation math core. Every function here is pure: it only uses ``math``,
its arguments, and the other functions in this module. No module-global
state, no I/O, no side effects -- which makes it trivially testable and
freely reusable.

Quaternions are represented as ``(x, y, z, w)`` tuples. Euler angles are in
degrees, applied in X(pitch) -> Y(yaw) -> Z(roll) order to match the avatar
rig convention used by the LivePortrait renderer.
"""

import math


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def quat_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, z, w = q
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length <= 1e-8:
        return 0.0, 0.0, 0.0, 1.0
    return x / length, y / length, z / length, w / length


def quat_multiply(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return quat_normalize(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


def axis_quat(axis: str, degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) * 0.5
    s = math.sin(half)
    c = math.cos(half)
    if axis == "x":
        return s, 0.0, 0.0, c
    if axis == "y":
        return 0.0, s, 0.0, c
    return 0.0, 0.0, s, c


def euler_xyz_to_quat(
    rotate_pitch: float,
    rotate_yaw: float,
    rotate_roll: float,
) -> tuple[float, float, float, float]:
    qx = axis_quat("x", rotate_pitch)
    qy = axis_quat("y", rotate_yaw)
    qz = axis_quat("z", rotate_roll)
    return quat_multiply(qz, quat_multiply(qy, qx))


def quat_to_euler_xyz(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = quat_normalize(q)
    m00 = 1.0 - 2.0 * (y * y + z * z)
    m10 = 2.0 * (x * y + z * w)
    m20 = 2.0 * (x * z - y * w)
    m21 = 2.0 * (y * z + x * w)
    m22 = 1.0 - 2.0 * (x * x + y * y)

    rotate_pitch = math.degrees(math.atan2(m21, m22))
    rotate_yaw = math.degrees(math.asin(max(-1.0, min(1.0, -m20))))
    rotate_roll = math.degrees(math.atan2(m10, m00))
    return rotate_pitch, rotate_yaw, rotate_roll


def params_to_quat(params: dict) -> tuple[float, float, float, float]:
    return euler_xyz_to_quat(
        float(params.get("rotate_pitch", 0.0)),
        float(params.get("rotate_yaw", 0.0)),
        float(params.get("rotate_roll", 0.0)),
    )


def apply_quat_to_params(params: dict, q: tuple[float, float, float, float]) -> dict:
    next_params = dict(params)
    rotate_pitch, rotate_yaw, rotate_roll = quat_to_euler_xyz(q)
    next_params["rotate_pitch"] = rotate_pitch
    next_params["rotate_yaw"] = rotate_yaw
    next_params["rotate_roll"] = rotate_roll
    return next_params


def quat_slerp(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    alpha: float,
) -> tuple[float, float, float, float]:
    alpha = max(0.0, min(1.0, alpha))
    ax, ay, az, aw = quat_normalize(a)
    bx, by, bz, bw = quat_normalize(b)
    dot = ax * bx + ay * by + az * bz + aw * bw
    if dot < 0.0:
        bx, by, bz, bw = -bx, -by, -bz, -bw
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(
            (
                ax + (bx - ax) * alpha,
                ay + (by - ay) * alpha,
                az + (bz - az) * alpha,
                aw + (bw - aw) * alpha,
            )
        )
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return quat_normalize((ax * s0 + bx * s1, ay * s0 + by * s1, az * s0 + bz * s1, aw * s0 + bw * s1))
