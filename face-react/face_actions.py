"""顔アクション: 発話が終わった後に再生する一過性のパラメータモーション。

SpeechSession.action に名前を入れると、その発話 (リップシンク) が終わってから
chatbot_api.current_action_params が「発話終了からの経過秒」でここを引き、
idle フレームの最終パラメータに上書きする。リップシンクとは重ねない。
発話と無関係に鳴らしたい時は POST /face/action でも要求できる。
"""

from pose_math import smoothstep

# action 名 → 定義。duration 秒かけて param を 0 → peak → 0 に動かし、途中 peak で hold 秒止まる
# (全体の長さは duration + hold = action_duration)。
# action を増やす時はここに 1 行足す。peak / duration / hold が調整ノブ。
FACE_ACTIONS = {
    "action_wink": {"param": "wink", "peak": 25.0, "duration": 0.5, "hold": 0.3},
    # 右/左はキャラクターから見た向き。キャラクターから見た右 = 画面の左。
    # 逆なら peak の符号を入れ替える。2026-10-02: 振れ幅 12→4 (運用判断で 1/3)、振り向いて 1 秒止まる。
    "action_LookRight": {"param": "rotate_yaw", "peak": -4.0, "duration": 1.2, "hold": 1.0},
    "action_LookLeft": {"param": "rotate_yaw", "peak": 4.0, "duration": 1.2, "hold": 1.0},
}

# 頭の向きは idle の揺れ/発話ポーズが既に入っているので、上書きすると action の開始/終了で
# その揺れ分だけ首が跳ぶ。これらのパラメータは加算で重ねる。
ADDITIVE_PARAMS = ("rotate_pitch", "rotate_yaw", "rotate_roll")


def merge_action(params: dict, action: dict) -> dict:
    """フレームの params に action の値を重ねる (ADDITIVE_PARAMS は加算、他は上書き)。params を返す。"""
    for key, value in action.items():
        params[key] = params.get(key, 0.0) + value if key in ADDITIVE_PARAMS else value
    return params


def action_duration(action: str | None) -> float:
    """action 全体の長さ (秒)。未定義なら 0。"""
    spec = FACE_ACTIONS.get(action or "")
    return spec["duration"] + spec.get("hold", 0.0) if spec else 0.0


def action_params(action: str | None, t: float) -> dict:
    """action 開始からの経過 t (秒) での上書きパラメータ。未定義の action・区間外は {}。"""
    spec = FACE_ACTIONS.get(action or "")
    total = action_duration(action)
    if spec is None or not 0.0 <= t <= total:
        return {}
    ramp = spec["duration"] / 2.0  # 立ち上がり・戻りそれぞれの秒数。その間が hold。
    edge = min(t, total - t)  # 近い方の端からの秒数
    level = smoothstep(edge / ramp) if ramp > 0 else 1.0
    return {spec["param"]: spec["peak"] * level}
