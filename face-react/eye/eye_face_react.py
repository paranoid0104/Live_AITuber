"""
eye_face_react.py
注視微動エンジン (eye_micromotion.EyeMicroMotion) を
Face-react / AdvancedLivePortrait の瞳パラメータへ橋渡しするアダプタ。

やること:
  1) 座標変換   arcmin(右+/上+) -> pupil_x/pupil_y (単位はスケール較正)
  2) レート合わせ 固定ステップ積分(アキュムレータ)で描画レートから独立
  3) まばたき   瞬間フラグ -> 約150msの開閉エンベロープ(0=開,1=閉)
  4) 加算合成   ベース視線 + 微動、範囲クランプ

使い方は2通り:
  A) tick(dt) を既存のフレームループから呼ぶ（推奨・レート合わせが楽）
  B) run() を asyncio で回す（単体で送信ループを持ちたいとき）
"""

import asyncio
import math
import time

from .eye_micromotion import EyeMicroMotion


class FaceReactEyeDriver:
    def __init__(self, send_fn, *, emotion="trust",
                 pupil_scale=0.03,        # pupil単位 / arcmin  ★実機で較正（まず小さめ）
                 flip_x=False,            # 鏡像アバターなら True
                 flip_y=True,             # pupil_y の正が「下」なら True
                 base=(0.0, 0.0),         # ベース視線 (pupil_x0, pupil_y0)
                 max_pupil=1.5,           # 出力クランプ（暴れ防止）
                 blink_dur=0.15,          # まばたきエンベロープ長 [s]
                 sim_hz=120,              # 内部積分レート
                 send_hz=30):             # 送信/更新レート（run使用時）
        self.eye = EyeMicroMotion(emotion=emotion)
        self.send_fn = send_fn
        self.pupil_scale = pupil_scale
        self.flip_x = flip_x
        self.flip_y = flip_y
        self.base_x, self.base_y = base
        self.max_pupil = max_pupil
        self.blink_dur = blink_dur
        self.sim_hz = sim_hz
        self.send_hz = send_hz

        self._acc = 0.0
        self._gx = self._gy = 0.0        # 直近の微動(arcmin)
        self._blink_t = None             # まばたき進行時刻（None=開ききり）
        self._running = False

    # --- 外部制御 ---------------------------------------------------
    def set_emotion(self, emotion, immediate=False):
        self.eye.set_emotion(emotion, immediate=immediate)

    def set_params(self, params, immediate=False):
        """blend_params() / params_from_apt() の出力を渡す用。"""
        self.eye.set_params(params, immediate=immediate)

    def set_base(self, x, y):
        """視聴者やオブジェクトを見ている『目標視線』を pupil 単位で設定。
        微動はこの上に加算される。"""
        self.base_x, self.base_y = x, y

    # --- 内部: 固定ステップ積分 -------------------------------------
    def _advance(self, dt):
        self._acc += dt
        step = 1.0 / self.sim_hz
        # 詰まり防止: 一度に処理する上限
        max_steps = int(0.25 * self.sim_hz)
        n = 0
        while self._acc >= step and n < max_steps:
            gx, gy = self.eye.update(step)
            self._gx, self._gy = gx, gy
            if self.eye.blink and self._blink_t is None:
                self._blink_t = 0.0
            if self._blink_t is not None:
                self._blink_t += step
                if self._blink_t >= self.blink_dur:
                    self._blink_t = None
            self._acc -= step
            n += 1
        if n >= max_steps:
            self._acc = 0.0

    def _blink_value(self):
        if self._blink_t is None:
            return 0.0
        # 0->1->0 の山（sin）で自然な開閉
        return math.sin(math.pi * (self._blink_t / self.blink_dur))

    def _clamp(self, v):
        return max(-self.max_pupil, min(self.max_pupil, v))

    def _payload(self):
        sx = -1.0 if self.flip_x else 1.0
        sy = -1.0 if self.flip_y else 1.0
        px = self.base_x + sx * self._gx * self.pupil_scale
        py = self.base_y + sy * self._gy * self.pupil_scale
        return {
            "pupil_x": round(self._clamp(px), 4),
            "pupil_y": round(self._clamp(py), 4),
            "blink":   round(self._blink_value(), 3),
        }

    # --- A) 既存ループから呼ぶ --------------------------------------
    def tick(self, dt):
        """dt秒ぶん進めて、送るべき pupil ペイロードを返す。
        Face-react のフレームコールバックから毎回呼ぶのが最も安定。"""
        self._advance(dt)
        return self._payload()

    # --- B) 単体の非同期送信ループ ----------------------------------
    async def run(self):
        self._running = True
        dt_send = 1.0 / self.send_hz
        last = time.perf_counter()
        while self._running:
            now = time.perf_counter()
            self._advance(now - last)
            last = now
            payload = self._payload()
            res = self.send_fn(payload)
            if asyncio.iscoroutine(res):
                await res
            await asyncio.sleep(dt_send)

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------
# 使用例
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # 例: 既存の同期ループに組み込む（推奨パターン A）
    import json

    def send_stub(payload):
        print(json.dumps(payload, ensure_ascii=False))

    driver = FaceReactEyeDriver(
        send_stub,
        emotion="trust",
        pupil_scale=0.03,   # ★ここを実機で較正
        flip_y=True,        # 上下が逆なら
    )
    driver.set_emotion("fear")   # 感情切替は smooth_tau で自動的に滑らかに

    dt = 1 / 30
    for i in range(30):
        payload = driver.tick(dt)   # ← ここを Face-react へ送る
        if i % 5 == 0:
            print(payload)
        time.sleep(dt)

    # 例: WebSocket で回す場合（パターン B）の骨子
    #
    #   import websockets, json
    #   async def main():
    #       async with websockets.connect("ws://127.0.0.1:PORT/face") as ws:
    #           async def send(p): await ws.send(json.dumps(p))
    #           drv = FaceReactEyeDriver(send, emotion="joy", send_hz=30)
    #           await drv.run()
    #   asyncio.run(main())
    #
    #   ※ 送信メッセージ形式(キー名/エンドポイント)は brain・Face-react 側の
    #     プロトコルに合わせて _payload() を書き換えてください。
