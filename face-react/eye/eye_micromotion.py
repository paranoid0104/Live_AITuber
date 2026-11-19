"""
eye_micromotion.py
キャラクターのアイドル時 注視微動エンジン
Plutchik 8感情ごとにパラメータを切り替え / 滑らかにブレンド可能。

出力: 瞳中心オフセット (dx, dy)  単位 = 視角の分 arcmin
      dy は「上が正」。Face-react 側で上下が逆なら符号を反転してください。

モデル:
  gaze = drift(OU過程) + microsaccade(ポアソン発火・最小ジャーク弾道) + tremor(任意)
"""

import math
import random

# --- 基準値（Normal 相当）-------------------------------------------
THETA_D0  = 4.0    # ドリフト中心回帰の強さ [1/s]  大=固視が強い
SIGMA_D0  = 8.5    # ドリフトのゆらぎ [arcmin/√s]   大=落ち着きがない
LAMBDA0   = 1.5    # マイクロサッカード頻度 [1/s]
AMP_MED0  = 5.0    # マイクロサッカード振幅の中央値 [arcmin]
BLINK0    = 0.3    # まばたき頻度 [1/s]（≒ 3.3秒に1回）
TREMOR_A0 = 0.4    # トレモア振幅 [arcmin]（微小なので既定オフ）
TREMOR_F  = 55.0   # トレモア周波数 [Hz]

# --- 感情別パラメータ（基準値に対する倍率＋視線バイアス）--------------
#  theta : 固視の強さ            sigma : 落ち着きのなさ
#  lam   : サッカード頻度        amp   : サッカード振幅
#  blink : まばたき頻度          bias  : 視線オフセット(dx, dy) arcmin (右+/上+)
#  roam  : 視線を定期的に別点へ飛ばす頻度[1/s]（0で無効）
#  roam_range : roam時の移動範囲[arcmin]
EMOTION_EYE_PARAMS = {
    "joy":          dict(theta=1.0, sigma=1.2, lam=1.3, amp=1.1, blink=1.2, bias=(0.0,  1.0), roam=0.0, roam_range=0),
    "trust":        dict(theta=1.4, sigma=0.7, lam=0.7, amp=0.9, blink=0.9, bias=(0.0, -0.5), roam=0.0, roam_range=0),
    "fear":         dict(theta=0.8, sigma=1.8, lam=2.2, amp=1.6, blink=1.6, bias=(0.0,  0.0), roam=1.2, roam_range=12),
    "surprise":     dict(theta=1.6, sigma=1.3, lam=1.8, amp=1.3, blink=0.3, bias=(0.0,  0.5), roam=0.0, roam_range=0),
    "sadness":      dict(theta=0.7, sigma=0.5, lam=0.5, amp=0.8, blink=0.7, bias=(0.0, -3.0), roam=0.0, roam_range=0),
    "disgust":      dict(theta=0.9, sigma=1.0, lam=1.2, amp=1.2, blink=1.1, bias=(-2.0, -2.0), roam=0.5, roam_range=8),
    "anger":        dict(theta=1.7, sigma=1.1, lam=0.5, amp=0.7, blink=0.5, bias=(0.0,  0.0), roam=0.0, roam_range=0),
    "anticipation": dict(theta=1.3, sigma=0.9, lam=1.1, amp=1.0, blink=0.9, bias=(0.0,  0.5), roam=0.0, roam_range=0),
}

_PARAM_KEYS = ("theta", "sigma", "lam", "amp", "blink", "roam", "roam_range")


def _lerp(a, b, w):
    return a + (b - a) * w


def blend_params(e1, e2, w):
    """2感情のパラメータを w(0..1) で線形補間して返す。"""
    p1, p2 = EMOTION_EYE_PARAMS[e1], EMOTION_EYE_PARAMS[e2]
    out = {k: _lerp(p1[k], p2[k], w) for k in _PARAM_KEYS}
    out["bias"] = (_lerp(p1["bias"][0], p2["bias"][0], w),
                   _lerp(p1["bias"][1], p2["bias"][1], w))
    return out


def params_from_apt(arousal, control, valence, aversion=0.0):
    """APTの連続内部状態から直接パラメータを作る（離散8感情の代わりに使える）。
    引数はいずれも 0..1（valence は 0=負 .. 1=正）。滑らかな遷移向き。"""
    a = max(0.0, min(1.0, arousal))
    c = max(0.0, min(1.0, control))
    v = max(0.0, min(1.0, valence))
    return dict(
        theta = 0.7 + 1.0 * c,                 # 制御↑で固視が強く
        sigma = 0.5 + 1.4 * a * (1.0 - 0.5 * c),  # 覚醒↑で落ち着かない、制御で抑制
        lam   = 0.5 + 1.8 * a * (1.0 - 0.6 * c),  # 覚醒↑で頻発、集中(凝視)で抑制
        amp   = 0.8 + 0.9 * a,
        blink = 0.6 + 1.1 * a,
        bias  = (0.0, 2.0 * (v - 0.5)),        # 正の情動でやや上、負で伏し目
        roam        = 1.5 * aversion,          # 恐れ/嫌悪の走査・目そらし
        roam_range  = 12 * aversion,
    )


class EyeMicroMotion:
    def __init__(self, emotion="trust", px_per_arcmin=6.2, tremor=False, seed=None):
        self.rng = random.Random(seed)
        self.px_per_arcmin = px_per_arcmin
        self.tremor = tremor
        self.t = 0.0
        # 内部状態
        self.dx = self.dy = 0.0            # ドリフト
        self.mx = self.my = 0.0            # マイクロサッカード累積
        self._micro = None
        self.roam_x = self.roam_y = 0.0    # roam の一時目標
        self._roam_t = 0.0
        self.blink = False                 # 直近フレームで瞬きが起きたか
        # パラメータ（current を target へ平滑追従させて滑らかに遷移）
        self.p = dict(EMOTION_EYE_PARAMS[emotion])
        self.p_target = dict(self.p)
        self.smooth_tau = 0.4              # 感情遷移の時定数[s]

    # --- 感情/パラメータの設定 --------------------------------------
    def set_emotion(self, emotion, immediate=False):
        self.p_target = dict(EMOTION_EYE_PARAMS[emotion])
        if immediate:
            self.p = dict(self.p_target)

    def set_params(self, params, immediate=False):
        """blend_params() や params_from_apt() の出力を直接渡す用。"""
        self.p_target = dict(params)
        if immediate:
            self.p = dict(self.p_target)

    def _smooth(self, dt):
        a = 1.0 - math.exp(-dt / self.smooth_tau)
        for k in _PARAM_KEYS:
            self.p[k] = _lerp(self.p[k], self.p_target[k], a)
        b0, bt = self.p["bias"], self.p_target["bias"]
        self.p["bias"] = (_lerp(b0[0], bt[0], a), _lerp(b0[1], bt[1], a))

    def _randn(self):
        return self.rng.gauss(0.0, 1.0)

    # --- 毎フレーム呼ぶ --------------------------------------------
    def update(self, dt):
        self.t += dt
        self._smooth(dt)
        p = self.p
        theta = THETA_D0 * p["theta"]
        sigma = SIGMA_D0 * p["sigma"]
        lam   = LAMBDA0 * p["lam"]
        bx, by = p["bias"]

        # roam: きょろきょろ / 目そらし
        if p["roam"] > 0.0:
            self._roam_t -= dt
            if self._roam_t <= 0.0:
                self._roam_t = self.rng.expovariate(p["roam"])
                r = p["roam_range"]
                self.roam_x = self.rng.uniform(-r, r)
                self.roam_y = self.rng.uniform(-r, r)
        else:
            k = math.exp(-dt / 0.3)
            self.roam_x *= k
            self.roam_y *= k
        cx, cy = bx + self.roam_x, by + self.roam_y

        # ドリフト（OU過程）: 目標(cx,cy)へ引き戻されつつ揺らぐ
        self.dx += -theta * (self.dx - cx) * dt + sigma * math.sqrt(dt) * self._randn()
        self.dy += -theta * (self.dy - cy) * dt + sigma * math.sqrt(dt) * self._randn()

        # マイクロサッカード（ポアソン発火 → 最小ジャーク弾道）
        if self._micro is None and self.rng.random() < lam * dt:
            amp = math.exp(math.log(AMP_MED0 * p["amp"]) + 0.55 * self._randn())
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            self._micro = dict(t0=self.t, dur=0.025,
                               sx=self.mx, sy=self.my,
                               ex=self.mx + amp * math.cos(ang),
                               ey=self.my + amp * math.sin(ang))
        if self._micro is not None:
            tau = (self.t - self._micro["t0"]) / self._micro["dur"]
            if tau >= 1.0:
                self.mx, self.my = self._micro["ex"], self._micro["ey"]
                self._micro = None
            else:
                s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
                self.mx = self._micro["sx"] + (self._micro["ex"] - self._micro["sx"]) * s
                self.my = self._micro["sy"] + (self._micro["ey"] - self._micro["sy"]) * s
        else:
            k = math.exp(-dt / 0.6)   # サッカード後はゆっくり中心へ戻る
            self.mx *= k
            self.my *= k

        # トレモア（任意）
        tx = ty = 0.0
        if self.tremor:
            tx = TREMOR_A0 * math.sin(2 * math.pi * TREMOR_F * self.t)
            ty = TREMOR_A0 * math.sin(2 * math.pi * TREMOR_F * self.t + 1.7)

        # まばたき判定（頻度のみ。描画は既存システムに委譲）
        self.blink = self.rng.random() < (BLINK0 * p["blink"]) * dt

        return self.dx + self.mx + tx, self.dy + self.my + ty   # arcmin

    def update_px(self, dt):
        gx, gy = self.update(dt)
        return gx * self.px_per_arcmin, gy * self.px_per_arcmin


if __name__ == "__main__":
    # 簡易デモ: trust → fear へ遷移させながら1秒ぶんログ
    eye = EyeMicroMotion(emotion="trust", seed=0)
    dt = 1 / 60
    for i in range(120):
        if i == 60:
            eye.set_emotion("fear")     # 途中で恐れへ（0.4秒かけて滑らかに変化）
        dx, dy = eye.update(dt)
        if i % 20 == 0:
            tag = "blink" if eye.blink else ""
            print(f"t={i*dt:4.2f}s  dx={dx:6.2f}'  dy={dy:6.2f}'  {tag}")
