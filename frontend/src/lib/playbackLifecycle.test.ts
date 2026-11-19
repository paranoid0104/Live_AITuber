import { describe, expect, it } from 'vitest'
import {
  audioStartDelayMs,
  DEFAULT_DEADLINE_GRACE_MS,
  nextPlaybackAction,
  sessionDeadlineMs,
  sessionTotalSec,
  shouldFinishOnAudioEnded,
} from './playbackLifecycle'

describe('sessionTotalSec', () => {
  it('ポーズ準備と発話の合計を返す', () => {
    expect(sessionTotalSec({ pose_prepare_ms: 500, duration_ms: 2000 })).toBeCloseTo(2.5)
  })

  it('pose_prepare_ms が無ければ発話だけ', () => {
    expect(sessionTotalSec({ duration_ms: 3000 })).toBeCloseTo(3)
  })

  it('duration_ms が 0 でも下限を確保する (0除算・即終了を避ける)', () => {
    expect(sessionTotalSec({ duration_ms: 0 })).toBeGreaterThan(0)
  })

  it('欠損・NaN・負値で落ちない', () => {
    // duration_ms はサーバが Pydub で算出するが、経路の途中で欠けても
    // 再生が即終了しないようにする
    expect(sessionTotalSec({})).toBeGreaterThan(0)
    expect(sessionTotalSec({ duration_ms: NaN, pose_prepare_ms: NaN })).toBeGreaterThan(0)
    expect(sessionTotalSec({ duration_ms: -100, pose_prepare_ms: -50 })).toBeGreaterThan(0)
    expect(sessionTotalSec({ duration_ms: null, pose_prepare_ms: null })).toBeGreaterThan(0)
  })
})

describe('audioStartDelayMs', () => {
  it('pose_prepare_ms をそのまま返す', () => {
    expect(audioStartDelayMs({ pose_prepare_ms: 400, duration_ms: 1000 })).toBe(400)
  })

  it('未設定なら 0 (即再生してよい)', () => {
    expect(audioStartDelayMs({ duration_ms: 1000 })).toBe(0)
  })

  it('負値・NaN は 0 に丸める', () => {
    expect(audioStartDelayMs({ pose_prepare_ms: -100, duration_ms: 1000 })).toBe(0)
    expect(audioStartDelayMs({ pose_prepare_ms: NaN, duration_ms: 1000 })).toBe(0)
  })
})

describe('sessionDeadlineMs', () => {
  it('開始時刻 + 合計時間 + 猶予', () => {
    const deadline = sessionDeadlineMs(1000, { duration_ms: 2000 }, 500)
    expect(deadline).toBeCloseTo(1000 + 2000 + 500)
  })

  it('猶予を省略すると既定値を使う', () => {
    const deadline = sessionDeadlineMs(0, { duration_ms: 1000 })
    expect(deadline).toBeCloseTo(1000 + DEFAULT_DEADLINE_GRACE_MS)
  })

  it('期限は必ず開始時刻より後 (即終了しない)', () => {
    expect(sessionDeadlineMs(5000, {}, 0)).toBeGreaterThan(5000)
    expect(sessionDeadlineMs(5000, { duration_ms: 0 }, 0)).toBeGreaterThan(5000)
  })

  it('猶予が負値でも期限を手前に持ってこない', () => {
    expect(sessionDeadlineMs(1000, { duration_ms: 2000 }, -9999)).toBeCloseTo(3000)
  })
})

describe('nextPlaybackAction', () => {
  it('キューに次があれば next', () => {
    expect(nextPlaybackAction({ queueLength: 2, streamInFlight: false })).toBe('next')
  })

  it('キューが空でストリームも終わっていれば finish', () => {
    expect(nextPlaybackAction({ queueLength: 0, streamInFlight: false })).toBe('finish')
  })

  it('キューが空でもストリーム受信中なら wait', () => {
    // ここが肝。1文目の音声が2文目の到着より先に終わった時に finish すると、
    // 呼び出し側が stopPlayback を通じてストリームごと abort してしまう。
    // 従来は rAF のタイマー判定が先に効いていたので表面化していなかった。
    expect(nextPlaybackAction({ queueLength: 0, streamInFlight: true })).toBe('wait')
  })

  it('キューがあればストリーム受信中でも next を優先する', () => {
    expect(nextPlaybackAction({ queueLength: 1, streamInFlight: true })).toBe('next')
  })
})

describe('shouldFinishOnAudioEnded', () => {
  it('キューが空 かつ ストリーム未進行 の時だけ true', () => {
    expect(shouldFinishOnAudioEnded({ queueLength: 0, streamInFlight: false })).toBe(true)
  })

  it('ストリーム受信中は終わらせない', () => {
    expect(shouldFinishOnAudioEnded({ queueLength: 0, streamInFlight: true })).toBe(false)
  })

  it('キューが残っていれば終わらせない', () => {
    expect(shouldFinishOnAudioEnded({ queueLength: 1, streamInFlight: false })).toBe(false)
  })
})
