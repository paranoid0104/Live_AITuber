import type { IdleOverrideMode } from '../types'

export type SpeechFrameRequest = {
  slot: number
  requestTime: number
}

export type ChatSpeakRequestBody = {
  text: string
  character: 'default'
  emotion: string
  text_language: 'ja'
  fps: number
  base_t: number
  idle_emotion_mode: IdleOverrideMode
}

export type FrameExtension = 'jpg' | 'png'

export type SpeechSessionFrameUrlInput = {
  sessionId: string
  requestTime: number
  baseT: number
  cacheBust: number
  frameJpgUrl?: string
  // 可逆フレーム(losslessFrames)設定に応じた配信拡張子。省略時は既定の非可逆 jpg
  // (呼び出し側を増やさずに済むよう、テスト・旧呼び出しはこの既定で変更なく通る)。
  extension?: FrameExtension
}

// 可逆フレーム(losslessFrames)トグルから配信拡張子を決める小さな純関数。JPEGは
// マスクを右半分にパックして送るため非可逆圧縮でエッジが劣化する。サーバは
// /idle/normal/frame.png, /speech/frame/{id}.png を全経路
// で既に提供しているので、フロント側の拡張子選択だけで A/B できる (2026-08-02)。
export function frameExtension(lossless: boolean): FrameExtension {
  return lossless ? 'png' : 'jpg'
}

export function speechFrameRequest(t: number, fps: number, lastSlot: number): SpeechFrameRequest | null {
  const safeTime = Math.max(0, t)
  const safeFps = Math.max(1, fps)
  const slot = Math.floor(safeTime * safeFps)
  if (slot === lastSlot) return null
  return { slot, requestTime: safeTime }
}

export function currentIdleBaseTime(nowMs: number, idleStartMs: number): number {
  return Math.max(0, (nowMs - idleStartMs) / 1000)
}

export function chatSpeakRequestBody(input: {
  text: string
  fps: number
  nowMs: number
  idleStartMs: number
  idleEmotionMode: IdleOverrideMode
  emotion?: string
}): ChatSpeakRequestBody {
  return {
    text: input.text,
    character: 'default',
    emotion: input.emotion || 'default',
    text_language: 'ja',
    fps: input.fps,
    base_t: currentIdleBaseTime(input.nowMs, input.idleStartMs),
    idle_emotion_mode: input.idleEmotionMode,
  }
}

export function speechSessionFrameUrl(input: SpeechSessionFrameUrlInput): string {
  const ext = input.extension ?? 'jpg'
  const path = `/speech/frame/${input.sessionId}.${ext}`
  return `${path}?t=${input.requestTime.toFixed(4)}&base_t=${input.baseT.toFixed(3)}&_=${input.cacheBust}`
}
