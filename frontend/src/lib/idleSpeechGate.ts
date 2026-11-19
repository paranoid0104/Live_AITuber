// 無音時の自動自発発話 (auto idle speech) のゲート判定を行う純関数群。
// App.tsx のタイマー useEffect から呼び出される想定で、副作用は一切持たない。

export type IdleSpeechGateInput = {
  enabled: boolean
  isCanvasWindow: boolean
  mode: string            // AppMode ('idle'|'playing'|'tts'|'lmstudio'|'error'...)
  queueLength: number     // broadcastChatQueue.length
  chatProcessing: boolean // broadcastChatProcessingRef.current
  autoSpeechInFlight: boolean
  nowMs: number
  idleStartMs: number
  thresholdSec: number
  aptMode?: string | null // brain の現在の APT 感情モード (未取得なら null/undefined)
}

// APT 感情モード (7種) ごとの無音しきい値スケール。
// Excited (饒舌) は閾値を半分に、Freeze (寡黙) は3倍に、Shutdown は発話しない (Infinity)。
export const APT_MODE_THRESHOLD_SCALE: Record<string, number> = {
  Normal: 1.0,
  Flow: 0.9,
  Excited: 0.5,
  Rage: 0.7,
  Fight: 0.8,
  Freeze: 3.0,
  Shutdown: Number.POSITIVE_INFINITY,
}

// APT モード文字列からしきい値スケールを引く。表に無い文字列 / null / undefined は
// フェイルセーフとして等倍 (1.0) を返す。
export function aptThresholdScale(mode: string | null | undefined): number {
  if (!mode) return 1.0
  return APT_MODE_THRESHOLD_SCALE[mode] ?? 1.0
}

// 自動自発発話を発火してよいかどうかを判定する。
// canvas 側ウィンドウでは発火しない (制御側のみが発火する)。
export function shouldFireIdleSpeech(input: IdleSpeechGateInput): boolean {
  if (!input.enabled) return false
  if (input.isCanvasWindow) return false
  if (input.mode !== 'idle') return false
  if (input.queueLength !== 0) return false
  if (input.chatProcessing) return false
  if (input.autoSpeechInFlight) return false
  const idleSec = (input.nowMs - input.idleStartMs) / 1000
  return idleSec >= input.thresholdSec * aptThresholdScale(input.aptMode)
}

// 次回の無音しきい値(秒)を抽選する。baseSec に対して 0〜50% のランダムな上振れを加える。
// baseSec が非有限/0以下の場合は 45 秒にフォールバックする。
export function nextIdleSpeechThreshold(baseSec: number, random: number): number {
  const safeBase = Number.isFinite(baseSec) && baseSec > 0 ? baseSec : 45
  return safeBase * (1 + random * 0.5)
}
