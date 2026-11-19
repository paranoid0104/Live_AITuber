import { describe, expect, it } from 'vitest'
import {
  aptThresholdScale, nextIdleSpeechThreshold, shouldFireIdleSpeech,
} from './idleSpeechGate'
import type { IdleSpeechGateInput } from './idleSpeechGate'

function baseInput(overrides: Partial<IdleSpeechGateInput> = {}): IdleSpeechGateInput {
  return {
    enabled: true,
    isCanvasWindow: false,
    mode: 'idle',
    queueLength: 0,
    chatProcessing: false,
    autoSpeechInFlight: false,
    nowMs: 100000,
    idleStartMs: 0,
    thresholdSec: 45,
    ...overrides,
  }
}

describe('shouldFireIdleSpeech', () => {
  it('全ての条件を満たせば true を返す', () => {
    expect(shouldFireIdleSpeech(baseInput())).toBe(true)
  })

  it('enabled=false なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ enabled: false }))).toBe(false)
  })

  it('isCanvasWindow=true なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ isCanvasWindow: true }))).toBe(false)
  })

  it("mode='playing' なら false", () => {
    expect(shouldFireIdleSpeech(baseInput({ mode: 'playing' }))).toBe(false)
  })

  it("mode='lmstudio' なら false", () => {
    expect(shouldFireIdleSpeech(baseInput({ mode: 'lmstudio' }))).toBe(false)
  })

  it('queueLength > 0 なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ queueLength: 1 }))).toBe(false)
  })

  it('chatProcessing=true なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ chatProcessing: true }))).toBe(false)
  })

  it('autoSpeechInFlight=true なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ autoSpeechInFlight: true }))).toBe(false)
  })

  it('無音時間がしきい値未満なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 10000, idleStartMs: 0, thresholdSec: 45 }))).toBe(false)
  })

  it('thresholdSec=45, 無音30秒: aptMode 未指定なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 30000, idleStartMs: 0, thresholdSec: 45 }))).toBe(false)
  })

  it('thresholdSec=45, 無音30秒: aptMode=Normal でも false', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 30000, idleStartMs: 0, thresholdSec: 45, aptMode: 'Normal' }))).toBe(false)
  })

  it('thresholdSec=45, 無音30秒: aptMode=Excited (×0.5=22.5秒) なら true', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 30000, idleStartMs: 0, thresholdSec: 45, aptMode: 'Excited' }))).toBe(true)
  })

  it('thresholdSec=45, 無音60秒: aptMode=Normal なら true', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 60000, idleStartMs: 0, thresholdSec: 45, aptMode: 'Normal' }))).toBe(true)
  })

  it('thresholdSec=45, 無音60秒: aptMode=Freeze (×3=135秒) なら false', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 60000, idleStartMs: 0, thresholdSec: 45, aptMode: 'Freeze' }))).toBe(false)
  })

  it('aptMode=Shutdown は無音999999秒でも false', () => {
    expect(shouldFireIdleSpeech(baseInput({ nowMs: 999999000, idleStartMs: 0, thresholdSec: 45, aptMode: 'Shutdown' }))).toBe(false)
  })
})

describe('aptThresholdScale', () => {
  it('Normal → 1.0', () => {
    expect(aptThresholdScale('Normal')).toBe(1.0)
  })

  it('Flow → 0.9', () => {
    expect(aptThresholdScale('Flow')).toBe(0.9)
  })

  it('Excited → 0.5', () => {
    expect(aptThresholdScale('Excited')).toBe(0.5)
  })

  it('Rage → 0.7', () => {
    expect(aptThresholdScale('Rage')).toBe(0.7)
  })

  it('Fight → 0.8', () => {
    expect(aptThresholdScale('Fight')).toBe(0.8)
  })

  it('Freeze → 3.0', () => {
    expect(aptThresholdScale('Freeze')).toBe(3.0)
  })

  it('Shutdown → Infinity', () => {
    expect(aptThresholdScale('Shutdown')).toBe(Number.POSITIVE_INFINITY)
  })

  it("未知の文字列 'Unknown' → 1.0 (fail-safe)", () => {
    expect(aptThresholdScale('Unknown')).toBe(1.0)
  })

  it('null → 1.0 (fail-safe)', () => {
    expect(aptThresholdScale(null)).toBe(1.0)
  })

  it('undefined → 1.0 (fail-safe)', () => {
    expect(aptThresholdScale(undefined)).toBe(1.0)
  })
})

describe('nextIdleSpeechThreshold', () => {
  it('random=0 なら baseSec をそのまま返す', () => {
    expect(nextIdleSpeechThreshold(45, 0)).toBe(45)
  })

  it('random≒1 なら 1.5*baseSec 弱を返す', () => {
    const result = nextIdleSpeechThreshold(45, 0.999999)
    expect(result).toBeGreaterThan(45)
    expect(result).toBeLessThan(45 * 1.5)
  })

  it('不正な baseSec は 45 にフォールバックする (0以下)', () => {
    expect(nextIdleSpeechThreshold(0, 0)).toBe(45)
    expect(nextIdleSpeechThreshold(-10, 0)).toBe(45)
  })

  it('不正な baseSec は 45 にフォールバックする (非有限)', () => {
    expect(nextIdleSpeechThreshold(NaN, 0)).toBe(45)
    expect(nextIdleSpeechThreshold(Infinity, 0)).toBe(45)
  })
})
