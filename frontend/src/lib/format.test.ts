import { describe, expect, it } from 'vitest'
import { portraitChatFontSize } from './format'

describe('portraitChatFontSize', () => {
  it('2 行に収まる短い文は 32px のまま、長い文ほど小さく、下限は 18px', () => {
    expect(portraitChatFontSize('こんにちは', 1050)).toBe(32)
    const mid = portraitChatFontSize('あ'.repeat(100), 1050)
    expect(mid).toBeLessThan(32)
    expect(mid).toBeGreaterThan(18)
    expect(portraitChatFontSize('あ'.repeat(1000), 1050)).toBe(18)
  })

  it('32px で 2 行を超えない (文字数 × サイズ ≤ 本文の幅 × 2)', () => {
    const textWidth = (1050 - 32) * 0.85 - 86
    for (const length of [30, 49, 60, 80]) {
      const size = portraitChatFontSize('あ'.repeat(length), 1050)
      if (size === 32) expect(length * size).toBeLessThanOrEqual(textWidth * 2)
    }
  })

  it('カードが狭いと同じ文でも小さくなる', () => {
    const text = 'あ'.repeat(40)
    expect(portraitChatFontSize(text, 500)).toBeLessThan(portraitChatFontSize(text, 1050))
  })
})
