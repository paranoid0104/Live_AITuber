import { describe, expect, it } from 'vitest'

import { applyServerAlphaMask, applySoftWhiteKey, cutePopScale } from './canvasDraw'

// Build a 1px RGBA buffer.
function px(r: number, g: number, b: number, a = 255) {
  return new Uint8ClampedArray([r, g, b, a])
}

describe('cutePopScale', () => {
  it('pops 0.9 -> 1.06 -> 1 and stays at 1 outside the 0.3 s window', () => {
    expect(cutePopScale(0)).toBeCloseTo(0.9)
    expect(cutePopScale(150)).toBeCloseTo(1.06)
    for (const ms of [300, -1, Number.POSITIVE_INFINITY]) expect(cutePopScale(ms)).toBe(1)
  })
})

describe('applySoftWhiteKey', () => {
  it('makes pure-white pixels fully transparent', () => {
    const d = px(255, 255, 255)
    applySoftWhiteKey(d, { high: 252, band: 16, defringe: false })
    expect(d[3]).toBe(0)
  })

  it('leaves pixels below the ramp untouched', () => {
    const d = px(100, 100, 100)
    applySoftWhiteKey(d, { high: 252, band: 16, defringe: false })
    expect([d[0], d[1], d[2], d[3]]).toEqual([100, 100, 100, 255])
  })

  it('ramps alpha for near-white edge pixels (anti-aliased)', () => {
    // whiteness 245, high 252, band 16 -> low 236; t = (252-245)/16 = 0.4375
    const d = px(245, 245, 245)
    applySoftWhiteKey(d, { high: 252, band: 16, defringe: false })
    expect(d[3]).toBe(Math.round(255 * 0.4375)) // 112
  })

  it('produces monotonic alpha across the ramp (whiter = more transparent)', () => {
    const whiter = px(250, 250, 250)
    const lessWhite = px(240, 240, 240)
    applySoftWhiteKey(whiter, { high: 252, band: 16, defringe: false })
    applySoftWhiteKey(lessWhite, { high: 252, band: 16, defringe: false })
    expect(whiter[3]).toBeLessThan(lessWhite[3])
  })

  it('de-fringe pulls edge color away from white (removes halo)', () => {
    const withDefringe = px(245, 245, 245)
    const withoutDefringe = px(245, 245, 245)
    applySoftWhiteKey(withDefringe, { high: 252, band: 16, defringe: true })
    applySoftWhiteKey(withoutDefringe, { high: 252, band: 16, defringe: false })
    // alpha is the same; only color changes
    expect(withDefringe[3]).toBe(withoutDefringe[3])
    expect(withDefringe[0]).toBeLessThan(withoutDefringe[0])
  })

  it('treats band <= 0 as a binary cut at high (no ramp band)', () => {
    const justBelow = px(251, 251, 251)
    applySoftWhiteKey(justBelow, { high: 252, band: 0, defringe: false })
    expect(justBelow[3]).toBe(255) // 251 < 252 stays opaque, no ramp
    const atHigh = px(252, 252, 252)
    applySoftWhiteKey(atHigh, { high: 252, band: 0, defringe: false })
    expect(atHigh[3]).toBe(0)
  })

  it('uses the minimum channel as whiteness (a saturated bright pixel is kept)', () => {
    // bright red: max is high but min (green/blue) is low -> not "white" -> kept
    const d = px(255, 40, 40)
    applySoftWhiteKey(d, { high: 252, band: 16, defringe: false })
    expect(d[3]).toBe(255)
  })
})

describe('applyServerAlphaMask', () => {
  // mask pixels are RGBA too; only the red channel is read as alpha
  const mask = (alpha: number) => px(alpha, alpha, alpha)

  it('multiplies mask into alpha (opaque mask keeps, black mask clears)', () => {
    const keep = px(200, 150, 100)
    applyServerAlphaMask(keep, mask(255), { defringe: false })
    expect([keep[0], keep[1], keep[2], keep[3]]).toEqual([200, 150, 100, 255])
    const clear = px(200, 150, 100)
    applyServerAlphaMask(clear, mask(0), { defringe: false })
    expect(clear[3]).toBe(0)
  })

  it('scales alpha proportionally on soft edges', () => {
    const d = px(200, 150, 100)
    applyServerAlphaMask(d, mask(128), { defringe: false })
    expect(d[3]).toBe(Math.round((255 * 128) / 255)) // 128
  })

  it('de-fringe inverts the white-background mix on semi-transparent pixels', () => {
    // A 50% black hair pixel photographed over white: c = 0*0.5 + 255*0.5 = 128 (rounded)
    // With a = 128/255 the un-mix recovers roughly the original dark color.
    const d = px(128, 128, 128)
    applyServerAlphaMask(d, mask(128), { defringe: true })
    expect(d[3]).toBe(128)
    expect(d[0]).toBeLessThanOrEqual(2) // ~0 after un-mixing the white spill
  })

  it('de-fringe leaves fully opaque and fully transparent pixels untouched', () => {
    const opaque = px(128, 128, 128)
    applyServerAlphaMask(opaque, mask(255), { defringe: true })
    expect([opaque[0], opaque[1], opaque[2]]).toEqual([128, 128, 128])
    const transparent = px(128, 128, 128)
    applyServerAlphaMask(transparent, mask(0), { defringe: true })
    expect([transparent[0], transparent[1], transparent[2]]).toEqual([128, 128, 128])
  })

  it('respects existing alpha (multiplies, not replaces)', () => {
    const d = px(200, 150, 100, 128)
    applyServerAlphaMask(d, mask(128), { defringe: false })
    expect(d[3]).toBe(Math.round((128 * 128) / 255)) // 64
  })
})
