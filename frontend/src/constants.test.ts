import { afterEach, describe, expect, it, vi } from 'vitest'

// constants.ts は import 時に window.location.search を 1 回だけ読む。
// node 環境 (window 無し) では landscape、window を stub して再 import すると portrait になる。
afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

const fits = (layout: { x: number; y: number; width: number; height: number }, w: number, h: number) =>
  layout.x >= 0 && layout.y >= 0 && layout.x + layout.width <= w && layout.y + layout.height <= h

describe('canvas orientation', () => {
  it('defaults to landscape 1920x1080 without window', async () => {
    const c = await import('./constants')
    expect(c.canvasOrientation).toBe('landscape')
    expect([c.canvasWidth, c.canvasHeight]).toEqual([1920, 1080])
    expect(c.frontendStateProfileQuery).toBe('')
    expect(c.canvasBroadcastChannelName).toBe('app-canvas-window')
  })

  it('switches to portrait 1080x1920 with ?orientation=portrait', async () => {
    vi.stubGlobal('window', { location: { search: '?orientation=portrait' } })
    const c = await import('./constants')
    expect(c.canvasOrientation).toBe('portrait')
    expect([c.canvasWidth, c.canvasHeight]).toEqual([1080, 1920])
    expect(c.frontendStateProfileQuery).toBe('?profile=portrait')
    expect(c.canvasBroadcastChannelName).toBe('app-canvas-window:portrait')
    expect(c.defaultCommentCardLayout).toEqual(c.portraitLayoutDefaults.commentCardLayout)
  })

  it('keeps both default layout sets inside their canvas', async () => {
    const c = await import('./constants')
    for (const layout of Object.values(c.landscapeLayoutDefaults)) expect(fits(layout, 1920, 1080)).toBe(true)
    for (const layout of Object.values(c.portraitLayoutDefaults)) expect(fits(layout, 1080, 1920)).toBe(true)
  })

  it('pins the exact landscape and portrait layout default values', async () => {
    const c = await import('./constants')
    expect(c.portraitLayoutDefaults).toEqual({
      liveChatLayout: { x: 24, y: 400, width: 500, height: 460 },
      speechCardLayout: { x: 40, y: 1660, width: 1000, height: 218, alpha: 0.88 },
      commentCardLayout: { x: 24, y: 84, width: 1032, height: 300, alpha: 0.5 },
    })
    expect(c.landscapeLayoutDefaults).toEqual({
      liveChatLayout: { x: 24, y: 84, width: 420, height: 892 },
      speechCardLayout: { x: 690, y: 820, width: 840, height: 218, alpha: 0.88 },
      commentCardLayout: { x: 1596, y: 84, width: 300, height: 446, alpha: 0.5 },
    })
  })
})

describe('frontendStateUrl', () => {
  it('appends the profile query only in portrait', async () => {
    let http = await import('./lib/http')
    expect(http.frontendStateUrl('/frontend/settings')).toBe('/frontend/settings')
    vi.resetModules()
    vi.stubGlobal('window', { location: { search: '?orientation=portrait' } })
    http = await import('./lib/http')
    expect(http.frontendStateUrl('/frontend/portrait-transform')).toBe('/frontend/portrait-transform?profile=portrait')
  })
})
