// Canvas 2D drawing helpers (backgrounds, captions, overlays), extracted from App.tsx.

import { accentPurple } from '../constants'
import { hexToRgb, hexToRgba } from './format'
import { normalizeSpeechCardLayout } from './normalize'
import type { GazePointer, SpeechCardLayout, ThemeColors } from '../types'

// Fills the current path with a white/`color` gingham check.
export function fillGingham(context: CanvasRenderingContext2D, width: number, height: number, color: string) {
  const cell = 30
  context.save()
  context.clip()
  context.fillStyle = '#ffffff'
  context.fillRect(0, 0, width, height)
  context.fillStyle = color
  // Translucent columns and rows: the crossings come out darker.
  context.globalAlpha = 0.6
  for (let x = 0; x < width; x += cell * 2) context.fillRect(x, 0, cell, height)
  for (let y = 0; y < height; y += cell * 2) context.fillRect(0, y, width, cell)
  context.restore()
}

export function drawAiriWaveBackground(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  timeMs: number,
  waveColor: string,
  canvasColor: string,
) {
  context.fillStyle = canvasColor
  context.fillRect(0, 0, width, height)

  const linkedColor = hexToRgb(waveColor)
  context.strokeStyle = `rgba(${linkedColor.r}, ${linkedColor.g}, ${linkedColor.b}, 0.24)`
  context.lineWidth = 2
  const crossSpacing = 50
  const crossArm = 6
  for (let y = 12; y <= height + crossSpacing; y += crossSpacing / 2) {
    const offsetX = Math.floor(y / (crossSpacing / 2)) % 2 === 0 ? 0 : crossSpacing / 2
    for (let x = offsetX; x <= width + crossSpacing; x += crossSpacing) {
      context.beginPath()
      context.moveTo(x - crossArm, y)
      context.lineTo(x + crossArm, y)
      context.moveTo(x, y - crossArm)
      context.lineTo(x, y + crossArm)
      context.stroke()
    }
  }

  const waveHeight = 150
  const amplitude = 28
  const waveLength = 520
  const offset = ((timeMs / 1000) * 52) % waveLength
  const baseY = waveHeight - amplitude
  context.beginPath()
  context.moveTo(0, 0)
  context.lineTo(0, baseY)
  for (let x = 0; x <= width + 4; x += 4) {
    const y = baseY + Math.sin(((x + offset) / waveLength) * Math.PI * 2) * amplitude
    context.lineTo(x, y)
  }
  context.lineTo(width, 0)
  context.closePath()
  fillGingham(context, width, height, waveColor)

  context.save()
  context.beginPath()
  context.moveTo(0, baseY)
  for (let x = 0; x <= width + 4; x += 4) {
    const y = baseY + Math.sin(((x + offset) / waveLength) * Math.PI * 2) * amplitude
    context.lineTo(x, y)
  }
  context.strokeStyle = accentPurple
  context.lineWidth = 2
  context.shadowColor = 'rgba(168, 85, 247, 0.35)'
  context.shadowBlur = 8
  context.stroke()
  context.restore()
}

export function drawStarPath(context: CanvasRenderingContext2D, x: number, y: number, outerRadius: number, innerRadius: number) {
  context.beginPath()
  for (let point = 0; point < 10; point += 1) {
    const radius = point % 2 === 0 ? outerRadius : innerRadius
    const angle = -Math.PI / 2 + (point * Math.PI) / 5
    const px = x + Math.cos(angle) * radius
    const py = y + Math.sin(angle) * radius
    if (point === 0) {
      context.moveTo(px, py)
    } else {
      context.lineTo(px, py)
    }
  }
  context.closePath()
}

export function drawStarParticles(context: CanvasRenderingContext2D, width: number, height: number, timeMs: number) {
  const particleCount = 34
  const travelStart = -140
  const travelEnd = width + 140
  const travelWidth = travelEnd - travelStart
  const topLimit = 160
  const bottomLimit = Math.round(height * 0.72)
  const colors = ['rgba(168, 85, 247, 0.58)', 'rgba(244, 114, 182, 0.5)', 'rgba(34, 211, 238, 0.42)', 'rgba(255, 255, 255, 0.72)']

  context.save()
  context.globalCompositeOperation = 'source-over'
  for (let index = 0; index < particleCount; index += 1) {
    const seed = index * 97
    const speed = 42 + (seed % 44)
    const phase = (seed * 13) % travelWidth
    const progress = travelWidth - (((timeMs / 1000) * speed + phase) % travelWidth)
    const x = travelStart + progress
    const lane = (seed * 29) % Math.max(bottomLimit - topLimit, 1)
    const drift = Math.sin(timeMs / 900 + index) * 14
    const y = topLimit + lane + drift
    const size = 4 + (seed % 7)
    const alphaPulse = 0.62 + Math.sin(timeMs / 450 + index * 0.7) * 0.22

    context.save()
    context.translate(x, y)
    context.rotate(timeMs / 1800 + index)
    context.globalAlpha = Math.max(0.25, alphaPulse)
    context.shadowColor = 'rgba(168, 85, 247, 0.34)'
    context.shadowBlur = size * 1.6
    drawStarPath(context, 0, 0, size, size * 0.45)
    context.fillStyle = colors[index % colors.length]
    context.fill()
    context.restore()
  }
  context.restore()
}


export function visibleSpeechText(text: string, progress: number) {
  const chars = Array.from(text)
  if (chars.length === 0) return ''
  const count = Math.max(1, Math.ceil(chars.length * Math.min(Math.max(progress, 0), 1)))
  return chars.slice(0, count).join('')
}

export function wrapCanvasText(context: CanvasRenderingContext2D, text: string, maxWidth: number, maxLines = Number.MAX_SAFE_INTEGER) {
  const lines: string[] = []
  let current = ''

  for (const char of Array.from(text)) {
    if (char === '\n') {
      lines.push(current)
      current = ''
      continue
    }

    const next = `${current}${char}`
    if (context.measureText(next).width > maxWidth && current) {
      lines.push(current)
      current = char
    } else {
      current = next
    }

    if (lines.length >= maxLines) break
  }

  if (lines.length < maxLines && current) lines.push(current)
  return lines.slice(0, maxLines)
}

export function drawGazePointer(context: CanvasRenderingContext2D, pointer: GazePointer, timeMs: number) {
  const rotation = timeMs / 760
  const radius = 28
  const innerRadius = 8
  context.save()
  context.translate(pointer.x, pointer.y)
  context.rotate(rotation)
  context.beginPath()
  for (let index = 0; index < 3; index += 1) {
    const angle = -Math.PI / 2 + (Math.PI * 2 * index) / 3
    const x = Math.cos(angle) * radius
    const y = Math.sin(angle) * radius
    if (index === 0) context.moveTo(x, y)
    else context.lineTo(x, y)
  }
  context.closePath()
  context.fillStyle = 'rgba(168, 85, 247, 0.28)'
  context.fill()
  context.strokeStyle = 'rgba(244, 114, 182, 0.94)'
  context.lineWidth = 3
  context.stroke()
  context.beginPath()
  context.arc(0, 0, innerRadius, 0, Math.PI * 2)
  context.fillStyle = 'rgba(34, 211, 238, 0.9)'
  context.fill()
  context.strokeStyle = 'rgba(255, 255, 255, 0.86)'
  context.lineWidth = 2
  context.stroke()
  context.restore()
}

export function fillRoundedRect(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
) {
  const safeRadius = Math.max(0, Math.min(radius, width / 2, height / 2))
  context.beginPath()
  context.moveTo(x + safeRadius, y)
  context.lineTo(x + width - safeRadius, y)
  context.quadraticCurveTo(x + width, y, x + width, y + safeRadius)
  context.lineTo(x + width, y + height - safeRadius)
  context.quadraticCurveTo(x + width, y + height, x + width - safeRadius, y + height)
  context.lineTo(x + safeRadius, y + height)
  context.quadraticCurveTo(x, y + height, x, y + height - safeRadius)
  context.lineTo(x, y + safeRadius)
  context.quadraticCurveTo(x, y, x + safeRadius, y)
  context.closePath()
  context.fill()
}

// カードのスタイル「かわいい」で発話カードが出た瞬間の「ぽよん」(0.3 秒、0.9 → 1.06 → 1 倍)。
// 経過時間の外 (始まる前・終わった後) は 1 倍。
export function cutePopScale(elapsedMs: number): number {
  const t = elapsedMs / 300
  if (!(t >= 0 && t < 1)) return 1
  return t < 0.5 ? 0.9 + 0.32 * t : 1.06 - 0.12 * (t - 0.5)
}

export function drawSpeechCaption(context: CanvasRenderingContext2D, text: string, colors: Pick<ThemeColors, 'speechBackground' | 'speechText' | 'speechOutline'>, layout: SpeechCardLayout, scale = 1) {
  const panel = normalizeSpeechCardLayout(layout)
  if (scale !== 1) {
    const centerX = panel.x + panel.width / 2
    const centerY = panel.y + panel.height / 2
    context.save()
    context.translate(centerX, centerY)
    context.scale(scale, scale)
    context.translate(-centerX, -centerY)
    drawSpeechCaption(context, text, colors, layout)
    context.restore()
    return
  }
  const padding = Math.max(24, Math.min(44, Math.round(panel.width * 0.052)))
  const radius = Math.max(18, Math.min(34, Math.round(panel.height * 0.16)))

  context.save()
  context.fillStyle = hexToRgba(colors.speechBackground, panel.alpha)
  fillRoundedRect(context, panel.x, panel.y, panel.width, panel.height, radius)
  context.restore()

  const trimmed = text.trim()
  if (!trimmed) return

  const maxWidth = panel.width - padding * 2
  const verticalPadding = 28
  let fontSize = 42
  let lineHeight = 0
  let lines: string[] = []
  let maxLines = 3

  context.save()
  context.textAlign = 'center'
  context.textBaseline = 'top'
  context.fillStyle = colors.speechText
  context.strokeStyle = colors.speechOutline
  context.lineJoin = 'round'

  for (let size = 42; size >= 24; size -= 2) {
    fontSize = size
    lineHeight = Math.round(size * 1.34)
    context.font = `700 ${fontSize}px "Nunito Variable", "Nunito", "Kiwi Maru", "Yu Gothic", "Meiryo", sans-serif`
    const wrapped = wrapCanvasText(context, trimmed, maxWidth)
    maxLines = Math.max(1, Math.floor((panel.height - verticalPadding * 2) / lineHeight))
    lines = wrapped.length <= maxLines || size === 24 ? wrapped.slice(0, maxLines) : []
    if (lines.length > 0) break
  }

  if (lines.length >= maxLines) {
    const wrappedAll = wrapCanvasText(context, trimmed, maxWidth)
    if (wrappedAll.length > maxLines) {
      lines = wrappedAll.slice(0, maxLines)
      const lastIndex = lines.length - 1
      while (lines[lastIndex].length > 1 && context.measureText(`${lines[lastIndex]}...`).width > maxWidth) {
        lines[lastIndex] = lines[lastIndex].slice(0, -1)
      }
      lines[lastIndex] = `${lines[lastIndex]}...`
    }
  }

  const textHeight = lines.length * lineHeight
  const startY = panel.y + Math.max(verticalPadding, Math.round((panel.height - textHeight) / 2))
  // Outline: the stroke is drawn behind the fill so the text stays crisp.
  context.lineWidth = Math.max(2, Math.round(fontSize * 0.10))
  lines.forEach((line, index) => {
    const lineY = startY + index * lineHeight
    context.strokeText(line, panel.x + panel.width / 2, lineY, maxWidth)
    context.fillText(line, panel.x + panel.width / 2, lineY, maxWidth)
  })
  context.restore()
}

export function drawPortraitImage(
  context: CanvasRenderingContext2D,
  image: CanvasImageSource,
  x: number,
  y: number,
  width: number,
  height: number,
) {
  context.drawImage(image, x, y, width, height)
}

// Soft white chroma key for the white-background JPEG face frames. Replaces a hard
// `RGB >= high -> alpha 0` cut with an anti-aliased ramp over a band below `high`,
// so JPEG noise near white yields gradual alpha (less flicker) and edges are smooth.
// Whiteness is min(R,G,B) so saturated bright colors are kept. With `defringe`, the
// white spill is un-mixed from ramp pixels so no white halo remains on non-white
// backgrounds. Mutates `data` (an RGBA Uint8ClampedArray) in place.
export function applySoftWhiteKey(
  data: Uint8ClampedArray,
  opts: { high: number; band: number; defringe: boolean },
) {
  const high = opts.high
  const band = Math.max(0, opts.band)
  const low = high - band
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i]
    const g = data[i + 1]
    const b = data[i + 2]
    const whiteness = r < g ? (r < b ? r : b) : g < b ? g : b
    if (whiteness >= high) {
      data[i + 3] = 0
    } else if (band > 0 && whiteness > low) {
      const t = (high - whiteness) / band // coverage: 0 at `high`, 1 at `low`
      data[i + 3] = Math.round(data[i + 3] * t)
      if (opts.defringe && t > 0 && t < 1) {
        const inv = 1 / t
        const spill = 255 * (1 - t)
        data[i] = (r - spill) * inv // Uint8ClampedArray clamps + rounds on assign
        data[i + 1] = (g - spill) * inv
        data[i + 2] = (b - spill) * inv
      }
    }
  }
}

// Server-provided alpha (BiRefNet matting) for frames packed as [RGB | mask].
// `maskData` is RGBA pixels of the mask half rendered at the same size; its red
// channel is the alpha. With `defringe`, the white-background mix is inverted
// on semi-transparent pixels (c' = (c - 255*(1-a)) / a, same math as the white
// key above) so hair edges carry no white halo. Mutates `data` in place.
export function applyServerAlphaMask(
  data: Uint8ClampedArray,
  maskData: Uint8ClampedArray,
  opts: { defringe: boolean },
) {
  for (let i = 0; i < data.length; i += 4) {
    const alpha = maskData[i]
    data[i + 3] = Math.round((data[i + 3] * alpha) / 255)
    if (opts.defringe && alpha > 0 && alpha < 255) {
      const t = alpha / 255
      const inv = 1 / t
      const spill = 255 * (1 - t)
      data[i] = (data[i] - spill) * inv // Uint8ClampedArray clamps + rounds on assign
      data[i + 1] = (data[i + 1] - spill) * inv
      data[i + 2] = (data[i + 2] - spill) * inv
    }
  }
}
