// Pure number/color/time formatting helpers, extracted from App.tsx.

export function clampNumber(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value))
}

// 縦型ライブチャットの吹き出しの文字サイズ (px)。32px で 2 行に収まる長さまではそのまま、
// 長いと吹き出しの高さがほぼ変わらないよう縮める (文字が占める面積 = 文字数 × サイズ² × 行の高さ / 幅)。
// 本文の幅は .messageList の枠と余白・吹き出し 85%・吹き出しの余白・アイコン分の字下げを引いたもの。
// ponytail: 文字数で見積もるだけ (半角も 1 文字)。ずれが目立つなら実際の高さを測って縮める。
export function portraitChatFontSize(text: string, cardWidth: number) {
  const textWidth = Math.max(100, (cardWidth - 32) * 0.85 - 86)
  return Math.round(clampNumber(7.5 * Math.sqrt(textWidth / Math.max(1, [...text].length)), 18, 32))
}

export function hexToRgb(value: string) {
  const match = /^#?([0-9a-f]{6})$/i.exec(value)
  if (!match) return { r: 255, g: 255, b: 255 }
  const parsed = Number.parseInt(match[1], 16)
  return {
    r: (parsed >> 16) & 255,
    g: (parsed >> 8) & 255,
    b: parsed & 255,
  }
}

export function hexToRgba(value: string, alpha: number) {
  const color = hexToRgb(value)
  return `rgba(${color.r}, ${color.g}, ${color.b}, ${alpha})`
}

export function formatMs(value?: number) {
  if (value === undefined) return '-'
  if (value >= 1000) return `${(value / 1000).toFixed(2)}s`
  return `${value.toFixed(0)}ms`
}

export function sampleTopColor(image: HTMLImageElement | HTMLVideoElement) {
  const sampleWidth = 96
  const sampleHeight = 54
  const topHeight = 10
  const canvas = document.createElement('canvas')
  canvas.width = sampleWidth
  canvas.height = sampleHeight
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) return '#ffffff'

  const imageWidth = (image instanceof HTMLVideoElement ? image.videoWidth : image.naturalWidth) || sampleWidth
  const imageHeight = (image instanceof HTMLVideoElement ? image.videoHeight : image.naturalHeight) || sampleHeight
  const scale = Math.max(sampleWidth / imageWidth, sampleHeight / imageHeight)
  const drawWidth = imageWidth * scale
  const drawHeight = imageHeight * scale
  const drawX = (sampleWidth - drawWidth) / 2
  const drawY = (sampleHeight - drawHeight) / 2

  context.drawImage(image, drawX, drawY, drawWidth, drawHeight)
  const data = context.getImageData(0, 0, sampleWidth, topHeight).data
  let red = 0
  let green = 0
  let blue = 0
  let count = 0

  for (let index = 0; index < data.length; index += 4) {
    red += data[index]
    green += data[index + 1]
    blue += data[index + 2]
    count += 1
  }

  const toHex = (value: number) => Math.round(value / Math.max(count, 1)).toString(16).padStart(2, '0')
  return `#${toHex(red)}${toHex(green)}${toHex(blue)}`
}

export function nowTime() {
  return new Date().toLocaleTimeString('ja-JP', {
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function nowClockTime() {
  return new Date().toLocaleTimeString('ja-JP', {
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function nowDateLabel() {
  return new Date().toLocaleDateString('ja-JP', {
    month: 'long',
    day: 'numeric',
    weekday: 'short',
  })
}

export function timeFromIso(value?: string) {
  if (!value) return nowTime()
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return nowTime()
  return date.toLocaleTimeString('ja-JP', {
    hour: '2-digit',
    minute: '2-digit',
  })
}
