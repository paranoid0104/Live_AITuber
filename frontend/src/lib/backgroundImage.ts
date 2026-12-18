// 背景画像のファイルを、設定に保存できる data URL にする。
import { canvasHeight, canvasWidth } from '../constants'

// localStorage は約 5MB、/frontend/settings は 10MB までなので、これより大きいファイルは縮めて圧縮し直す。
const keepOriginalBytes = 1_000_000

function readAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result ?? ''))
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(file)
  })
}

export async function backgroundImageUrl(file: File): Promise<string> {
  const objectUrl = URL.createObjectURL(file)
  try {
    const image = new Image()
    image.src = objectUrl
    await image.decode().catch(() => { throw new Error(`背景画像を読み込めません: ${file.name}`) })
    if (file.size <= keepOriginalBytes) return await readAsDataUrl(file)
    // 画面いっぱいに広げて描くので、画面を覆う大きさがあれば見た目は変わらない。
    const scale = Math.min(1, Math.max(canvasWidth / image.naturalWidth, canvasHeight / image.naturalHeight))
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(image.naturalWidth * scale)
    canvas.height = Math.round(image.naturalHeight * scale)
    const context = canvas.getContext('2d')
    if (!context) return await readAsDataUrl(file)
    context.imageSmoothingQuality = 'high'
    context.drawImage(image, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/webp', 0.92)
  } finally {
    URL.revokeObjectURL(objectUrl)
  }
}
