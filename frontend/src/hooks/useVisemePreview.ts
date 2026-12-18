// Mouth-shape preview: POST the draft viseme params to Face-react and show the
// rendered frame. Debounced so a slider drag costs one render, not one per pixel.

import { useEffect, useRef, useState } from 'react'
import type { VisemeParams } from '../types'

// source: 話す時の顔画像のパス。変わったら同じ値でも描き直す。
export function useVisemePreview(params: VisemeParams | null, source = '') {
  const [visemePreviewUrl, setVisemePreviewUrl] = useState('')
  const [visemePreviewError, setVisemePreviewError] = useState('')
  const urlRef = useRef('')
  // 値が同じなら描き直さない (byTab は保存応答ごとに作り直されるので参照同一性は使えない)。
  const body = params ? JSON.stringify(params) : ''

  useEffect(() => {
    if (!body) return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      try {
        const response = await fetch('/expression.jpg?lip=true', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
        })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const blob = await response.blob()
        if (cancelled) return
        if (urlRef.current) URL.revokeObjectURL(urlRef.current)
        urlRef.current = URL.createObjectURL(blob)
        setVisemePreviewUrl(urlRef.current)
        setVisemePreviewError('')
      } catch (err) {
        if (!cancelled) setVisemePreviewError(err instanceof Error ? err.message : String(err))
      }
    }, 250)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [body, source])

  useEffect(() => () => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current)
  }, [])

  return { visemePreviewUrl, visemePreviewError }
}
