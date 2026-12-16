import { useEffect, useRef } from 'react'

// Loops asset/BGM/bgm.mp3 (served by vite.config.ts) for as long as the page is open.
// Nothing plays when the file does not exist.
export function useBgm(volume: number, muted: boolean) {
  const gainRef = useRef<GainNode | null>(null)
  const level = volume / 100
  const levelRef = useRef(level)

  useEffect(() => {
    levelRef.current = level
    if (gainRef.current) gainRef.current.gain.value = level
  }, [level])

  useEffect(() => {
    if (muted) return undefined
    const audio = new Audio('/frontend/bgm')
    audio.loop = true
    // The volume goes through a GainNode because OBS ignores audio.volume when
    // "Control audio via OBS" is on.
    const context = new AudioContext()
    const gain = context.createGain()
    gain.gain.value = levelRef.current
    gainRef.current = gain
    context.createMediaElementSource(audio).connect(gain).connect(context.destination)

    // Browsers (not OBS) refuse to start sound before the first click or key press.
    const start = () => {
      if (context.state !== 'running') void context.resume().catch(() => undefined)
      if (audio.paused) void audio.play().catch(() => undefined)
    }
    start()
    window.addEventListener('pointerdown', start)
    window.addEventListener('keydown', start)
    return () => {
      window.removeEventListener('pointerdown', start)
      window.removeEventListener('keydown', start)
      audio.pause()
      gainRef.current = null
      void context.close()
    }
  }, [muted])
}
