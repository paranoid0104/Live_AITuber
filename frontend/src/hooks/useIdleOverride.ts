// Idle emotion override (dev debug) state + load/update, extracted from App.tsx.

import { useCallback, useState, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { requestJson } from '../lib/http'
import type { IdleOverrideMode, IdleOverridePayload } from '../types'

export function useIdleOverride(opts: {
  idleStartRef: RefObject<number>
  setError: Dispatch<SetStateAction<string>>
}) {
  const { idleStartRef, setError } = opts
  const [idleOverrideMode, setIdleOverrideMode] = useState<IdleOverrideMode>('auto')
  const [idleOverrideSaving, setIdleOverrideSaving] = useState(false)

  const loadIdleOverride = useCallback(async () => {
    try {
      const data = await requestJson<IdleOverridePayload>('/debug/idle_emotion_override')
      setIdleOverrideMode(data.mode)
    } catch {
      setIdleOverrideMode('auto')
    }
  }, [])

  const updateIdleOverride = useCallback(async (mode: IdleOverrideMode) => {
    const previousMode = idleOverrideMode
    setIdleOverrideMode(mode)
    setIdleOverrideSaving(true)
    try {
      const data = await requestJson<IdleOverridePayload>('/debug/idle_emotion_override', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      })
      setIdleOverrideMode(data.mode)
      idleStartRef.current = performance.now()
    } catch (err) {
      setIdleOverrideMode(previousMode)
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setIdleOverrideSaving(false)
    }
  }, [idleOverrideMode, idleStartRef, setError])

  return { idleOverrideMode, idleOverrideSaving, loadIdleOverride, updateIdleOverride }
}
