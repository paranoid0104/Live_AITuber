// Viseme (mouth-shape) preset editor state with debounced save, extracted from App.tsx.
// Only the 'default' table is editable. Per-emotion tables already in the preset file are
// kept and sent back on save, because the PUT replaces the whole file.

import { useCallback, useRef, useState } from 'react'
import { defaultVisemePresets, plutchikEmotions } from '../constants'
import { requestJson } from '../lib/http'
import {
  applyVisemeDraftEdit, normalizeVisemePresets, visemeDraftsFromPayload, visemeSavePayload,
} from '../lib/normalize'
import type {
  MouthParamKey, PlutchikEmotion, VisemeKey, VisemeParams, VisemePresetPayload, VisemeTabKey,
} from '../types'

type ByTab = Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>

function initialByTab(): ByTab {
  const base = normalizeVisemePresets(defaultVisemePresets)
  const byTab = { default: base } as ByTab
  for (const emotion of plutchikEmotions) byTab[emotion.id] = base
  return byTab
}

export function useVisemePresets() {
  const [visemeDraftsByTab, setVisemeDraftsByTab] = useState<ByTab>(initialByTab)
  const [visemePresetPath, setVisemePresetPath] = useState('')
  const [visemePresetStatus, setVisemePresetStatus] = useState('')
  const [visemePresetSaving, setVisemePresetSaving] = useState(false)
  const visemeDraftsByTabRef = useRef<ByTab>(initialByTab())
  const visemeEditedEmotionsRef = useRef<Set<PlutchikEmotion>>(new Set())
  const visemePendingSaveRef = useRef<ByTab | null>(null)
  const visemeSaveTimerRef = useRef<number | null>(null)
  const visemeSaveInFlightRef = useRef(false)

  const loadVisemePresets = useCallback(async () => {
    try {
      const payload = await requestJson<VisemePresetPayload>('/speech/viseme_presets')
      const { byTab, editedEmotions } = visemeDraftsFromPayload(payload)
      visemeDraftsByTabRef.current = byTab
      visemeEditedEmotionsRef.current = editedEmotions
      setVisemeDraftsByTab(byTab)
      setVisemePresetPath(payload.path || '')
      setVisemePresetStatus('Loaded')
    } catch (err) {
      setVisemePresetStatus(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const flushQueuedVisemePresets = useCallback(async () => {
    if (visemeSaveInFlightRef.current) return
    visemeSaveInFlightRef.current = true
    setVisemePresetSaving(true)
    setVisemePresetStatus('Saving...')
    try {
      while (visemePendingSaveRef.current) {
        const nextByTab = visemePendingSaveRef.current
        visemePendingSaveRef.current = null
        const body = visemeSavePayload(nextByTab, visemeEditedEmotionsRef.current)
        const payload = await requestJson<VisemePresetPayload>('/speech/viseme_presets', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        const { byTab, editedEmotions } = visemeDraftsFromPayload(payload)
        if (visemePendingSaveRef.current) continue
        visemeDraftsByTabRef.current = byTab
        visemeEditedEmotionsRef.current = editedEmotions
        setVisemeDraftsByTab(byTab)
        setVisemePresetPath(payload.path || '')
        setVisemePresetStatus('Saved')
      }
    } catch (err) {
      setVisemePresetStatus(err instanceof Error ? err.message : String(err))
    } finally {
      visemeSaveInFlightRef.current = false
      setVisemePresetSaving(false)
    }
  }, [])

  const queueVisemePresetSave = useCallback((nextByTab: ByTab) => {
    visemePendingSaveRef.current = nextByTab
    setVisemePresetSaving(true)
    setVisemePresetStatus('Saving...')
    if (visemeSaveTimerRef.current !== null) {
      window.clearTimeout(visemeSaveTimerRef.current)
    }
    visemeSaveTimerRef.current = window.setTimeout(() => {
      visemeSaveTimerRef.current = null
      void flushQueuedVisemePresets()
    }, 250)
  }, [flushQueuedVisemePresets])

  const updateVisemeDraft = useCallback((viseme: VisemeKey, key: MouthParamKey, value: number) => {
    const { next, editedEmotions } = applyVisemeDraftEdit(
      visemeDraftsByTabRef.current, visemeEditedEmotionsRef.current, 'default', viseme, key, value,
    )
    visemeDraftsByTabRef.current = next
    visemeEditedEmotionsRef.current = editedEmotions
    setVisemeDraftsByTab(next)
    queueVisemePresetSave(next)
  }, [queueVisemePresetSave])

  return {
    visemeDrafts: visemeDraftsByTab.default,
    visemePresetPath,
    visemePresetStatus,
    visemePresetSaving,
    loadVisemePresets,
    updateVisemeDraft,
  }
}
