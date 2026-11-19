// Viseme (mouth-shape) preset editor state with debounced save, extracted from App.tsx.
// Tracks one table per tab: 'default' plus the 8 Plutchik emotions. Emotion tabs that
// have never been edited mirror 'default' live; editing one forks it independently.

import { useCallback, useRef, useState } from 'react'
import { defaultVisemePresets, plutchikEmotions } from '../constants'
import { requestJson } from '../lib/http'
import {
  applyVisemeDraftEdit, normalizeVisemePresets, resetVisemeDraftEmotion, visemeDraftsFromPayload, visemeSavePayload,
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
  const [activeVisemeTab, setActiveVisemeTab] = useState<VisemeTabKey>('default')
  const [editedVisemeEmotions, setEditedVisemeEmotions] = useState<Set<PlutchikEmotion>>(new Set())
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
      setEditedVisemeEmotions(new Set(editedEmotions))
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
        setEditedVisemeEmotions(new Set(editedEmotions))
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

  const updateVisemeDraft = useCallback((tab: VisemeTabKey, viseme: VisemeKey, key: MouthParamKey, value: number) => {
    const { next, editedEmotions } = applyVisemeDraftEdit(
      visemeDraftsByTabRef.current, visemeEditedEmotionsRef.current, tab, viseme, key, value,
    )
    visemeDraftsByTabRef.current = next
    visemeEditedEmotionsRef.current = editedEmotions
    setVisemeDraftsByTab(next)
    setEditedVisemeEmotions(new Set(editedEmotions))
    queueVisemePresetSave(next)
  }, [queueVisemePresetSave])

  const resetVisemeEmotion = useCallback((emotion: PlutchikEmotion) => {
    const { next, editedEmotions } = resetVisemeDraftEmotion(
      visemeDraftsByTabRef.current, visemeEditedEmotionsRef.current, emotion,
    )
    visemeDraftsByTabRef.current = next
    visemeEditedEmotionsRef.current = editedEmotions
    setVisemeDraftsByTab(next)
    setEditedVisemeEmotions(new Set(editedEmotions))
    queueVisemePresetSave(next)
  }, [queueVisemePresetSave])

  return {
    visemeDraftsByTab,
    activeVisemeTab,
    setActiveVisemeTab,
    editedVisemeEmotions,
    visemePresetPath,
    visemePresetStatus,
    visemePresetSaving,
    loadVisemePresets,
    updateVisemeDraft,
    resetVisemeEmotion,
  }
}
