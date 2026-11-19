// Prohibited-terms (NG word) CRUD state, extracted from App.tsx.

import { useCallback, useState } from 'react'
import { prohibitedTermsFromPayload } from '../lib/dictionary'
import { requestJson } from '../lib/http'
import type { DictionaryEntry, ProhibitedTermsDictionaryPayload } from '../types'

export function useProhibitedTerms() {
  const [prohibitedTerms, setProhibitedTerms] = useState<DictionaryEntry[]>([])
  const [prohibitedDraftTerms, setProhibitedDraftTerms] = useState<DictionaryEntry[]>([])
  const [prohibitedTermsPath, setProhibitedTermsPath] = useState('')
  const [prohibitedTermsReply, setProhibitedTermsReply] = useState('')
  const [prohibitedTermsStatus, setProhibitedTermsStatus] = useState('')
  const [prohibitedTermsSaving, setProhibitedTermsSaving] = useState(false)
  const [prohibitedTermsBrowserOpen, setProhibitedTermsBrowserOpen] = useState(false)

  const loadProhibitedTerms = useCallback(async () => {
    try {
      const payload = await requestJson<ProhibitedTermsDictionaryPayload>('/prohibited_terms/dictionary')
      setProhibitedTerms(prohibitedTermsFromPayload(payload))
      setProhibitedTermsPath(payload.path)
      setProhibitedTermsReply(payload.reply)
      setProhibitedTermsStatus('Loaded')
    } catch (err) {
      setProhibitedTermsStatus(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const saveProhibitedTermsEntries = useCallback(async (entriesToSave: DictionaryEntry[], statusMessage: string) => {
    setProhibitedTermsSaving(true)
    setProhibitedTermsStatus('')
    try {
      const terms = Array.from(new Set(entriesToSave.map((entry) => entry.source.trim()).filter(Boolean)))
      const payload = await requestJson<ProhibitedTermsDictionaryPayload>('/prohibited_terms/dictionary', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ terms }),
      })
      setProhibitedTerms(prohibitedTermsFromPayload(payload))
      setProhibitedTermsPath(payload.path)
      setProhibitedTermsReply(payload.reply)
      setProhibitedTermsStatus(statusMessage)
      return true
    } catch (err) {
      setProhibitedTermsStatus(err instanceof Error ? err.message : String(err))
      return false
    } finally {
      setProhibitedTermsSaving(false)
    }
  }, [])

  const saveProhibitedTerms = useCallback(async () => {
    const mergedEntries = [...prohibitedTerms, ...prohibitedDraftTerms]
    const saved = await saveProhibitedTermsEntries(mergedEntries, 'Saved')
    if (saved) setProhibitedDraftTerms([])
  }, [prohibitedDraftTerms, prohibitedTerms, saveProhibitedTermsEntries])

  const addProhibitedTerm = useCallback(() => {
    setProhibitedDraftTerms((items) => [
      ...items,
      { id: `prohibited-new-${Date.now()}`, source: '', reading: '' },
    ])
  }, [])

  const updateProhibitedTerm = useCallback((id: string, value: string) => {
    setProhibitedDraftTerms((items) => items.map((entry) => (entry.id === id ? { ...entry, source: value } : entry)))
  }, [])

  const removeProhibitedTerm = useCallback((id: string) => {
    setProhibitedDraftTerms((items) => items.filter((entry) => entry.id !== id))
  }, [])

  const removeRegisteredProhibitedTerm = useCallback((id: string) => {
    const nextEntries = prohibitedTerms.filter((entry) => entry.id !== id)
    void saveProhibitedTermsEntries(nextEntries, 'Deleted')
  }, [prohibitedTerms, saveProhibitedTermsEntries])

  return {
    prohibitedTerms, prohibitedDraftTerms, prohibitedTermsPath, prohibitedTermsReply,
    prohibitedTermsStatus, prohibitedTermsSaving, prohibitedTermsBrowserOpen, setProhibitedTermsBrowserOpen,
    loadProhibitedTerms, saveProhibitedTerms, addProhibitedTerm, updateProhibitedTerm,
    removeProhibitedTerm, removeRegisteredProhibitedTerm,
  }
}
