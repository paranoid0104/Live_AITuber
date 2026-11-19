// TTS reading dictionary CRUD state, extracted from App.tsx.

import { useCallback, useState } from 'react'
import { dictionaryEntriesFromPayload } from '../lib/dictionary'
import { requestJson } from '../lib/http'
import type { DictionaryEntry, ReadingSuggestion, ReadingSuggestionsPayload, TtsDictionaryPayload } from '../types'

export function useDictionary() {
  const [dictionaryEntries, setDictionaryEntries] = useState<DictionaryEntry[]>([])
  const [dictionaryLoaded, setDictionaryLoaded] = useState(false)
  const [dictionaryDraftEntries, setDictionaryDraftEntries] = useState<DictionaryEntry[]>([])
  const [dictionaryPath, setDictionaryPath] = useState('')
  const [dictionaryStatus, setDictionaryStatus] = useState('')
  const [dictionarySaving, setDictionarySaving] = useState(false)
  const [dictionaryBrowserOpen, setDictionaryBrowserOpen] = useState(false)
  const [suggestions, setSuggestions] = useState<ReadingSuggestion[]>([])
  const [suggestionsLoaded, setSuggestionsLoaded] = useState(false)
  const [suggestionsStatus, setSuggestionsStatus] = useState('')

  const loadSuggestions = useCallback(async () => {
    try {
      const payload = await requestJson<ReadingSuggestionsPayload>('/tts/dictionary/suggestions')
      setSuggestions(payload.suggestions)
      setSuggestionsLoaded(true)
    } catch (err) {
      setSuggestionsStatus(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const loadDictionary = useCallback(async () => {
    try {
      const payload = await requestJson<TtsDictionaryPayload>('/tts/dictionary')
      setDictionaryEntries(dictionaryEntriesFromPayload(payload))
      setDictionaryPath(payload.path)
      setDictionaryLoaded(true)
      setDictionaryStatus('Loaded')
    } catch (err) {
      setDictionaryStatus(err instanceof Error ? err.message : String(err))
    }
    // suggestions ロードは辞書ロードに便乗させる (Face-react 起動待ちのリトライ effect を再利用するため)。
    void loadSuggestions()
  }, [loadSuggestions])

  const resolveSuggestion = useCallback(async (word: string, reading: string, action: 'approve' | 'reject') => {
    setSuggestionsStatus('')
    try {
      const payload = await requestJson<ReadingSuggestionsPayload>('/tts/dictionary/suggestions/resolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ word, reading, action }),
      })
      setSuggestions(payload.suggestions)
      if (action === 'approve') {
        // 承認した語は手動辞書に入るので、登録済み一覧も最新化しておく。
        void loadDictionary()
      }
      setSuggestionsStatus(action === 'approve' ? `Approved: ${word}` : `Rejected: ${word}`)
    } catch (err) {
      setSuggestionsStatus(err instanceof Error ? err.message : String(err))
    }
  }, [loadDictionary])

  const saveDictionaryEntries = useCallback(async (entriesToSave: DictionaryEntry[], statusMessage: string) => {
    setDictionarySaving(true)
    setDictionaryStatus('')
    try {
      const entries = entriesToSave.reduce<Record<string, string>>((acc, entry) => {
        const source = entry.source.trim()
        const reading = entry.reading.trim()
        if (source && reading) acc[source] = reading
        return acc
      }, {})
      const payload = await requestJson<TtsDictionaryPayload>('/tts/dictionary', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ entries }),
      })
      setDictionaryEntries(dictionaryEntriesFromPayload(payload))
      setDictionaryPath(payload.path)
      setDictionaryStatus(statusMessage)
      return true
    } catch (err) {
      setDictionaryStatus(err instanceof Error ? err.message : String(err))
      return false
    } finally {
      setDictionarySaving(false)
    }
  }, [])

  const saveDictionary = useCallback(async () => {
    // read-before-write: 保存直前にサーバーの最新辞書を取り直してマージする。
    // 起動直後に Face-react 未起動でロード失敗したまま Save すると
    // 「空 + 新規分」で既存辞書を上書き消去してしまうのを防ぐ。
    let baseEntries = dictionaryEntries
    try {
      const payload = await requestJson<TtsDictionaryPayload>('/tts/dictionary')
      baseEntries = dictionaryEntriesFromPayload(payload)
      setDictionaryPath(payload.path)
    } catch (err) {
      if (!dictionaryLoaded) {
        setDictionaryStatus(`Save aborted: dictionary not loaded yet (${err instanceof Error ? err.message : String(err)})`)
        return
      }
    }
    const mergedEntries = [...baseEntries, ...dictionaryDraftEntries]
    const saved = await saveDictionaryEntries(mergedEntries, 'Saved')
    if (saved) {
      setDictionaryDraftEntries([])
      setDictionaryLoaded(true)
    }
  }, [dictionaryDraftEntries, dictionaryEntries, dictionaryLoaded, saveDictionaryEntries])

  const addDictionaryEntry = useCallback(() => {
    setDictionaryDraftEntries((items) => [
      ...items,
      { id: `new-${Date.now()}`, source: '', reading: '' },
    ])
  }, [])

  const updateDictionaryEntry = useCallback((id: string, field: 'source' | 'reading', value: string) => {
    setDictionaryDraftEntries((items) => items.map((entry) => (entry.id === id ? { ...entry, [field]: value } : entry)))
  }, [])

  const removeDictionaryEntry = useCallback((id: string) => {
    setDictionaryDraftEntries((items) => items.filter((entry) => entry.id !== id))
  }, [])

  const removeRegisteredDictionaryEntry = useCallback((id: string) => {
    const nextEntries = dictionaryEntries.filter((entry) => entry.id !== id)
    void saveDictionaryEntries(nextEntries, 'Deleted')
  }, [dictionaryEntries, saveDictionaryEntries])

  return {
    dictionaryEntries, dictionaryDraftEntries, dictionaryPath, dictionaryStatus, dictionarySaving, dictionaryLoaded,
    dictionaryBrowserOpen, setDictionaryBrowserOpen,
    loadDictionary, saveDictionary, addDictionaryEntry, updateDictionaryEntry,
    removeDictionaryEntry, removeRegisteredDictionaryEntry,
    suggestions, suggestionsLoaded, suggestionsStatus, loadSuggestions, resolveSuggestion,
  }
}
