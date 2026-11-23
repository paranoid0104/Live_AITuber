// Personality (persona.md) editor state: brain の GET/PUT /api/persona を読み書きする。

import { useCallback, useState } from 'react'
import { requestJson } from '../lib/http'

type PersonaPayload = { text: string; path: string }

export function usePersona() {
  const [personaText, setPersonaText] = useState('')
  const [personaDraft, setPersonaDraft] = useState('')
  const [personaPath, setPersonaPath] = useState('')
  const [personaStatus, setPersonaStatus] = useState('')
  const [personaSaving, setPersonaSaving] = useState(false)

  const applyPayload = (payload: PersonaPayload) => {
    setPersonaText(payload.text)
    setPersonaDraft(payload.text)
    setPersonaPath(payload.path)
  }

  const loadPersona = useCallback(async () => {
    try {
      applyPayload(await requestJson<PersonaPayload>('/api/persona'))
      setPersonaStatus('Loaded')
    } catch (err) {
      setPersonaStatus(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const savePersona = useCallback(async (text: string) => {
    setPersonaSaving(true)
    setPersonaStatus('')
    try {
      applyPayload(await requestJson<PersonaPayload>('/api/persona', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      }))
      setPersonaStatus('Saved. The next reply uses this personality.')
    } catch (err) {
      setPersonaStatus(err instanceof Error ? err.message : String(err))
    } finally {
      setPersonaSaving(false)
    }
  }, [])

  return {
    personaText, personaDraft, setPersonaDraft, personaPath, personaStatus, personaSaving,
    loadPersona, savePersona,
  }
}
