// TTS dictionary / prohibited-terms payload parsing, extracted from App.tsx.

import type { DictionaryEntry, ProhibitedTermsDictionaryPayload, TtsDictionaryPayload } from '../types'

export function dictionaryEntriesFromPayload(payload: TtsDictionaryPayload): DictionaryEntry[] {
  return Object.entries(payload.entries).map(([source, reading], index) => ({
    id: `${index}-${source}`,
    source,
    reading,
  }))
}

export function prohibitedTermsFromPayload(payload: ProhibitedTermsDictionaryPayload): DictionaryEntry[] {
  return payload.terms.map((term, index) => ({
    id: `${index}-${term}`,
    source: term,
    reading: '',
  }))
}
