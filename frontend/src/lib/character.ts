// The character this frontend is showing. The name comes from the brain (GET /api/character),
// so nothing about a specific character is hard-coded in the UI.

export type CharacterInfo = { name: string; callNames: string[]; reading: string; firstPerson: string }

const FALLBACK: CharacterInfo = { name: 'AI', callNames: ['AI'], reading: '', firstPerson: '' }

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string' && v !== '') : []
}

// Returns null when the brain is unreachable or answers badly, so callers can tell a real
// character from the fallback and retry.
export async function loadCharacter(fetchFn: typeof fetch = fetch): Promise<CharacterInfo | null> {
  try {
    const response = await fetchFn('/api/character')
    if (!response.ok) return null
    const body = (await response.json()) as Record<string, unknown>
    const name = typeof body.name === 'string' && body.name !== '' ? body.name : FALLBACK.name
    const callNames = strings(body.call_names)
    return {
      name,
      callNames: callNames.length > 0 ? callNames : [name],
      reading: typeof body.reading === 'string' ? body.reading : '',
      firstPerson: typeof body.first_person === 'string' ? body.first_person : '',
    }
  } catch {
    return null
  }
}

export async function fetchCharacter(fetchFn: typeof fetch = fetch): Promise<CharacterInfo> {
  return (await loadCharacter(fetchFn)) ?? FALLBACK
}

// Plain substring match (no regular expressions), so names such as "ユイ+" are safe.
export function isCalled(text: string, callNames: string[]): boolean {
  return callNames.some((name) => name !== '' && text.includes(name))
}
