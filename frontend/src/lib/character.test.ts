import { describe, expect, it } from 'vitest'
import { fetchCharacter, isCalled, loadCharacter } from './character'

describe('isCalled', () => {
  it('is plain substring', () => {
    expect(isCalled('ユイ+ちゃん', ['ユイ+'])).toBe(true)
    expect(isCalled('こんにちは', ['ユイ'])).toBe(false)
  })

  it('ignores empty call names', () => {
    expect(isCalled('こんにちは', [''])).toBe(false)
  })
})

describe('fetchCharacter', () => {
  it('falls back on error', async () => {
    const c = await fetchCharacter(async () => { throw new Error('down') })
    expect(c.name).toBe('AI')
    expect(c.callNames).toEqual(['AI'])
  })

  it('falls back on a non-ok response', async () => {
    const c = await fetchCharacter(async () => new Response('{}', { status: 500 }))
    expect(c.name).toBe('AI')
  })

  it('maps the brain payload', async () => {
    const body = { name: 'ユイ', call_names: ['ユイ', 'ゆい'], reading: 'ゆい', first_person: 'わたし' }
    const c = await fetchCharacter(async () => new Response(JSON.stringify(body)))
    expect(c).toEqual({ name: 'ユイ', callNames: ['ユイ', 'ゆい'], reading: 'ゆい', firstPerson: 'わたし' })
  })

  it('falls back to defaults for missing fields', async () => {
    const c = await fetchCharacter(async () => new Response(JSON.stringify({ name: 'ユイ' })))
    expect(c.name).toBe('ユイ')
    expect(c.callNames).toEqual(['ユイ'])
  })
})

describe('loadCharacter', () => {
  it('returns null (distinguishable from a real character) on failure', async () => {
    expect(await loadCharacter(async () => { throw new Error('down') })).toBeNull()
    expect(await loadCharacter(async () => new Response('{}', { status: 503 }))).toBeNull()
  })

  it('returns the character once the brain answers', async () => {
    const c = await loadCharacter(async () => new Response(JSON.stringify({ name: 'ユイ' })))
    expect(c?.name).toBe('ユイ')
  })
})
