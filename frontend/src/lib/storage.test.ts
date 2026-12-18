// vitest runs with a plain Node environment here (no jsdom), so storage.ts's
// `typeof window === 'undefined'` guards would normally short-circuit every
// function. We stub a minimal in-memory localStorage onto a global `window` so
// the real read/write branches actually run.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import {
  defaultLosslessFrames, defaultMirrorAvatar, defaultTopColor, defaultVoiceVolume,
  voiceVolumeStorageKey,
} from '../constants'
import {
  loadStoredBackground, saveStoredBackground,
  loadStoredControlOnlyMode, saveStoredControlOnlyMode,
  loadStoredLosslessFrames, saveStoredLosslessFrames,
  loadStoredMirrorAvatar, saveStoredMirrorAvatar,
  loadStoredVoiceVolume, saveStoredVoiceVolume,
} from './storage'

function createLocalStorageMock() {
  const store = new Map<string, string>()
  return {
    getItem: (key: string) => (store.has(key) ? store.get(key)! : null),
    setItem: (key: string, value: string) => { store.set(key, String(value)) },
    removeItem: (key: string) => { store.delete(key) },
    clear: () => store.clear(),
  }
}

describe('storage.ts (with a stubbed window.localStorage)', () => {
  const originalWindow = (globalThis as { window?: unknown }).window

  beforeEach(() => {
    ;(globalThis as { window?: unknown }).window = { localStorage: createLocalStorageMock() }
  })

  afterEach(() => {
    ;(globalThis as { window?: unknown }).window = originalWindow
  })

  describe('loadStoredBackground', () => {
    it('still round-trips an image background as kind "image"', () => {
      saveStoredBackground({ kind: 'image', name: 'bg', url: '/uploads/bg.jpg' })
      expect(loadStoredBackground()).toEqual({ kind: 'image', name: 'bg', url: '/uploads/bg.jpg' })
    })

    it('falls back to airi-wave when nothing is stored', () => {
      expect(loadStoredBackground()).toEqual({ kind: 'airi-wave', name: 'Wave', url: '', color: defaultTopColor })
    })

    it('does not throw when the browser storage is full, and drops the old background', () => {
      saveStoredBackground({ kind: 'image', name: 'old.png', url: 'data:old' })
      window.localStorage.setItem = () => { throw new Error('QuotaExceededError') }
      expect(() => saveStoredBackground({ kind: 'image', name: 'big.png', url: 'data:big' })).not.toThrow()
      expect(loadStoredBackground().kind).toBe('airi-wave')
    })
  })

  describe('voiceVolume persistence (2026-07-26)', () => {
    it('round-trips a value within [0, 100]', () => {
      expect(loadStoredVoiceVolume()).toBe(defaultVoiceVolume)
      saveStoredVoiceVolume(60)
      expect(loadStoredVoiceVolume()).toBe(60)
    })

    it('clamps out-of-range values to [0, 100]', () => {
      saveStoredVoiceVolume(999)
      expect(loadStoredVoiceVolume()).toBe(100)
      saveStoredVoiceVolume(-5)
      expect(loadStoredVoiceVolume()).toBe(0)
    })

    it('falls back to the default when unset or holding a non-numeric value', () => {
      expect(loadStoredVoiceVolume()).toBe(defaultVoiceVolume) // unset
      ;(globalThis as { window?: { localStorage: ReturnType<typeof createLocalStorageMock> } }).window!.localStorage
        .setItem(voiceVolumeStorageKey, 'loud')
      expect(loadStoredVoiceVolume()).toBe(defaultVoiceVolume)
    })
  })

  describe('losslessFrames persistence (2026-08-02)', () => {
    it('round-trips a value (default OFF when unset)', () => {
      expect(loadStoredLosslessFrames()).toBe(defaultLosslessFrames)
      saveStoredLosslessFrames(true)
      expect(loadStoredLosslessFrames()).toBe(true)
      saveStoredLosslessFrames(false)
      expect(loadStoredLosslessFrames()).toBe(false)
    })
  })

  describe('mirrorAvatar persistence (2026-09-22)', () => {
    it('round-trips a value (default OFF when unset)', () => {
      expect(loadStoredMirrorAvatar()).toBe(defaultMirrorAvatar)
      saveStoredMirrorAvatar(true)
      expect(loadStoredMirrorAvatar()).toBe(true)
      saveStoredMirrorAvatar(false)
      expect(loadStoredMirrorAvatar()).toBe(false)
    })
  })

  describe('controlOnlyMode persistence (Broadcast Mode, local-only)', () => {
    it('round-trips a value (default OFF when unset)', () => {
      expect(loadStoredControlOnlyMode()).toBe(false)
      saveStoredControlOnlyMode(true)
      expect(loadStoredControlOnlyMode()).toBe(true)
      saveStoredControlOnlyMode(false)
      expect(loadStoredControlOnlyMode()).toBe(false)
    })
  })
})
