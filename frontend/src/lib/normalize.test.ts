import { describe, expect, it } from 'vitest'

import {
  defaultBgmVolume, defaultFaceCrossfade, defaultLosslessFrames, defaultMirrorAvatar, defaultSettingsPaneWidth,
  defaultSettingsTab, defaultVoiceVolume, maxSettingsPaneWidth,
  minSettingsPaneWidth, settingsTabs, defaultVisemePresets,
} from '../constants'
import {
  normalizeFrontendSettings, normalizePortraitTransform,
  normalizeSettingsPaneWidth, normalizeSettingsTab, normalizeVisemePresets, visemeDraftsFromPayload,
  applyVisemeDraftEdit, visemeSavePayload,
} from './normalize'
import type { VisemeKey, VisemeParams, VisemeTabKey } from '../types'

describe('normalizePortraitTransform', () => {
  it('keeps offset and clamps scale', () => {
    expect(normalizePortraitTransform({ offset: { x: 1.4, y: 2.6 }, scale: 99 })).toEqual({ offset: { x: 1, y: 3 }, scale: 2.5 })
    expect(normalizePortraitTransform({})).toEqual({ offset: { x: 0, y: 0 }, scale: 1 })
  })
})

describe('normalizeFrontendSettings basic fields', () => {
  it('returns exactly the display fields the settings store knows', () => {
    expect(Object.keys(normalizeFrontendSettings({})).sort()).toEqual([
      'autoIdleSpeech', 'avatarName', 'background', 'bgmVolume', 'cardStyle', 'chroma', 'commentCardLayout', 'faceCrossfade', 'gazeMode', 'gazePointer', 'gazeRoll',
      'liveChatLayout', 'losslessFrames', 'mirrorAvatar', 'speechCardLayout', 'starParticlesEnabled',
      'themeColors', 'voiceVolume',
    ])
  })
})

describe('normalizeFrontendSettings cardStyle', () => {
  it('keeps cute and falls back to default otherwise', () => {
    expect(normalizeFrontendSettings({}).cardStyle).toBe('default')
    expect(normalizeFrontendSettings({ cardStyle: 'cute' }).cardStyle).toBe('cute')
    expect(normalizeFrontendSettings({ cardStyle: 'pink' as never }).cardStyle).toBe('default')
  })
})

describe('normalizeFrontendSettings autoIdleSpeech', () => {
  it('defaults to off and clamps the silence threshold', () => {
    expect(normalizeFrontendSettings({}).autoIdleSpeech).toEqual({ enabled: false, silenceSec: 45 })
    expect(normalizeFrontendSettings({ autoIdleSpeech: { enabled: true, silenceSec: 3000 } }).autoIdleSpeech)
      .toEqual({ enabled: true, silenceSec: 3000 })
    expect(normalizeFrontendSettings({ autoIdleSpeech: { enabled: true, silenceSec: 9999 } }).autoIdleSpeech.silenceSec).toBe(3000)
    expect(normalizeFrontendSettings({ autoIdleSpeech: { enabled: true, silenceSec: 3 } }).autoIdleSpeech.silenceSec).toBe(15)
    expect(normalizeFrontendSettings({ autoIdleSpeech: { enabled: 'yes', silenceSec: 'x' } as never }).autoIdleSpeech)
      .toEqual({ enabled: false, silenceSec: 45 })
  })
})

describe('normalizeFrontendSettings display fields', () => {
  it('defaults faceCrossfade when absent and passes explicit values through (2026-07-13)', () => {
    expect(normalizeFrontendSettings({}).faceCrossfade).toBe(defaultFaceCrossfade)
    expect(normalizeFrontendSettings({ faceCrossfade: false }).faceCrossfade).toBe(false)
    expect(normalizeFrontendSettings({ faceCrossfade: 'yes' as unknown as boolean }).faceCrossfade).toBe(defaultFaceCrossfade)
  })

  it('defaults bgmVolume when absent, clamps out-of-range values, and rejects non-numbers', () => {
    expect(normalizeFrontendSettings({}).bgmVolume).toBe(defaultBgmVolume)
    expect(normalizeFrontendSettings({ bgmVolume: 0 }).bgmVolume).toBe(0)
    expect(normalizeFrontendSettings({ bgmVolume: 999 }).bgmVolume).toBe(100)
    expect(normalizeFrontendSettings({ bgmVolume: 'loud' as unknown as number }).bgmVolume).toBe(defaultBgmVolume)
  })

  it('defaults voiceVolume when absent, clamps out-of-range values, and rejects non-numbers (2026-07-26)', () => {
    expect(normalizeFrontendSettings({}).voiceVolume).toBe(defaultVoiceVolume)
    expect(normalizeFrontendSettings({ voiceVolume: 999 }).voiceVolume).toBe(100)
    expect(normalizeFrontendSettings({ voiceVolume: -5 }).voiceVolume).toBe(0)
    expect(normalizeFrontendSettings({ voiceVolume: 'loud' as unknown as number }).voiceVolume).toBe(defaultVoiceVolume)
  })

  it('defaults losslessFrames to off when absent and passes explicit values through (2026-08-02)', () => {
    expect(normalizeFrontendSettings({}).losslessFrames).toBe(defaultLosslessFrames)
    expect(normalizeFrontendSettings({ losslessFrames: true }).losslessFrames).toBe(true)
    expect(normalizeFrontendSettings({ losslessFrames: 'yes' as unknown as boolean }).losslessFrames).toBe(defaultLosslessFrames)
  })

  it('defaults mirrorAvatar to off when absent and passes explicit values through (2026-09-22)', () => {
    expect(normalizeFrontendSettings({}).mirrorAvatar).toBe(defaultMirrorAvatar)
    expect(normalizeFrontendSettings({ mirrorAvatar: true }).mirrorAvatar).toBe(true)
    expect(normalizeFrontendSettings({ mirrorAvatar: 'yes' as unknown as boolean }).mirrorAvatar).toBe(defaultMirrorAvatar)
  })

  it('still normalizes gazePointer and commentCardLayout (regression: these were dropped server-side)', () => {
    const out = normalizeFrontendSettings({})
    expect(out.gazePointer).toEqual({ x: Math.round(1920 * 0.72), y: Math.round(1080 * 0.38) })
    expect(out.commentCardLayout).toBeDefined()
  })
})

describe('normalizeSettingsPaneWidth', () => {
  it('passes an in-range width through (rounded)', () => {
    expect(normalizeSettingsPaneWidth(512)).toBe(512)
    expect(normalizeSettingsPaneWidth(512.6)).toBe(513)
    expect(normalizeSettingsPaneWidth('420')).toBe(420)
  })

  it('clamps below min and above max', () => {
    expect(normalizeSettingsPaneWidth(50)).toBe(minSettingsPaneWidth)
    expect(normalizeSettingsPaneWidth(99999)).toBe(maxSettingsPaneWidth)
  })

  it('falls back to the default for non-numeric / invalid values', () => {
    expect(normalizeSettingsPaneWidth(null)).toBe(defaultSettingsPaneWidth)
    expect(normalizeSettingsPaneWidth(undefined)).toBe(defaultSettingsPaneWidth)
    expect(normalizeSettingsPaneWidth('abc')).toBe(defaultSettingsPaneWidth)
    expect(normalizeSettingsPaneWidth(NaN)).toBe(defaultSettingsPaneWidth)
  })
})

describe('normalizeSettingsTab', () => {
  it('passes each valid tab id through unchanged', () => {
    for (const tab of settingsTabs) {
      expect(normalizeSettingsTab(tab)).toBe(tab)
    }
  })

  it('falls back to the default tab for unknown strings', () => {
    expect(normalizeSettingsTab('nope')).toBe(defaultSettingsTab)
    expect(normalizeSettingsTab('')).toBe(defaultSettingsTab)
  })

  it('falls back to the default tab for non-string values', () => {
    expect(normalizeSettingsTab(null)).toBe(defaultSettingsTab)
    expect(normalizeSettingsTab(undefined)).toBe(defaultSettingsTab)
    expect(normalizeSettingsTab(123)).toBe(defaultSettingsTab)
  })
})

describe('normalizeVisemePresets with a custom fallback', () => {
  it('fills missing keys from the given fallback table instead of the default', () => {
    const fallback = { ...defaultVisemePresets, あ: { ...defaultVisemePresets['あ'], aaa: 42 } }
    const out = normalizeVisemePresets({}, fallback)
    expect(out['あ'].aaa).toBe(42)
  })
})

describe('visemeDraftsFromPayload', () => {
  it('uses the default table for every tab when no emotions are present', () => {
    const { byTab, editedEmotions } = visemeDraftsFromPayload({ visemes: defaultVisemePresets })
    expect(byTab.default).toEqual(normalizeVisemePresets(defaultVisemePresets))
    expect(byTab.joy).toEqual(byTab.default)
    expect(editedEmotions.size).toBe(0)
  })

  it('normalizes only the emotions present in the payload, falling back to default for the rest', () => {
    const joyTable = { ...defaultVisemePresets, あ: { ...defaultVisemePresets['あ'], aaa: 99 } }
    const { byTab, editedEmotions } = visemeDraftsFromPayload({
      visemes: defaultVisemePresets,
      emotions: { joy: joyTable },
    })
    expect(byTab.joy.あ.aaa).toBe(99)
    expect(byTab.fear).toEqual(byTab.default)
    expect(editedEmotions.has('joy')).toBe(true)
    expect(editedEmotions.has('fear')).toBe(false)
  })
})

describe('applyVisemeDraftEdit', () => {
  const initial = (): { byTab: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>; editedEmotions: Set<'joy'> } => {
    const base = normalizeVisemePresets(defaultVisemePresets)
    const byTab = { default: base, joy: base } as Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>
    return { byTab, editedEmotions: new Set() }
  }

  it('editing the default tab updates every un-edited emotion tab too', () => {
    const { byTab, editedEmotions } = initial()
    const result = applyVisemeDraftEdit(byTab, editedEmotions, 'default', 'あ', 'aaa', 10)
    expect(result.next.default.あ.aaa).toBe(10)
    expect(result.next.joy.あ.aaa).toBe(10)
    expect(result.editedEmotions.size).toBe(0)
  })

  it('editing an emotion tab forks it away from default and marks it edited', () => {
    const { byTab, editedEmotions } = initial()
    const result = applyVisemeDraftEdit(byTab, editedEmotions, 'joy', 'あ', 'aaa', 55)
    expect(result.next.joy.あ.aaa).toBe(55)
    expect(result.next.default.あ.aaa).toBe(defaultVisemePresets['あ'].aaa)
    expect(result.editedEmotions.has('joy')).toBe(true)
  })

  it('editing default no longer touches an emotion tab that was already edited', () => {
    const { byTab, editedEmotions } = initial()
    const afterEmotionEdit = applyVisemeDraftEdit(byTab, editedEmotions, 'joy', 'あ', 'aaa', 55)
    const afterDefaultEdit = applyVisemeDraftEdit(
      afterEmotionEdit.next, afterEmotionEdit.editedEmotions, 'default', 'あ', 'aaa', 10,
    )
    expect(afterDefaultEdit.next.joy.あ.aaa).toBe(55)
    expect(afterDefaultEdit.next.default.あ.aaa).toBe(10)
  })
})

describe('visemeSavePayload', () => {
  it('only includes edited emotions in the payload', () => {
    const base = normalizeVisemePresets(defaultVisemePresets)
    const byTab = { default: base, joy: { ...base, あ: { ...base.あ, aaa: 55 } }, fear: base } as Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>
    const payload = visemeSavePayload(byTab, new Set(['joy']))
    expect(payload.visemes).toEqual(base)
    expect(Object.keys(payload.emotions)).toEqual(['joy'])
    expect(payload.emotions.joy?.あ.aaa).toBe(55)
  })
})
