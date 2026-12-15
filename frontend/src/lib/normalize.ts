// Settings/layout normalizers (coerce unknown/partial JSON into valid shapes), from App.tsx.

import { clampNumber } from './format'
import {
  canvasHeight, canvasWidth,
  defaultChromaSettings, defaultFaceCrossfade, defaultGazeMode,
  defaultLiveChatLayout, defaultLosslessFrames, defaultMirrorAvatar, defaultSettingsPaneWidth, defaultSettingsTab,
  defaultCardStyle, defaultSpeechCardLayout, defaultCommentCardLayout, defaultThemeColors, defaultTopColor, defaultVisemePresets,
  defaultVoiceVolume, maxSettingsPaneWidth,
  minSettingsPaneWidth, mouthParamKeys, mouthParamLimits, plutchikEmotions, settingsTabs, visemeOrder,
} from '../constants'
import type {
  AutoIdleSpeechSettings, ChromaSettings, CommentCardLayout, FrontendSettings, GazePointer, LiveChatLayout,
  MouthParamKey, PlutchikEmotion, PortraitTransform, SettingsTab, SpeechCardLayout, ThemeColors, VisemeKey,
  VisemeParams, VisemePresetPayload, VisemeTabKey,
} from '../types'

export function normalizeSettingsTab(value: unknown): SettingsTab {
  return typeof value === 'string' && (settingsTabs as readonly string[]).includes(value)
    ? (value as SettingsTab)
    : defaultSettingsTab
}

export function normalizeSettingsPaneWidth(value: unknown): number {
  let num: number
  if (typeof value === 'number') num = value
  else if (typeof value === 'string' && value.trim() !== '') num = Number(value)
  else return defaultSettingsPaneWidth
  if (!Number.isFinite(num)) return defaultSettingsPaneWidth
  return Math.round(clampNumber(num, minSettingsPaneWidth, maxSettingsPaneWidth))
}

export function normalizeThemeColors(colors: Partial<ThemeColors> | null | undefined): ThemeColors {
  if (!colors) return defaultThemeColors
  const alpha = typeof colors.liveChatBackgroundAlpha === 'number'
    ? Math.min(1, Math.max(0, colors.liveChatBackgroundAlpha))
    : defaultThemeColors.liveChatBackgroundAlpha
  const headerAlpha = typeof colors.liveChatHeaderAlpha === 'number'
    ? Math.min(1, Math.max(0, colors.liveChatHeaderAlpha))
    : defaultThemeColors.liveChatHeaderAlpha
  return {
    ...defaultThemeColors,
    ...Object.fromEntries(
      Object.entries(colors).filter(([, value]) => typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value)),
    ),
    liveChatBackgroundAlpha: alpha,
    liveChatHeaderAlpha: headerAlpha,
  } as ThemeColors
}

export function normalizeChromaSettings(settings: Partial<ChromaSettings> | null | undefined): ChromaSettings {
  const color = typeof settings?.color === 'string' && /^#[0-9a-f]{6}$/i.test(settings.color)
    ? settings.color
    : defaultChromaSettings.color
  const tolerance = typeof settings?.tolerance === 'number' && Number.isFinite(settings.tolerance)
    ? Math.round(clampNumber(settings.tolerance, 0, 180))
    : defaultChromaSettings.tolerance
  const softness = typeof settings?.softness === 'number' && Number.isFinite(settings.softness)
    ? Math.round(clampNumber(settings.softness, 1, 120))
    : defaultChromaSettings.softness
  return {
    enabled: typeof settings?.enabled === 'boolean' ? settings.enabled : defaultChromaSettings.enabled,
    whiteOnly: typeof settings?.whiteOnly === 'boolean' ? settings.whiteOnly : defaultChromaSettings.whiteOnly,
    serverMask: typeof settings?.serverMask === 'boolean' ? settings.serverMask : defaultChromaSettings.serverMask,
    color,
    tolerance,
    softness,
    defringe: typeof settings?.defringe === 'boolean' ? settings.defringe : defaultChromaSettings.defringe,
  }
}

export function normalizeLiveChatLayout(layout: Partial<LiveChatLayout> | null | undefined): LiveChatLayout {
  const width = typeof layout?.width === 'number' && Number.isFinite(layout.width)
    ? Math.round(clampNumber(layout.width, 260, canvasWidth))
    : defaultLiveChatLayout.width
  const height = typeof layout?.height === 'number' && Number.isFinite(layout.height)
    ? Math.round(clampNumber(layout.height, 220, canvasHeight))
    : defaultLiveChatLayout.height
  const x = typeof layout?.x === 'number' && Number.isFinite(layout.x)
    ? Math.round(clampNumber(layout.x, 0, canvasWidth - width))
    : defaultLiveChatLayout.x
  const y = typeof layout?.y === 'number' && Number.isFinite(layout.y)
    ? Math.round(clampNumber(layout.y, 0, canvasHeight - height))
    : defaultLiveChatLayout.y
  return { x, y, width, height }
}

export function normalizeSpeechCardLayout(layout: Partial<SpeechCardLayout> | null | undefined): SpeechCardLayout {
  const width = typeof layout?.width === 'number' && Number.isFinite(layout.width)
    ? Math.round(clampNumber(layout.width, 240, canvasWidth))
    : defaultSpeechCardLayout.width
  const height = typeof layout?.height === 'number' && Number.isFinite(layout.height)
    ? Math.round(clampNumber(layout.height, 80, canvasHeight))
    : defaultSpeechCardLayout.height
  const x = typeof layout?.x === 'number' && Number.isFinite(layout.x)
    ? Math.round(clampNumber(layout.x, 0, canvasWidth - width))
    : defaultSpeechCardLayout.x
  const y = typeof layout?.y === 'number' && Number.isFinite(layout.y)
    ? Math.round(clampNumber(layout.y, 0, canvasHeight - height))
    : defaultSpeechCardLayout.y
  const alpha = typeof layout?.alpha === 'number' && Number.isFinite(layout.alpha)
    ? clampNumber(layout.alpha, 0, 1)
    : defaultSpeechCardLayout.alpha
  return { x, y, width, height, alpha }
}

export function normalizeCommentCardLayout(layout: Partial<CommentCardLayout> | null | undefined): CommentCardLayout {
  const width = typeof layout?.width === 'number' && Number.isFinite(layout.width)
    ? Math.round(clampNumber(layout.width, 200, canvasWidth))
    : defaultCommentCardLayout.width
  const height = typeof layout?.height === 'number' && Number.isFinite(layout.height)
    ? Math.round(clampNumber(layout.height, 100, canvasHeight))
    : defaultCommentCardLayout.height
  const x = typeof layout?.x === 'number' && Number.isFinite(layout.x)
    ? Math.round(clampNumber(layout.x, 0, canvasWidth - width))
    : defaultCommentCardLayout.x
  const y = typeof layout?.y === 'number' && Number.isFinite(layout.y)
    ? Math.round(clampNumber(layout.y, 0, canvasHeight - height))
    : defaultCommentCardLayout.y
  const alpha = typeof layout?.alpha === 'number' && Number.isFinite(layout.alpha)
    ? clampNumber(layout.alpha, 0, 1)
    : defaultCommentCardLayout.alpha
  return { x, y, width, height, alpha }
}

export function normalizeFrontendSettings(settings: Partial<FrontendSettings>): FrontendSettings {
  const background = settings.background
  const backgroundKind = background?.kind === 'none' || background?.kind === 'image' || background?.kind === 'airi-wave'
    ? background.kind
    : 'airi-wave'
  const normalized: FrontendSettings = {
    background: {
      kind: backgroundKind,
      name: typeof background?.name === 'string' ? background.name : 'Wave',
      url: typeof background?.url === 'string' ? background.url : '',
      color: typeof background?.color === 'string' ? background.color : defaultTopColor,
    },
    moodText: typeof settings.moodText === 'string' ? settings.moodText : 'わくわく',
    topicText: typeof settings.topicText === 'string' ? settings.topicText : 'チャット雑談',
    starParticlesEnabled: typeof settings.starParticlesEnabled === 'boolean' ? settings.starParticlesEnabled : true,
    gazeMode: settings.gazeMode === 'idle' || settings.gazeMode === 'pointer' ? settings.gazeMode : defaultGazeMode,
    gazePointer: normalizeGazePointer(settings.gazePointer),
    gazeRoll: typeof settings.gazeRoll === 'number' && Number.isFinite(settings.gazeRoll)
      ? clampNumber(settings.gazeRoll, -20, 20)
      : 0,
    liveChatLayout: normalizeLiveChatLayout(settings.liveChatLayout),
    speechCardLayout: normalizeSpeechCardLayout(settings.speechCardLayout),
    commentCardLayout: normalizeCommentCardLayout(settings.commentCardLayout),
    themeColors: normalizeThemeColors(settings.themeColors),
    chroma: normalizeChromaSettings(settings.chroma),
    faceCrossfade: typeof settings.faceCrossfade === 'boolean' ? settings.faceCrossfade : defaultFaceCrossfade,
    voiceVolume: typeof settings.voiceVolume === 'number' && Number.isFinite(settings.voiceVolume)
      ? clampNumber(settings.voiceVolume, 0, 100)
      : defaultVoiceVolume,
    losslessFrames: typeof settings.losslessFrames === 'boolean' ? settings.losslessFrames : defaultLosslessFrames,
    mirrorAvatar: typeof settings.mirrorAvatar === 'boolean' ? settings.mirrorAvatar : defaultMirrorAvatar,
    cardStyle: settings.cardStyle === 'cute' ? 'cute' : defaultCardStyle,
    autoIdleSpeech: normalizeAutoIdleSpeech(settings.autoIdleSpeech),
  }
  return normalized
}

export function normalizeAutoIdleSpeech(value: Partial<AutoIdleSpeechSettings> | null | undefined): AutoIdleSpeechSettings {
  return {
    enabled: typeof value?.enabled === 'boolean' ? value.enabled : false,
    silenceSec: typeof value?.silenceSec === 'number' && Number.isFinite(value.silenceSec)
      ? clampNumber(value.silenceSec, 15, 300)
      : 45,
  }
}

export function defaultGazePointer(): GazePointer {
  return { x: Math.round(canvasWidth * 0.72), y: Math.round(canvasHeight * 0.38) }
}

export function normalizeGazePointer(pointer: Partial<GazePointer> | null | undefined): GazePointer {
  const fallback = defaultGazePointer()
  const x = typeof pointer?.x === 'number' && Number.isFinite(pointer.x)
    ? Math.round(Math.max(0, Math.min(canvasWidth, pointer.x)))
    : fallback.x
  const y = typeof pointer?.y === 'number' && Number.isFinite(pointer.y)
    ? Math.round(Math.max(0, Math.min(canvasHeight, pointer.y)))
    : fallback.y
  return { x, y }
}

export function normalizeVisemePresets(
  presets: Partial<Record<VisemeKey, Partial<VisemeParams>>> | null | undefined,
  fallback: Record<VisemeKey, VisemeParams> = defaultVisemePresets,
): Record<VisemeKey, VisemeParams> {
  const normalized = {} as Record<VisemeKey, VisemeParams>
  for (const viseme of visemeOrder) {
    normalized[viseme] = {} as VisemeParams
    for (const key of mouthParamKeys) {
      const [min, max] = mouthParamLimits[key]
      const value = presets?.[viseme]?.[key]
      const fallbackValue = fallback[viseme][key]
      normalized[viseme][key] = Number.isFinite(value)
        ? Number(clampNumber(Number(value), min, max).toFixed(3))
        : fallbackValue
    }
  }
  return normalized
}

export function visemeDraftsFromPayload(payload: VisemePresetPayload): {
  byTab: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>
  editedEmotions: Set<PlutchikEmotion>
} {
  const defaultTable = normalizeVisemePresets(payload.visemes)
  const byTab = { default: defaultTable } as Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>
  const editedEmotions = new Set<PlutchikEmotion>()
  for (const emotion of plutchikEmotions) {
    const raw = payload.emotions?.[emotion.id]
    if (raw) {
      byTab[emotion.id] = normalizeVisemePresets(raw, defaultTable)
      editedEmotions.add(emotion.id)
    } else {
      byTab[emotion.id] = defaultTable
    }
  }
  return { byTab, editedEmotions }
}

export function applyVisemeDraftEdit(
  current: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>,
  editedEmotions: ReadonlySet<PlutchikEmotion>,
  tab: VisemeTabKey,
  viseme: VisemeKey,
  key: MouthParamKey,
  value: number,
): { next: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>; editedEmotions: Set<PlutchikEmotion> } {
  const [min, max] = mouthParamLimits[key]
  const nextValue = Number(clampNumber(Number.isFinite(value) ? value : 0, min, max).toFixed(3))
  const updatedTable = normalizeVisemePresets({
    ...current[tab],
    [viseme]: { ...current[tab][viseme], [key]: nextValue },
  })
  const next = { ...current, [tab]: updatedTable }
  const nextEditedEmotions = new Set(editedEmotions)
  if (tab === 'default') {
    for (const emotion of plutchikEmotions) {
      if (!nextEditedEmotions.has(emotion.id)) next[emotion.id] = updatedTable
    }
  } else {
    nextEditedEmotions.add(tab)
  }
  return { next, editedEmotions: nextEditedEmotions }
}

export function resetVisemeDraftEmotion(
  current: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>,
  editedEmotions: ReadonlySet<PlutchikEmotion>,
  emotion: PlutchikEmotion,
): { next: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>; editedEmotions: Set<PlutchikEmotion> } {
  const nextEditedEmotions = new Set(editedEmotions)
  nextEditedEmotions.delete(emotion)
  const next = { ...current, [emotion]: current.default }
  return { next, editedEmotions: nextEditedEmotions }
}

export function visemeSavePayload(
  byTab: Record<VisemeTabKey, Record<VisemeKey, VisemeParams>>,
  editedEmotions: ReadonlySet<PlutchikEmotion>,
): { visemes: Record<VisemeKey, VisemeParams>; emotions: Partial<Record<PlutchikEmotion, Record<VisemeKey, VisemeParams>>> } {
  const emotions: Partial<Record<PlutchikEmotion, Record<VisemeKey, VisemeParams>>> = {}
  for (const emotion of editedEmotions) emotions[emotion] = byTab[emotion]
  return { visemes: byTab.default, emotions }
}

export function normalizePortraitTransform(transform: Partial<PortraitTransform>): PortraitTransform {
  const offset = transform.offset
  const x = typeof offset?.x === 'number' && Number.isFinite(offset.x) ? Math.round(offset.x) : 0
  const y = typeof offset?.y === 'number' && Number.isFinite(offset.y) ? Math.round(offset.y) : 0
  const scale = typeof transform.scale === 'number' && Number.isFinite(transform.scale)
    ? Math.min(2.5, Math.max(0.25, transform.scale))
    : 1
  return {
    offset: { x, y },
    scale,
  }
}
