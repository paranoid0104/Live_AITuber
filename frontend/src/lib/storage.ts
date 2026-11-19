// localStorage persistence helpers (load/save UI settings), extracted from App.tsx.

import { clampNumber } from './format'
import {
  defaultGazePointer, normalizeChromaSettings, normalizeGazePointer,
  normalizeLiveChatLayout, normalizeSettingsPaneWidth, normalizeSettingsTab, normalizeSpeechCardLayout,
  normalizeCommentCardLayout,
  normalizeThemeColors,
} from './normalize'
import {
  autoIdleSpeechStorageKey,
  backgroundStorageKey,
  chromaStorageKey,
  defaultChromaSettings, defaultFaceCrossfade, defaultGazeMode,
  defaultLiveChatLayout, defaultLosslessFrames, defaultMirrorAvatar, defaultSettingsPaneWidth, defaultSettingsTab, defaultSpeechCardLayout,
  defaultCommentCardLayout, defaultVoiceVolume,
  defaultThemeColors, defaultTopColor, faceCrossfadeStorageKey, gazeModeStorageKey, gazePointerStorageKey, gazeRollStorageKey,
  liveChatLayoutStorageKey, losslessFramesStorageKey, mirrorAvatarStorageKey, portraitTransformStorageKey,
  settingsPaneWidthStorageKey, settingsTabStorageKey,
  controlOnlyModeStorageKey, showStarFpsStorageKey, speechCardLayoutStorageKey, commentCardLayoutStorageKey,
  starParticlesEnabledStorageKey, themeColorsStorageKey, voiceVolumeStorageKey,
} from '../constants'
import type {
  CanvasBackground, ChromaSettings, CommentCardLayout, GazeMode, GazePointer,
  LiveChatLayout, PortraitTransform, SettingsTab, SpeechCardLayout, ThemeColors,
} from '../types'

export function loadStoredBackground(): CanvasBackground {
  if (typeof window === 'undefined') return { kind: 'airi-wave', name: 'Wave', url: '', color: defaultTopColor }
  const stored = window.localStorage.getItem(backgroundStorageKey)
  if (!stored) return { kind: 'airi-wave', name: 'Wave', url: '', color: defaultTopColor }
  try {
    const parsed = JSON.parse(stored) as Partial<CanvasBackground>
    if (typeof parsed.name === 'string' && typeof parsed.url === 'string') {
      if (parsed.kind === 'airi-wave') {
        const color = !parsed.color || parsed.color.toLowerCase() === '#8fb8ff' ? defaultTopColor : parsed.color
        return { kind: 'airi-wave', name: parsed.name || 'Wave', url: '', color }
      }
      if (parsed.kind === 'image' || parsed.url) return { kind: 'image', name: parsed.name, url: parsed.url }
    }
  } catch {
    window.localStorage.removeItem(backgroundStorageKey)
  }
  return { kind: 'airi-wave', name: 'Wave', url: '', color: defaultTopColor }
}

export function saveStoredBackground(background: CanvasBackground) {
  if (typeof window === 'undefined') return
  if (background.kind === 'none') {
    window.localStorage.removeItem(backgroundStorageKey)
    return
  }
  window.localStorage.setItem(backgroundStorageKey, JSON.stringify(background))
}

export function loadStoredText(key: string, fallback: string) {
  if (typeof window === 'undefined') return fallback
  const stored = window.localStorage.getItem(key)
  return stored === null ? fallback : stored
}

export function saveStoredText(key: string, value: string) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(key, value)
}




export function loadStoredThemeColors() {
  if (typeof window === 'undefined') return defaultThemeColors
  const stored = window.localStorage.getItem(themeColorsStorageKey)
  if (!stored) return defaultThemeColors
  try {
    return normalizeThemeColors(JSON.parse(stored) as Partial<ThemeColors>)
  } catch {
    window.localStorage.removeItem(themeColorsStorageKey)
    return defaultThemeColors
  }
}

export function saveStoredThemeColors(colors: ThemeColors) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(themeColorsStorageKey, JSON.stringify(colors))
}



export function loadStoredChroma(): ChromaSettings {
  if (typeof window === 'undefined') return defaultChromaSettings
  const stored = window.localStorage.getItem(chromaStorageKey)
  if (!stored) return defaultChromaSettings
  try {
    return normalizeChromaSettings(JSON.parse(stored) as Partial<ChromaSettings>)
  } catch {
    window.localStorage.removeItem(chromaStorageKey)
    return defaultChromaSettings
  }
}

export function saveStoredChroma(chroma: ChromaSettings) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(chromaStorageKey, JSON.stringify(chroma))
}

export function loadStoredLiveChatLayout() {
  if (typeof window === 'undefined') return defaultLiveChatLayout
  const stored = window.localStorage.getItem(liveChatLayoutStorageKey)
  if (!stored) return defaultLiveChatLayout
  try {
    return normalizeLiveChatLayout(JSON.parse(stored) as Partial<LiveChatLayout>)
  } catch {
    window.localStorage.removeItem(liveChatLayoutStorageKey)
    return defaultLiveChatLayout
  }
}

export function saveStoredLiveChatLayout(layout: LiveChatLayout) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(liveChatLayoutStorageKey, JSON.stringify(normalizeLiveChatLayout(layout)))
}





export function loadStoredSpeechCardLayout() {
  if (typeof window === 'undefined') return defaultSpeechCardLayout
  const stored = window.localStorage.getItem(speechCardLayoutStorageKey)
  if (!stored) return defaultSpeechCardLayout
  try {
    return normalizeSpeechCardLayout(JSON.parse(stored) as Partial<SpeechCardLayout>)
  } catch {
    window.localStorage.removeItem(speechCardLayoutStorageKey)
    return defaultSpeechCardLayout
  }
}

export function saveStoredSpeechCardLayout(layout: SpeechCardLayout) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(speechCardLayoutStorageKey, JSON.stringify(normalizeSpeechCardLayout(layout)))
}

export function loadStoredCommentCardLayout() {
  if (typeof window === 'undefined') return defaultCommentCardLayout
  const stored = window.localStorage.getItem(commentCardLayoutStorageKey)
  if (!stored) return defaultCommentCardLayout
  try {
    return normalizeCommentCardLayout(JSON.parse(stored) as Partial<CommentCardLayout>)
  } catch {
    window.localStorage.removeItem(commentCardLayoutStorageKey)
    return defaultCommentCardLayout
  }
}

export function saveStoredCommentCardLayout(layout: CommentCardLayout) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(commentCardLayoutStorageKey, JSON.stringify(normalizeCommentCardLayout(layout)))
}

export function loadStoredPortraitTransform(): PortraitTransform {
  const fallback = { offset: { x: 0, y: 0 }, scale: 1 }
  if (typeof window === 'undefined') return fallback
  const stored = window.localStorage.getItem(portraitTransformStorageKey)
  if (!stored) return fallback
  try {
    const parsed = JSON.parse(stored) as Partial<PortraitTransform>
    const offset = parsed.offset
    const x = typeof offset?.x === 'number' && Number.isFinite(offset.x) ? Math.round(offset.x) : fallback.offset.x
    const y = typeof offset?.y === 'number' && Number.isFinite(offset.y) ? Math.round(offset.y) : fallback.offset.y
    const scale = typeof parsed.scale === 'number' && Number.isFinite(parsed.scale)
      ? Math.min(2.5, Math.max(0.25, parsed.scale))
      : fallback.scale
    return {
      offset: { x, y },
      scale,
    }
  } catch {
    window.localStorage.removeItem(portraitTransformStorageKey)
    return fallback
  }
}

export function saveStoredPortraitTransform(transform: PortraitTransform) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(portraitTransformStorageKey, JSON.stringify(transform))
}

export function loadStoredGazePointer(): GazePointer {
  const fallback = defaultGazePointer()
  if (typeof window === 'undefined') return fallback
  const stored = window.localStorage.getItem(gazePointerStorageKey)
  if (!stored) return fallback
  try {
    return normalizeGazePointer(JSON.parse(stored) as Partial<GazePointer>)
  } catch {
    window.localStorage.removeItem(gazePointerStorageKey)
    return fallback
  }
}

export function saveStoredGazePointer(pointer: GazePointer) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(gazePointerStorageKey, JSON.stringify(normalizeGazePointer(pointer)))
}

export function loadStoredGazeMode(): GazeMode {
  if (typeof window === 'undefined') return defaultGazeMode
  const stored = window.localStorage.getItem(gazeModeStorageKey)
  return stored === 'idle' || stored === 'pointer' ? stored : defaultGazeMode
}

export function saveStoredGazeMode(mode: GazeMode) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(gazeModeStorageKey, mode)
}

export function loadStoredGazeRoll() {
  if (typeof window === 'undefined') return 0
  const stored = Number(window.localStorage.getItem(gazeRollStorageKey))
  return Number.isFinite(stored) ? clampNumber(stored, -20, 20) : 0
}

export function saveStoredGazeRoll(value: number) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(gazeRollStorageKey, String(clampNumber(value, -20, 20)))
}

export function loadStoredSettingsTab(): SettingsTab {
  if (typeof window === 'undefined') return defaultSettingsTab
  return normalizeSettingsTab(window.localStorage.getItem(settingsTabStorageKey))
}

export function saveStoredSettingsTab(tab: SettingsTab) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(settingsTabStorageKey, tab)
}

export function loadStoredSettingsPaneWidth(): number {
  if (typeof window === 'undefined') return defaultSettingsPaneWidth
  return normalizeSettingsPaneWidth(window.localStorage.getItem(settingsPaneWidthStorageKey))
}

export function saveStoredSettingsPaneWidth(width: number) {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(settingsPaneWidthStorageKey, String(normalizeSettingsPaneWidth(width)))
}

export type AutoIdleSpeechSettings = { enabled: boolean; silenceSec: number }

const defaultAutoIdleSpeechSettings: AutoIdleSpeechSettings = { enabled: false, silenceSec: 45 }

export function loadStoredAutoIdleSpeech(): AutoIdleSpeechSettings {
  if (typeof window === 'undefined') return defaultAutoIdleSpeechSettings
  const stored = window.localStorage.getItem(autoIdleSpeechStorageKey)
  if (!stored) return defaultAutoIdleSpeechSettings
  try {
    const parsed = JSON.parse(stored) as Partial<AutoIdleSpeechSettings>
    const enabled = typeof parsed.enabled === 'boolean' ? parsed.enabled : defaultAutoIdleSpeechSettings.enabled
    const silenceSec = typeof parsed.silenceSec === 'number' && Number.isFinite(parsed.silenceSec)
      ? clampNumber(parsed.silenceSec, 15, 300)
      : defaultAutoIdleSpeechSettings.silenceSec
    return { enabled, silenceSec }
  } catch {
    window.localStorage.removeItem(autoIdleSpeechStorageKey)
    return defaultAutoIdleSpeechSettings
  }
}

export function saveStoredAutoIdleSpeech(settings: AutoIdleSpeechSettings) {
  if (typeof window === 'undefined') return
  const normalized: AutoIdleSpeechSettings = {
    enabled: settings.enabled,
    silenceSec: clampNumber(settings.silenceSec, 15, 300),
  }
  window.localStorage.setItem(autoIdleSpeechStorageKey, JSON.stringify(normalized))
}





// --- WebGL body composite + breathing (folded into FrontendSettings, 2026-07-12) ---





export function loadStoredFaceCrossfade(): boolean {
  if (typeof window === 'undefined') return defaultFaceCrossfade
  const stored = window.localStorage.getItem(faceCrossfadeStorageKey)
  if (stored === null) return defaultFaceCrossfade
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(faceCrossfadeStorageKey)
    return defaultFaceCrossfade
  }
}

export function saveStoredFaceCrossfade(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(faceCrossfadeStorageKey, JSON.stringify(enabled === true))
}







export function loadStoredVoiceVolume(): number {
  if (typeof window === 'undefined') return defaultVoiceVolume
  const stored = window.localStorage.getItem(voiceVolumeStorageKey)
  if (stored === null) return defaultVoiceVolume
  const num = Number(stored)
  return Number.isFinite(num) ? clampNumber(num, 0, 100) : defaultVoiceVolume
}

export function saveStoredVoiceVolume(value: number): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(voiceVolumeStorageKey, String(clampNumber(value, 0, 100)))
}



export function loadStoredLosslessFrames(): boolean {
  if (typeof window === 'undefined') return defaultLosslessFrames
  const stored = window.localStorage.getItem(losslessFramesStorageKey)
  if (stored === null) return defaultLosslessFrames
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(losslessFramesStorageKey)
    return defaultLosslessFrames
  }
}

export function saveStoredLosslessFrames(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(losslessFramesStorageKey, JSON.stringify(enabled === true))
}

export function loadStoredMirrorAvatar(): boolean {
  if (typeof window === 'undefined') return defaultMirrorAvatar
  const stored = window.localStorage.getItem(mirrorAvatarStorageKey)
  if (stored === null) return defaultMirrorAvatar
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(mirrorAvatarStorageKey)
    return defaultMirrorAvatar
  }
}

export function saveStoredMirrorAvatar(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(mirrorAvatarStorageKey, JSON.stringify(enabled === true))
}

// --- starParticlesEnabled localStorage backup (FrontendSettings field; was missing a
// local fallback while the other 12 fields already had one) ---

export function loadStoredStarParticlesEnabled(): boolean {
  if (typeof window === 'undefined') return true
  const stored = window.localStorage.getItem(starParticlesEnabledStorageKey)
  if (stored === null) return true
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(starParticlesEnabledStorageKey)
    return true
  }
}

export function saveStoredStarParticlesEnabled(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(starParticlesEnabledStorageKey, JSON.stringify(enabled === true))
}


// --- Debug overlay toggles (showStarFps / showJoints / showArmLbs); local-only, not
// part of FrontendSettings ---

// --- controlOnlyMode (Broadcast Mode) persistence ---
// 操作用タブのプレビュー描画と顔フレーム取得を止めるトグル。OBS 側 (canvasWindow=1)
// は shouldRenderCanvas で常に描画するため影響を受けない。マシンごとの運用設定なので
// FrontendSettings (サーバ共有) ではなく localStorage に置く。

export function loadStoredControlOnlyMode(): boolean {
  if (typeof window === 'undefined') return false
  const stored = window.localStorage.getItem(controlOnlyModeStorageKey)
  if (stored === null) return false
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(controlOnlyModeStorageKey)
    return false
  }
}

export function saveStoredControlOnlyMode(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(controlOnlyModeStorageKey, JSON.stringify(enabled === true))
}

export function loadStoredShowStarFps(): boolean {
  if (typeof window === 'undefined') return false
  const stored = window.localStorage.getItem(showStarFpsStorageKey)
  if (stored === null) return false
  try {
    return JSON.parse(stored) === true
  } catch {
    window.localStorage.removeItem(showStarFpsStorageKey)
    return false
  }
}

export function saveStoredShowStarFps(enabled: boolean): void {
  if (typeof window === 'undefined') return
  window.localStorage.setItem(showStarFpsStorageKey, JSON.stringify(enabled === true))
}




