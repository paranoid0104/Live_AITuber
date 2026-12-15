// Module-level constants for the AItuber frontend, extracted from App.tsx.
// Values only; types come from ./types (one-way dependency, no cycle).

import type {
  CardStyle, ChromaSettings, CommentCardLayout, GazeMode, IdleOverrideMode,
  LiveChatLayout, MouthParamKey, PlutchikEmotion, SettingsTab, SpeechCardLayout, ThemeColorKey,
  ThemeColors, VisemeKey, VisemeParams,
} from './types'

// --- Canvas / display ---
export const fps = 20
export const starParticlesFps = 60
export const speechFps = 60
// 縦 (TikTok 9:16) は URL の ?orientation=portrait で選ぶ。モジュール読込時に 1 回だけ
// 解釈するので、横タブと縦タブは別ページ読込 (別 URL) として共存する。vitest (node) では
// window が無いので landscape に落ちる。
export type CanvasOrientation = 'landscape' | 'portrait'
export const canvasOrientation: CanvasOrientation =
  typeof window !== 'undefined'
    && new URLSearchParams(window.location.search).get('orientation') === 'portrait'
    ? 'portrait'
    : 'landscape'
export const isPortraitCanvas = canvasOrientation === 'portrait'
// 「縦型」の切り替え (/frontend/orientation) に追従する画面か。?orientation を持たない画面と、
// 追従で縦になった画面 (sceneFollow=1) が対象。自分で ?orientation=portrait を付けて開いた画面は縦のまま。
export const followsSceneOrientation =
  typeof window !== 'undefined' && (() => {
    const params = new URLSearchParams(window.location.search)
    return !params.has('orientation') || params.get('sceneFollow') === '1'
  })()
// 現在の URL を指定の向きに付け替える (他のクエリは残す)。
export function canvasOrientationUrl(href: string, orientation: CanvasOrientation): string {
  const url = new URL(href)
  if (orientation === 'portrait') {
    url.searchParams.set('orientation', 'portrait')
    url.searchParams.set('sceneFollow', '1')
  } else {
    url.searchParams.delete('orientation')
    url.searchParams.delete('sceneFollow')
  }
  return url.toString()
}
export const canvasWidth = isPortraitCanvas ? 1080 : 1920
export const canvasHeight = isPortraitCanvas ? 1920 : 1080
// 横タブと縦タブで BroadcastChannel の 'settings' が混線しないよう名前を分ける。
export const canvasBroadcastChannelName = isPortraitCanvas
  ? 'app-canvas-window:portrait'
  : 'app-canvas-window'
// /frontend/settings と /frontend/portrait-transform に付けるクエリ。vite.config.ts は
// これで別ファイル (frontend-settings.portrait.json 等) に読み書きする。
export const frontendStateProfileQuery = isPortraitCanvas ? '?profile=portrait' : ''
export const portraitProcessSize = 512

// --- Colors ---
export const defaultTopColor = '#ffb3d1'
export const accentPurple = '#a855f7'

// --- Idle emotion override ---
export const idleOverrideOptions: Array<{ value: IdleOverrideMode; label: string }> = [
  { value: 'auto', label: 'Auto Emotion' },
  { value: 'idle_normal', label: 'idle_normal' },
  { value: 'idle_joy', label: 'idle_joy' },
  { value: 'idle_sadness', label: 'idle_sadness' },
  { value: 'idle_anger', label: 'idle_anger' },
  { value: 'idle_disgust', label: 'idle_disgust' },
  { value: 'idle_surprise', label: 'idle_surprise' },
  { value: 'idle_fear', label: 'idle_fear' },
  { value: 'idle_trust', label: 'idle_trust' },
  { value: 'idle_anticipation', label: 'idle_anticipation' },
]

// --- Viseme (mouth shape) presets ---
export const visemeOrder: VisemeKey[] = ['あ', 'い', 'う', 'え', 'お', 'ん']
export const mouthParamKeys: MouthParamKey[] = [
  'aaa', 'eee', 'woo', 'smile', 'yp3_X', 'yp7_X', 'yp7_Y', 'yp14_X', 'yp14_Z', 'yp19_Z',
]
export const mouthParamLimits: Record<MouthParamKey, [number, number]> = {
  aaa: [-30, 120],
  eee: [-20, 20],
  woo: [-20, 20],
  smile: [-1, 1],
  yp3_X: [-20, 20],
  yp7_X: [-20, 20],
  yp7_Y: [-20, 20],
  yp14_X: [-20, 20],
  yp14_Z: [-20, 50],
  yp19_Z: [-20, 20],
}
// Direct per-keypoint offset params (see MouthParamKey), all default to 0.
const kpOffsetZeros = { yp3_X: 0.0, yp7_X: 0.0, yp7_Y: 0.0, yp14_X: 0.0, yp14_Z: 0.0, yp19_Z: 0.0 }
export const defaultVisemePresets: Record<VisemeKey, VisemeParams> = {
  あ: { aaa: 0.0, eee: 0.0, woo: 0.0, smile: 0.0, ...kpOffsetZeros },
  い: { aaa: -30.0, eee: -3.0, woo: -2.0, smile: 0.0, ...kpOffsetZeros },
  う: { aaa: 0.0, eee: -10.0, woo: 12.0, smile: 0.0, ...kpOffsetZeros },
  え: { aaa: -12.0, eee: 3.0, woo: 10.0, smile: 0.0, ...kpOffsetZeros },
  お: { aaa: -30.0, eee: -8.0, woo: 11.0, smile: 0.0, ...kpOffsetZeros },
  ん: { aaa: -30.0, eee: -8.0, woo: -12.0, smile: 0.0, ...kpOffsetZeros },
}

export const plutchikEmotions: { id: PlutchikEmotion; label: string }[] = [
  { id: 'joy', label: '喜び' },
  { id: 'sadness', label: '悲しみ' },
  { id: 'anger', label: '怒り' },
  { id: 'disgust', label: '嫌悪' },
  { id: 'surprise', label: '驚き' },
  { id: 'fear', label: '恐れ' },
  { id: 'trust', label: '信頼' },
  { id: 'anticipation', label: '期待' },
]

// --- localStorage keys ---
export const backgroundStorageKey = 'app.canvas-background'
export const portraitTransformStorageKey = 'app.portrait-transform'
export const gazePointerStorageKey = 'app.gaze-pointer'
export const gazeModeStorageKey = 'app.gaze-mode'
export const gazeRollStorageKey = 'app.gaze-roll'
export const moodTextStorageKey = 'app.mood-text'
export const topicTextStorageKey = 'app.topic-text'
export const themeColorsStorageKey = 'app.theme-colors'
export const liveChatLayoutStorageKey = 'app.live-chat-layout'
export const speechCardLayoutStorageKey = 'app.speech-card-layout'
export const commentCardLayoutStorageKey = 'app.comment-card-layout'
export const chromaStorageKey = 'app.chroma'
export const settingsTabStorageKey = 'app.settings-tab'
export const autoIdleSpeechStorageKey = 'app.auto-idle-speech'
export const faceCrossfadeStorageKey = 'app.face-crossfade'
export const voiceVolumeStorageKey = 'app.voice-volume'
export const losslessFramesStorageKey = 'app.lossless-frames'
export const mirrorAvatarStorageKey = 'app.mirror-avatar'
export const cardStyleStorageKey = 'app.card-style'
export const starParticlesEnabledStorageKey = 'app.star-particles-enabled'
export const controlOnlyModeStorageKey = 'app.control-only-mode'
export const showStarFpsStorageKey = 'app.show-star-fps'

// --- Default settings ---
export const defaultThemeColors: ThemeColors = {
  primary: '#7c3aed',
  pink: '#f472b6',
  cyan: '#22d3ee',
  blue: '#818cf8',
  text: '#f0eaff',
  canvasBackground: '#ffffff',
  liveChatBackground: '#fff0fe',
  liveChatBackgroundAlpha: 1,
  liveChatHeaderAlpha: 1,
  liveChatText: '#2e2a38',
  liveChatUser: '#2e2a38',
  liveChatUserCard: '#22d3ee',
  liveChatUserText: '#0f4f63',
  commentBackground: '#000000',
  // 縦型はカードが大きく背景も明るいので、濃い文字に白いふちを既定にする。
  commentText: isPortraitCanvas ? '#333333' : '#ffffff',
  commentOutline: isPortraitCanvas ? '#ffffff' : '#f9a8d4',
  commentAuthorOutline: isPortraitCanvas ? '#ffffff' : '#c4b5fd',
  speechBackground: '#ffffff',
  speechText: '#111827',
  speechOutline: '#ffffff',
  topicText: '#22d3ee',
}
export const defaultChromaSettings: ChromaSettings = {
  enabled: true,
  whiteOnly: false,
  // BiRefNet server mask; an older/disabled server ignores `mask=1` and the
  // renderer falls back to the white key automatically.
  serverMask: true,
  color: '#ffffff',
  tolerance: 5,
  // Doubles as the soft white-key ramp band (whiteness levels) in White-only mode.
  softness: 16,
  defringe: true,
}
// カード既定配置は縦横で別。値は vite.config.ts の portraitLayoutDefaults / 横既定値と
// 1:1 で揃えること (3箇所パリティ。片方だけ変えると「設定がリセットされる」バグになる)。
export const landscapeLayoutDefaults = {
  liveChatLayout: { x: 24, y: 84, width: 420, height: 892 } as LiveChatLayout,
  speechCardLayout: { x: 690, y: 820, width: 840, height: 218, alpha: 0.88 } as SpeechCardLayout,
  commentCardLayout: { x: 1596, y: 84, width: 300, height: 446, alpha: 0.5 } as CommentCardLayout,
}
export const portraitLayoutDefaults = {
  liveChatLayout: { x: 24, y: 1300, width: 1032, height: 460 } as LiveChatLayout,
  speechCardLayout: { x: 40, y: 1660, width: 1000, height: 218, alpha: 0.88 } as SpeechCardLayout,
  commentCardLayout: { x: 24, y: 84, width: 1032, height: 300, alpha: 0.5 } as CommentCardLayout,
}
const layoutDefaults = isPortraitCanvas ? portraitLayoutDefaults : landscapeLayoutDefaults
export const defaultLiveChatLayout: LiveChatLayout = layoutDefaults.liveChatLayout
export const defaultSpeechCardLayout: SpeechCardLayout = layoutDefaults.speechCardLayout
export const defaultCommentCardLayout: CommentCardLayout = layoutDefaults.commentCardLayout
export const defaultGazeMode: GazeMode = 'pointer'
// 顔フレームのクロスフェード擬似補間 (前フレームを保持し、新フレームを実フレーム
// 間隔にあわせてフェードイン)。低い顔FPSのカクつき緩和 (2026-07-13)。
export const defaultFaceCrossfade = true
// 声の大きさ (0-100%、HTMLAudioElement.volume に反映)。既定100% (2026-07-26)。
export const defaultVoiceVolume = 100
// 可逆フレーム(PNG)配信。既定OFF (JPEG): PNGはマスクのエッジ劣化が無い代わりに
// 転送量が約10倍になるため、実配信でA/Bする前提のトグル (2026-08-02)。
export const defaultLosslessFrames = false
// 顔の左右反転表示。既定OFF (2026-09-22)。
export const defaultMirrorAvatar = false
// 配信カードの見た目。cute は見出しをひらがな・丸いフォントにする (App.css の .cardStyleCute)。
export const defaultCardStyle: CardStyle = 'default'
export const cardStyleOptions: ReadonlyArray<{ value: CardStyle; label: string }> = [
  { value: 'default', label: 'デフォルト' },
  { value: 'cute', label: 'かわいい' },
]
// カードの見出しと固定ラベル。視聴者のコメント本文や名前はそのまま出す。
export const cardLabels: Record<CardStyle, {
  liveChat: string; user: string; noMessages: string
  comment: string; noComments: string
  mood: string; topic: string; aiStatus: (name: string) => string
}> = {
  default: {
    liveChat: 'LIVE CHAT', user: 'User', noMessages: 'No messages yet.',
    comment: 'COMMENT', noComments: 'No comments yet.',
    mood: 'Mood', topic: 'Topic', aiStatus: (name) => name,
  },
  cute: {
    liveChat: 'らいぶちゃっと', user: 'ゆーざー', noMessages: 'まだ おはなしが ないよ',
    comment: 'こめんと', noComments: 'まだ こめんとが ないよ',
    mood: 'きぶん', topic: 'わだい', aiStatus: (name) => `${name}の ようす`,
  },
}
// --- Settings panel tabs ---
// Ordered list of valid tab ids; also the source of truth for the tab bar order.
export const settingsTabs: readonly SettingsTab[] = ['broadcast', 'avatar', 'scene', 'dictionary', 'personality']
export const defaultSettingsTab: SettingsTab = 'broadcast'

// --- Settings pane width (user-resizable via the drag handle) ---
export const settingsPaneWidthStorageKey = 'app.settings-pane-width'
export const defaultSettingsPaneWidth = 400
export const minSettingsPaneWidth = 300
export const maxSettingsPaneWidth = 1000
export const themeColorFields: Array<{ key: ThemeColorKey; label: string }> = [
  { key: 'primary', label: 'Primary' },
  { key: 'pink', label: 'Pink' },
  { key: 'cyan', label: 'Cyan' },
  { key: 'blue', label: 'Blue' },
  { key: 'text', label: 'Text' },
  { key: 'canvasBackground', label: 'Canvas BG' },
  { key: 'topicText', label: 'Topic Text' },
]
// 各カードの設定欄 (Live Chat / Comment Card / Speech Card) に出す色。
export const cardColorFields: Record<'liveChat' | 'comment' | 'speech', Array<{ key: ThemeColorKey; label: string }>> = {
  liveChat: [
    { key: 'liveChatBackground', label: '背景' },
    { key: 'liveChatText', label: 'キャラ文字' },
    { key: 'liveChatUser', label: 'キャラ名' },
    { key: 'liveChatUserText', label: '視聴者文字' },
    { key: 'liveChatUserCard', label: '視聴者名' },
  ],
  comment: [
    { key: 'commentBackground', label: '背景' },
    { key: 'commentText', label: '文字' },
    { key: 'commentOutline', label: '文字のふち' },
    { key: 'commentAuthorOutline', label: '名前のふち' },
  ],
  speech: [
    { key: 'speechBackground', label: '背景' },
    { key: 'speechText', label: '文字' },
    { key: 'speechOutline', label: '文字のふち' },
  ],
}
