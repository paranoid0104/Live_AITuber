// Shared type definitions for the AItuber frontend, extracted from App.tsx.
// Pure types only (erased at runtime) so any module can import them freely.

export type AppMode = 'idle' | 'lmstudio' | 'tts' | 'playing' | 'error'
export type GazeMode = 'pointer' | 'idle'
export type SettingsTab = 'broadcast' | 'avatar' | 'scene' | 'dictionary' | 'personality'
export type IdleOverrideMode =
  | 'auto'
  | 'idle_normal'
  | 'idle_joy'
  | 'idle_sadness'
  | 'idle_anger'
  | 'idle_disgust'
  | 'idle_surprise'
  | 'idle_fear'
  | 'idle_trust'
  | 'idle_anticipation'

export type HealthPayload = {
  ok: boolean
  avatar_path?: string
  lip_avatar_path?: string
  crop_factor?: number
  device?: string
  cuda_device_name?: string | null
  enable_image_restoration?: boolean
  image_restoration_mode?: ImageRestorationMode
}


export type IdleOverridePayload = {
  ok: boolean
  mode: IdleOverrideMode
  options: IdleOverrideMode[]
}




export type SpeechSession = {
  session_id: string
  text: string
  audio_url: string
  frame_jpg_url?: string
  duration_ms: number
  fps: number
  base_t?: number
  idle_emotion_mode?: IdleOverrideMode
  pose_prepare_ms?: number
  llm_raw_reply?: string
  llm_reply?: string
  tts_text?: string
  speech_text?: string
  llm_elapsed_ms?: number
  tts_elapsed_ms?: number
  llm_model?: string
  tts_base_url?: string
}

export type ChatMessage = {
  role: 'user' | 'ai'
  text: string
  raw?: string
  authorName?: string
  avatarUrl?: string
  externalId?: string
  at: string
}

export type BroadcastComment = {
  id?: string
  message?: string
  author_name?: string
  author_channel_id?: string
  author_image_url?: string
  received_at?: string
  timestamp?: number
  type?: string
  // chat-reader が載せる直近のコメント (古い順、最後が最新)
  recent?: BroadcastComment[]
}

// 視聴者レベルシステム用: Face-react に送る視聴者識別情報。
export type ChatViewer = {
  userId: string
  authorName?: string
  avatarUrl?: string
}

// broadcast キューの1件。コメント本文と視聴者識別を一緒に持つ。
export type BroadcastChatItem = {
  text: string
  userId?: string
  authorName?: string
  avatarUrl?: string
  // キャラクター名での呼びかけコメントかどうか。true なら独り言再生を割り込んで優先的に処理する。
  priority?: boolean
}

export type BroadcastLatestCommentPayload = {
  ok: boolean
  comment: BroadcastComment | null
}

export type CanvasBroadcastMessage =
  | { type: 'messages'; messages: ChatMessage[] }
  | { type: 'play-session'; session: SpeechSession; messages: ChatMessage[] }
  | { type: 'gaze-pointer'; pointer: GazePointer }
  | { type: 'settings'; settings: FrontendSettings }
  | { type: 'portrait-transform'; transform: PortraitTransform }
  | { type: 'stop' }

export type CanvasSessionState = {
  version: number
  session: SpeechSession | null
  messages: ChatMessage[]
  updatedAt: number
}

export type DictionaryEntry = {
  id: string
  source: string
  reading: string
}

export type TtsDictionaryPayload = {
  path: string
  entries: Record<string, string>
}

export type ReadingSuggestion = {
  word: string
  reading: string
  method: string
  ts: string
}

export type ReadingSuggestionsPayload = {
  suggestions: ReadingSuggestion[]
}

export type ProhibitedTermsDictionaryPayload = {
  path: string
  terms: string[]
  reply: string
}

// viewers.db の1行 (Face-react GET /viewers)。設定画面の視聴者情報ブラウザで使用。
export type ViewerRecord = {
  platform: string
  user_id: string
  display_name: string | null
  level: number
  exp: number
  affinity: number
  comment_count: number
  first_seen: number
  last_seen: number
  name_registered: number
}

export type ViewersPayload = {
  viewers: ViewerRecord[]
}

export type MouthParamKey =
  | 'aaa' | 'eee' | 'woo' | 'smile'
  | 'yp3_X' | 'yp7_X' | 'yp7_Y' | 'yp14_X' | 'yp14_Z' | 'yp19_Z'
export type VisemeKey = 'あ' | 'い' | 'う' | 'え' | 'お' | 'ん'
export type VisemeParams = Record<MouthParamKey, number>
export type PlutchikEmotion =
  | 'joy' | 'sadness' | 'anger' | 'disgust' | 'surprise' | 'fear' | 'trust' | 'anticipation'
export type VisemeTabKey = 'default' | PlutchikEmotion
export type VisemePresetPayload = {
  path?: string
  order?: VisemeKey[]
  limits?: Record<MouthParamKey, [number, number]>
  visemes: Record<VisemeKey, VisemeParams>
  emotions?: Partial<Record<PlutchikEmotion, Record<VisemeKey, VisemeParams>>>
}




export type PortraitKind = 'idle' | 'lip' | 'body'
export type BackgroundKind = 'none' | 'image' | 'airi-wave'
export type ImageRestorationMode = 'off' | 'full' | 'face'


export type CanvasBackground = {
  kind: BackgroundKind
  name: string
  url: string
  color?: string
}


export type PortraitTransform = {
  offset: {
    x: number
    y: number
  }
  scale: number
}

export type GazePointer = {
  x: number
  y: number
}


// Originally `typeof defaultThemeColors`; made explicit here so this module stays
// value-free (no import from constants.ts). `defaultThemeColors` is annotated with
// this type in constants.ts, keeping the two in sync.
export type ThemeColors = {
  primary: string
  pink: string
  cyan: string
  blue: string
  text: string
  canvasBackground: string
  liveChatBackground: string
  liveChatBackgroundAlpha: number
  liveChatHeaderAlpha: number
  liveChatText: string
  liveChatUser: string
  liveChatUserCard: string
  liveChatUserText: string
  commentBackground: string
  commentText: string
  commentOutline: string
  commentAuthorOutline: string
  speechBackground: string
  speechText: string
  speechOutline: string
  topicText: string
}
export type ChromaSettings = {
  enabled: boolean
  whiteOnly: boolean
  // Request BiRefNet alpha masks packed into the frame from Face-react
  // (`mask=1`); falls back to the white key when the server sends plain frames.
  serverMask: boolean
  color: string
  tolerance: number
  softness: number
  defringe: boolean
}
export type LiveChatLayout = {
  x: number
  y: number
  width: number
  height: number
}
export type SpeechCardLayout = LiveChatLayout & {
  alpha: number
}
export type CommentCardLayout = LiveChatLayout & {
  alpha: number
}
export type FrontendSettings = {
  background: CanvasBackground
  moodText: string
  topicText: string
  starParticlesEnabled: boolean
  gazeMode: GazeMode
  gazePointer: GazePointer
  gazeRoll: number
  liveChatLayout: LiveChatLayout
  speechCardLayout: SpeechCardLayout
  commentCardLayout: CommentCardLayout
  themeColors: ThemeColors
  chroma: ChromaSettings
  // 顔フレームのクロスフェード擬似補間 (前フレーム保持+実フレーム間隔での
  // フェードイン)。低い顔FPSのカクつき緩和 (2026-07-13)。
  faceCrossfade: boolean
  // 声の大きさ (0-100%)。HTMLAudioElement.volume に反映 (2026-07-26)。
  voiceVolume: number
  // 可逆フレーム(PNG)。true で顔フレームを /idle,/speech,/song の *.png で要求し、
  // 右半分にパックしたマスクの非可逆圧縮エッジ劣化を防ぐ。転送量は約10倍になる
  // ため既定 false (JPEG と実配信で A/B するためのトグル、2026-08-02)。
  losslessFrames: boolean
  // 顔と体を左右反転して描画する (表示のみ。背景・字幕は反転しない、2026-09-22)。
  mirrorAvatar: boolean
  // 配信カードの見た目。
  cardStyle: CardStyle
  // AUTO 独り言。Chrome と OBS など別ブラウザの画面でも同じ値になるよう共有する。
  autoIdleSpeech: AutoIdleSpeechSettings
}
export type CardStyle = 'default' | 'cute'
export type AutoIdleSpeechSettings = { enabled: boolean; silenceSec: number }
export type ThemeColorKey = {
  [Key in keyof ThemeColors]: ThemeColors[Key] extends string ? Key : never
}[keyof ThemeColors]

export type BrowserSpeechRecognitionResult = {
  isFinal: boolean
  0: {
    transcript: string
  }
}

export type BrowserSpeechRecognitionEvent = {
  resultIndex: number
  results: {
    length: number
    [index: number]: BrowserSpeechRecognitionResult
  }
}

export type BrowserSpeechRecognitionErrorEvent = {
  error: string
  message?: string
}

export type BrowserSpeechRecognition = {
  lang: string
  continuous: boolean
  interimResults: boolean
  maxAlternatives: number
  onstart: (() => void) | null
  onend: (() => void) | null
  onerror: ((event: BrowserSpeechRecognitionErrorEvent) => void) | null
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null
  start: () => void
  stop: () => void
  abort: () => void
}

export type BrowserSpeechRecognitionConstructor = new () => BrowserSpeechRecognition

declare global {
  interface Window {
    SpeechRecognition?: BrowserSpeechRecognitionConstructor
    webkitSpeechRecognition?: BrowserSpeechRecognitionConstructor
  }
}
