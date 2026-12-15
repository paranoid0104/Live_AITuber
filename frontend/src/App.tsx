import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent } from 'react'
import {
  Activity,
  BookOpen,
  Bot,
  Check,
  Image as ImageIcon,
  MessageSquare,
  Mic2,
  Plus,
  Play,
  ImageUp,
  RefreshCw,
  Save,
  ScrollText,
  Send,
  Server,
  Settings,
  Trash2,
  Users,
  Volume2,
  X,
} from 'lucide-react'
import './App.css'

import type {
  AppMode, GazeMode, IdleOverrideMode, HealthPayload, SpeechSession, ChatMessage,
  ChatViewer, BroadcastChatItem, BroadcastLatestCommentPayload, CanvasBroadcastMessage,
  CanvasSessionState,
  PlutchikEmotion,
  PortraitKind, BackgroundKind, ImageRestorationMode,
  PortraitTransform, GazePointer,
  ThemeColors, LiveChatLayout, SpeechCardLayout, CommentCardLayout, FrontendSettings, ThemeColorKey, CardStyle,
  BrowserSpeechRecognition, SettingsTab, ChromaSettings, VisemeKey, } from './types'

import {
  starParticlesFps, speechFps, canvasWidth, canvasHeight, isPortraitCanvas, canvasBroadcastChannelName, portraitProcessSize, defaultTopColor,
  accentPurple, idleOverrideOptions,
  visemeOrder, mouthParamKeys, mouthParamLimits, moodTextStorageKey, topicTextStorageKey, minSettingsPaneWidth, maxSettingsPaneWidth,
  defaultThemeColors, defaultChromaSettings, plutchikEmotions,
  defaultLiveChatLayout, defaultSpeechCardLayout, defaultCommentCardLayout, themeColorFields, cardColorFields,
  cardLabels, cardStyleOptions, canvasOrientation, followsSceneOrientation, canvasOrientationUrl, type CanvasOrientation,
} from './constants'

import { postCanvasBroadcast } from './lib/broadcast'
import { frontendStateUrl, requestJson } from './lib/http'
import { loadCharacter, type CharacterInfo } from './lib/character'
import {
  clampNumber, hexToRgb, hexToRgba, formatMs, sampleTopColor, nowTime, nowClockTime, nowDateLabel, timeFromIso, portraitChatFontSize,
} from './lib/format'
import {
  chatSpeakRequestBody, frameExtension, speechFrameRequest, speechSessionFrameUrl,
} from './lib/speechPlayback'
import { audioStartDelayMs, nextPlaybackAction, sessionDeadlineMs } from './lib/playbackLifecycle'
import {
  loadStoredBackground, saveStoredBackground, saveStoredText, loadStoredThemeColors, saveStoredThemeColors,
  loadStoredLiveChatLayout, saveStoredLiveChatLayout, loadStoredSpeechCardLayout,
  saveStoredSpeechCardLayout, loadStoredCommentCardLayout, saveStoredCommentCardLayout,
  loadStoredPortraitTransform, saveStoredPortraitTransform,
  loadStoredGazePointer, saveStoredGazePointer, loadStoredGazeMode, saveStoredGazeMode,
  loadStoredGazeRoll, saveStoredGazeRoll, loadStoredSettingsTab, saveStoredSettingsTab,
  loadStoredSettingsPaneWidth, saveStoredSettingsPaneWidth,
  loadStoredChroma, saveStoredChroma,
  loadStoredAutoIdleSpeech, saveStoredAutoIdleSpeech, loadStoredFaceCrossfade, saveStoredFaceCrossfade,
  loadStoredVoiceVolume, saveStoredVoiceVolume,
  loadStoredLosslessFrames, saveStoredLosslessFrames,
  loadStoredMirrorAvatar, saveStoredMirrorAvatar, loadStoredCardStyle, saveStoredCardStyle,
  loadStoredStarParticlesEnabled, saveStoredStarParticlesEnabled,
  loadStoredControlOnlyMode, saveStoredControlOnlyMode,
  loadStoredShowStarFps, saveStoredShowStarFps,
  } from './lib/storage'
import {
  shouldFireIdleSpeech, nextIdleSpeechThreshold, aptThresholdScale,
  } from './lib/idleSpeechGate'
import {
  broadcastCommentKey, enqueueBroadcastComment, isPriorityComment, shouldInterruptPlayback, unseenBroadcastComments,
} from './lib/broadcastQueue'
import type { PlaybackKind } from './lib/broadcastQueue'
import {
  normalizeLiveChatLayout, normalizeSpeechCardLayout, normalizeCommentCardLayout, normalizeFrontendSettings,
  normalizePortraitTransform, } from './lib/normalize'
import {
  drawAiriWaveBackground, fillGingham, drawStarParticles, visibleSpeechText, drawGazePointer,
  drawSpeechCaption, cutePopScale, drawPortraitImage, applySoftWhiteKey, applyServerAlphaMask,
} from './lib/canvasDraw'
import { useMoodAndTopic } from './hooks/useMoodAndTopic'
import { useIdleOverride } from './hooks/useIdleOverride'
import { useDictionary } from './hooks/useDictionary'
import { useViewers, viewerKey } from './hooks/useViewers'
import { useProhibitedTerms } from './hooks/useProhibitedTerms'
import { useVisemePresets } from './hooks/useVisemePresets'
import { useVisemePreview } from './hooks/useVisemePreview'
import { usePersona } from './hooks/usePersona'


function resultStatusText(finalTranscript: string, interimTranscript: string) {
  const finalText = finalTranscript.trim()
  const interimText = interimTranscript.trim()
  if (finalText && interimText) return `Recognizing: ${finalText}${interimText}`
  if (finalText) return `Recognized: ${finalText}`
  if (interimText) return `Recognizing: ${interimText}`
  return 'Listening...'
}

// Name shown for text typed into the control panel.
const defaultChatUserName = 'You'

// Settings-pane tab bar: id (validated against constants.settingsTabs) + label + icon.
const settingsTabItems = [
  { id: 'broadcast', label: '配信', Icon: Server },
  { id: 'avatar', label: 'アバター', Icon: Bot },
  { id: 'scene', label: 'シーン', Icon: ImageIcon },
  { id: 'dictionary', label: '辞書', Icon: BookOpen },
  { id: 'personality', label: '人格', Icon: ScrollText },
] as const satisfies readonly { id: SettingsTab; label: string; Icon: typeof Server }[]




const LLM_BACKEND_LABELS: Record<string, string> = {
  openrouter: 'OpenRouter',
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  xai: 'xAI',
  sakura: 'Sakura',
  lmstudio: 'LM Studio',
}











// alkana/acronym は高信頼 (機械的に一意変換できる) ため、既定では提案キューに出さない。
const SUGGESTION_HIGH_CONFIDENCE_METHODS = new Set(['alkana', 'acronym'])


// JSON Merge Patch (RFC 7396-ish) helper for the settings save effect below: instead of
// PUTting the full FrontendSettings on every change (which lets a stale tab's snapshot
// clobber fields another tab just saved), we diff against the last-synced snapshot and
// PATCH only what actually changed.
type JsonObject = Record<string, unknown>

function isJsonObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

// Returns a merge patch containing only the keys that differ between `previous` and `next`
// (recursing into nested plain objects), or undefined if nothing changed. Removed keys are
// encoded as null, matching JSON Merge Patch semantics.
function createMergePatch(previous: JsonObject, next: JsonObject): JsonObject | undefined {
  const patch: JsonObject = {}
  let changed = false
  const keys = new Set([...Object.keys(previous), ...Object.keys(next)])
  for (const key of keys) {
    const prevValue = previous[key]
    const nextValue = next[key]
    if (isJsonObject(prevValue) && isJsonObject(nextValue)) {
      const nested = createMergePatch(prevValue, nextValue)
      if (nested !== undefined) {
        patch[key] = nested
        changed = true
      }
      continue
    }
    if (!Object.is(prevValue, nextValue)) {
      patch[key] = nextValue === undefined ? null : (nextValue as JsonObject[string])
      changed = true
    }
  }
  return changed ? patch : undefined
}


// 共通の向きを保存してから、このタブも同じ向きの URL に読み直す (キャンバス寸法はモジュール読込時に
// 固定なので切り替えは再読込)。OBS の画面は App 内の追従ポーリングで付いてくる。
async function switchCanvasOrientation(orientation: CanvasOrientation) {
  try {
    await requestJson('/frontend/orientation', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ orientation }),
    })
    window.location.assign(canvasOrientationUrl(window.location.href, orientation))
  } catch (error) {
    console.warn('[scene] orientation switch failed', error)
  }
}

function App() {
  const isCanvasWindow = useMemo(() => {
    const params = new URLSearchParams(window.location.search)
    return params.get('canvasWindow') === '1'
  }, [])
  // ?mute=1: このタブでは音声をローカル再生しない (制御用タブ用。配信構成では
  // キャプチャ用 canvasWindow が音源で、制御タブが鳴ると二重再生になる)。再生の進行
  // (ended / 期限) は muted でも変わらないので playback ロジックには影響しない。
  const isLocalAudioMuted = useMemo(() => {
    const params = new URLSearchParams(window.location.search)
    return params.get('mute') === '1'
  }, [])
  const initialBackground = useMemo(() => loadStoredBackground(), [])
  const initialPortraitTransform = useMemo(() => loadStoredPortraitTransform(), [])
  const initialGazePointer = useMemo(() => loadStoredGazePointer(), [])
  const initialGazeRoll = useMemo(() => loadStoredGazeRoll(), [])
  const initialLiveChatLayout = useMemo(() => loadStoredLiveChatLayout(), [])
  const initialSpeechCardLayout = useMemo(() => loadStoredSpeechCardLayout(), [])
  const initialCommentCardLayout = useMemo(() => loadStoredCommentCardLayout(), [])
  const [character, setCharacter] = useState<CharacterInfo>({ name: 'AI', callNames: ['AI'], reading: '', firstPerson: '' })
  useEffect(() => {
    // brain がまだ起動していない場合に備え、取得できるまで 3 秒ごとに再試行する。
    let active = true
    let timer: number | undefined
    const attempt = async () => {
      const info = await loadCharacter()
      if (!active) return
      if (info) setCharacter(info)
      else timer = window.setTimeout(() => { void attempt() }, 3000)
    }
    void attempt()
    return () => {
      active = false
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [])
  const [health, setHealth] = useState<HealthPayload | null>(null)
  const [mode, setMode] = useState<AppMode>('idle')
  const [input, setInput] = useState('こんにちは')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [broadcastMessages, setBroadcastMessages] = useState<ChatMessage[]>([])
  const [broadcastChatQueue, setBroadcastChatQueue] = useState<BroadcastChatItem[]>([])
  const broadcastChatProcessingRef = useRef(false)
  const [session, setSession] = useState<SpeechSession | null>(null)
  const [, setRuntimeSeconds] = useState(0)
  const [portraitUrl, setPortraitUrl] = useState(
    () => `/idle/normal/frame.${frameExtension(loadStoredLosslessFrames())}?t=0`,
  )
  const [error, setError] = useState('')
  const [lastRefresh, setLastRefresh] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [activeSettingsTab, setActiveSettingsTab] = useState<SettingsTab>(() => loadStoredSettingsTab())
  const [settingsPaneWidth, setSettingsPaneWidth] = useState<number>(() => loadStoredSettingsPaneWidth())
  // Broadcast Mode。リロードで解除されると操作用タブが顔フレームを取り直し、OBS 側と
  // サーバの供給を奪い合って実 fps が落ちる (実測 39 -> 13fps) ため永続化する。
  // ?controlOnly=1 は Electron の入力窓用: プレビューで顔フレームを取りに行かせず、
  // 永続設定 (localStorage) には触れないその場限りの強制。
  const [controlOnlyMode, setControlOnlyMode] = useState(
    () => loadStoredControlOnlyMode() || new URLSearchParams(window.location.search).get('controlOnly') === '1',
  )
  // 通常タブがサーバ設定 (tmp/frontend-settings.json 等) を読み終えるまで PUT を止めるフラグ。
  // これが無いと、古い localStorage を持つタブを開いた瞬間にマウント時の保存 effect が
  // サーバ側の設定を古い値で上書きしてしまう (read-before-write。2026-07-11 実発生)。
  const [settingsSynced, setSettingsSynced] = useState(false)
  const [transformSynced, setTransformSynced] = useState(false)
  const [portraitKind, setPortraitKind] = useState<PortraitKind>('idle')
  const [portraitOffset, setPortraitOffset] = useState(initialPortraitTransform.offset)
  const [portraitScale, setPortraitScale] = useState(initialPortraitTransform.scale)
  const [gazePointer, setGazePointer] = useState(initialGazePointer)
  const [gazeMode, setGazeMode] = useState<GazeMode>(() => loadStoredGazeMode())
  const [gazeRoll, setGazeRoll] = useState(initialGazeRoll)
  const [backgroundKind, setBackgroundKind] = useState<BackgroundKind>(initialBackground.kind)
  const [backgroundName, setBackgroundName] = useState(initialBackground.name)
  const [backgroundUrl, setBackgroundUrl] = useState(initialBackground.url)
  const [backgroundVersion, setBackgroundVersion] = useState(0)
  const [backgroundSampleColor, setBackgroundSampleColor] = useState(initialBackground.color || '#ffffff')
  const [starParticlesEnabled, setStarParticlesEnabled] = useState(() => loadStoredStarParticlesEnabled())
  const [showStarFps, setShowStarFps] = useState(() => loadStoredShowStarFps())
  const [starFps, setStarFps] = useState(0)
  const { moodText, setMoodText, topicText, setTopicText } = useMoodAndTopic()
  // 無音時の自動自発発話 (auto idle speech) の設定。localStorage に永続化。
  const [autoIdleSpeechEnabled, setAutoIdleSpeechEnabled] = useState(() => loadStoredAutoIdleSpeech().enabled)
  const [autoIdleSpeechSilenceSec, setAutoIdleSpeechSilenceSec] = useState(() => loadStoredAutoIdleSpeech().silenceSec)
  // brain の現在の APT 感情モード。UI 表示用の state と、interval tick から同期的に読む ref の両方を持つ。
  // brain の LLM バックエンド。サーバー状態の単純ミラー。
  const [llmBackend, setLlmBackend] = useState<{ current: string; model?: string | null; available: string[] } | null>(null)
  const [llmModels, setLlmModels] = useState<string[]>([])
  const [llmModelsLoading, setLlmModelsLoading] = useState(false)
  // brain の現在の APT 感情モード。
  const [aptMode, setAptMode] = useState<string | null>(null)
  const aptModeRef = useRef<string | null>(null)
  const [themeColors, setThemeColors] = useState<ThemeColors>(() => loadStoredThemeColors())
  const { speechBackground, speechText: speechTextColor, speechOutline } = themeColors
  const [liveChatLayout, setLiveChatLayout] = useState(initialLiveChatLayout)
  const [speechCardLayout, setSpeechCardLayout] = useState(initialSpeechCardLayout)
  const [commentCardLayout, setCommentCardLayout] = useState(initialCommentCardLayout)
  const [speechRecognitionSupported] = useState(
    () => typeof window !== 'undefined' && Boolean(window.SpeechRecognition || window.webkitSpeechRecognition),
  )
  const [speechListening, setSpeechListening] = useState(false)
  const [speechStatus, setSpeechStatus] = useState('')
  const [micLevel, setMicLevel] = useState(0)
  const initialChroma = useMemo(() => loadStoredChroma(), [])
  const [chromaEnabled, setChromaEnabled] = useState(initialChroma.enabled)
  const [chromaWhiteOnly, setChromaWhiteOnly] = useState(initialChroma.whiteOnly)
  const [chromaServerMask, setChromaServerMask] = useState(initialChroma.serverMask)
  const [imageRestorationEnabled, setImageRestorationEnabled] = useState(false)
  const [imageRestorationMode, setImageRestorationMode] = useState<ImageRestorationMode>('off')
  const [imageRestorationSaving, setImageRestorationSaving] = useState(false)
  const [cropFactorDraft, setCropFactorDraft] = useState(2.5)
  const [cropFactorSaving, setCropFactorSaving] = useState(false)
  const [chromaColor, setChromaColor] = useState(initialChroma.color)
  const [chromaTolerance, setChromaTolerance] = useState(initialChroma.tolerance)
  const [chromaSoftness, setChromaSoftness] = useState(initialChroma.softness)
  const [chromaDefringe, setChromaDefringe] = useState(initialChroma.defringe)
  const {
    visemeDraftsByTab, activeVisemeTab, setActiveVisemeTab, editedVisemeEmotions,
    visemePresetPath, visemePresetStatus, visemePresetSaving, loadVisemePresets, updateVisemeDraft, resetVisemeEmotion,
  } = useVisemePresets()
  const [previewViseme, setPreviewViseme] = useState<VisemeKey>('あ')
  // パネルが隠れている間は GPU を使わない (params=null でフックが休む)。
  const { visemePreviewUrl, visemePreviewError } = useVisemePreview(
    settingsOpen && activeSettingsTab === 'avatar' ? visemeDraftsByTab[activeVisemeTab][previewViseme] : null,
  )
  const {
    dictionaryEntries, dictionaryDraftEntries, dictionaryPath, dictionaryStatus, dictionarySaving, dictionaryLoaded,
    dictionaryBrowserOpen, setDictionaryBrowserOpen,
    loadDictionary, saveDictionary, addDictionaryEntry, updateDictionaryEntry,
    removeDictionaryEntry, removeRegisteredDictionaryEntry,
    suggestions, suggestionsStatus, loadSuggestions, resolveSuggestion,
  } = useDictionary()
  const [suggestionShowHighConfidence, setSuggestionShowHighConfidence] = useState(false)
  const [suggestionDrafts, setSuggestionDrafts] = useState<Record<string, string>>({})
  const visibleSuggestions = useMemo(
    () => suggestions.filter((s) => suggestionShowHighConfidence || !SUGGESTION_HIGH_CONFIDENCE_METHODS.has(s.method)),
    [suggestions, suggestionShowHighConfidence],
  )
  const updateSuggestionDraft = useCallback((word: string, value: string) => {
    setSuggestionDrafts((drafts) => ({ ...drafts, [word]: value }))
  }, [])
  const {
    viewers, viewerDrafts, viewersStatus, viewersSaving,
    viewersOpen, setViewersOpen,
    loadViewers, updateViewerDraft, saveViewer, deleteViewer,
  } = useViewers()
  const {
    prohibitedTerms, prohibitedDraftTerms, prohibitedTermsPath, prohibitedTermsReply,
    prohibitedTermsStatus, prohibitedTermsSaving, prohibitedTermsBrowserOpen, setProhibitedTermsBrowserOpen,
    loadProhibitedTerms, saveProhibitedTerms, addProhibitedTerm, updateProhibitedTerm,
    removeProhibitedTerm, removeRegisteredProhibitedTerm,
  } = useProhibitedTerms()
  const {
    personaText, personaDraft, setPersonaDraft, personaPath, personaStatus, personaSaving,
    loadPersona, savePersona,
  } = usePersona()
  const [avatarResourcesReloading, setAvatarResourcesReloading] = useState(false)
  const [avatarResourcesStatus, setAvatarResourcesStatus] = useState('')
  const shouldRenderCanvas = isCanvasWindow || !controlOnlyMode
  // 声の大きさ (0-100%)。audioRef.current.volume に反映 (2026-07-26)。
  const [voiceVolume, setVoiceVolume] = useState(() => loadStoredVoiceVolume())
  // playSession は useCallback (deps: publishCanvasSession, requestPortrait) のため、
  // voiceVolume を deps に足すと歌/独り言/実況を含む全発話経路で再生成されてしまう。
  // 他の可変値と同じく ref 経由で最新値を読ませる (webglBodyRef と同じパターン)。
  const voiceVolumeRef = useRef(voiceVolume)
  useEffect(() => { voiceVolumeRef.current = voiceVolume }, [voiceVolume])
  // 可逆フレーム(PNG)。既定OFF(JPEG)。requestPortrait/playSession から読まれる
  // (idle自己連鎖・rAF tick・speechSessionFrameUrl) ため、voiceVolumeRef と同じ
  // 理由で ref 経由にする — deps に足すと requestPortrait 経由で playSession まで
  // 再生成が連鎖する (2026-08-02)。
  const [losslessFrames, setLosslessFrames] = useState(() => loadStoredLosslessFrames())
  const losslessFramesRef = useRef(losslessFrames)
  useEffect(() => { losslessFramesRef.current = losslessFrames }, [losslessFrames])
  // 顔と体だけを左右反転して描画する。currentPointerGaze (deps [] の useCallback) から
  // ref 経由で読むため、losslessFramesRef と同じパターンにする (2026-09-22)。
  const [mirrorAvatar, setMirrorAvatar] = useState(() => loadStoredMirrorAvatar())
  const mirrorAvatarRef = useRef(mirrorAvatar)
  useEffect(() => { mirrorAvatarRef.current = mirrorAvatar }, [mirrorAvatar])
  const [cardStyle, setCardStyle] = useState<CardStyle>(() => loadStoredCardStyle())
  const labels = cardLabels[cardStyle]
  const cardStyleRef = useRef(cardStyle)
  useEffect(() => { cardStyleRef.current = cardStyle }, [cardStyle])
  // 発話カードの「ぽよん」用: いま出ている文と、出始めた時刻。
  const speechPopRef = useRef({ text: '', at: Number.NEGATIVE_INFINITY })
  // 顔フレームのクロスフェード擬似補間 (前フレーム保持+実フレーム間隔フェードイン)
  const [faceCrossfade, setFaceCrossfade] = useState(() => loadStoredFaceCrossfade())
  // currentPointerGaze (deps [] の useCallback) が顔の中心を出すのに使う。最新の値を ref 経由で読ませる。
  const activePortraitRef = useRef({ offset: portraitOffset, scale: portraitScale })
  useEffect(() => { activePortraitRef.current = { offset: portraitOffset, scale: portraitScale } }, [portraitOffset, portraitScale])
  const portraitTransformRef = useRef(initialPortraitTransform)
  const gazePointerRef = useRef(initialGazePointer)
  const gazeSmoothedRef = useRef({ x: 0, y: 0 })
  const frontendSettingsRef = useRef<FrontendSettings>({
    background: initialBackground,
    moodText,
    topicText,
    starParticlesEnabled,
    gazeMode,
    gazePointer,
    gazeRoll,
    liveChatLayout: initialLiveChatLayout,
    speechCardLayout: initialSpeechCardLayout,
    commentCardLayout: initialCommentCardLayout,
    themeColors,
    chroma: defaultChromaSettings,
    faceCrossfade,
    voiceVolume,
    losslessFrames,
    mirrorAvatar,
    cardStyle,
    autoIdleSpeech: { enabled: autoIdleSpeechEnabled, silenceSec: autoIdleSpeechSilenceSec },
  })
  // 生成中の独り言を OFF で捨てるため、speakIdleSpeech が await の後に最新値を読む。
  const autoIdleSpeechEnabledRef = useRef(autoIdleSpeechEnabled)
  useEffect(() => { autoIdleSpeechEnabledRef.current = autoIdleSpeechEnabled }, [autoIdleSpeechEnabled])
  // この画面で AUTO 独り言を最後に触った時刻。直後のポーリング結果 (PATCH 前の古い値) で戻さないため。
  const autoIdleSpeechEditedAtRef = useRef(0)
  const backendOnlineRef = useRef(false)
  const idleStartRef = useRef(0)
  const { idleOverrideMode, idleOverrideSaving, loadIdleOverride, updateIdleOverride } = useIdleOverride({ idleStartRef, setError })
  const lastIdleFrameRef = useRef(-1)
  const sessionIdRef = useRef<string | null>(null)
  const sessionQueueRef = useRef<SpeechSession[]>([])
  // STREAM 発話中の consumeNdjson fetch を中断するための AbortController。
  // 進行中は非null。stopPlayback / 新規コメント割り込みで abort() して null に戻す。
  const playSessionRef = useRef<((nextSession: SpeechSession) => Promise<void>) | null>(null)
  // 再生の生命周期用タイマー (2026-08-13)。rAF はバックグラウンドタブで止まるが
  // setTimeout は絞られるだけで止まらないので、音声の開始と終了の保険はこちらに載せる。
  const audioStartTimerRef = useRef<number | null>(null)
  const playbackDeadlineTimerRef = useRef<number | null>(null)
  // 現セッションの終了期限 (performance.now() 基準)。タブ復帰時の取りこぼし判定に使う。
  const playbackDeadlineRef = useRef<number | null>(null)
  // advanceOrFinish は playSession より後方で定義されるため ref 経由で呼ぶ
  // (playSessionRef と同じ相互参照の回避)。
  const advanceOrFinishRef = useRef<((reason: string) => void) | null>(null)
  // stopPlayback は chatText より後方で定義されるため、chatText 側からは
  // このミラー ref 経由で呼び出す (playSessionRef と同じパターン)。
  const stopPlaybackRef = useRef<(() => void) | null>(null)
  const canvasSessionVersionRef = useRef(0)
  const seenBroadcastCommentsRef = useRef<Set<string> | null>(null)
  const playingRef = useRef(false)
  // 現在再生中(mode='playing')の発話種別。chat=視聴者応答、monologue=自発発話(独り言/実況/broadcast_open)、
  // song=歌枠。コメント割り込み判定 (shouldInterruptPlayback) が monologue のみを対象にするために使う。
  const playbackKindRef = useRef<PlaybackKind | null>(null)
  // broadcastChatQueue.length を tick 側から同期的に読むための鏡合わせ ref。
  // speakIdleSpeech の生成中に新規コメントが積まれたら、生成済み音声を破棄して発話を中断する。
  const broadcastChatQueueLengthRef = useRef(0)
  useEffect(() => {
    broadcastChatQueueLengthRef.current = broadcastChatQueue.length
  }, [broadcastChatQueue])
  const portraitInFlightRef = useRef(0)
  const portraitSeqRef = useRef(0)
  const portraitDisplayedSeqRef = useRef(0)
  const pendingPortraitUrlRef = useRef<string | null>(null)
  // loadHealth (定義位置が requestPortrait より前) からバックエンド復帰時に
  // フレーム連鎖を再点火するための参照。playSessionRef 等と同じ ref パターン。
  const requestPortraitRef = useRef<((url: string) => void) | null>(null)
  // 顔フレーム画像のロード完了時刻 (直近2秒分)。FPS オーバーレイの「face FPS」
  // (= Face-react が実際に顔を更新できているレート) の計測用。
  const faceFrameTimesRef = useRef<number[]>([])
  // 2秒窓で刈り込んで fps を返す。オーバーレイ描画とサーバー報告の両方から呼ぶ。
  // 以前は刈り込みが描画側 (showStarFps が true のとき) にしか無く、表示 OFF だと
  // 配列が伸び続けていた。
  const measureFaceFps = useCallback(() => {
    const times = faceFrameTimesRef.current
    const nowMs = performance.now()
    while (times.length > 0 && nowMs - times[0] > 2000) times.shift()
    return times.length / 2
  }, [])
  const speechRecognitionRef = useRef<BrowserSpeechRecognition | null>(null)
  const speechAudioContextRef = useRef<AudioContext | null>(null)
  const speechMediaStreamRef = useRef<MediaStream | null>(null)
  const speechLevelFrameRef = useRef<number | null>(null)
  const modeRef = useRef(mode)
  const messagesRef = useRef<ChatMessage[]>([])
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const portraitLayerRef = useRef<HTMLCanvasElement | null>(null)
  const foregroundLayerRef = useRef<HTMLCanvasElement | null>(null)
  // クロスフェード擬似補間: 処理済みポートレートをフレーム毎にピンポン2バッファへ
  // 描き分け、旧フレームを保持したまま新フレームをフェードインさせる。
  const portraitPingPongRef = useRef<(HTMLCanvasElement | null)[]>([null, null])
  const crossfadeBlendCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const crossfadeStateRef = useRef<{ lastImage: HTMLImageElement | null; index: number; fadeStart: number; fadeDuration: number }>({
    lastImage: null, index: 0, fadeStart: 0, fadeDuration: 100,
  })
  const backgroundCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const backgroundCacheKeyRef = useRef('')
  const serverMaskCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const backgroundImageRef = useRef<HTMLImageElement | null>(null)

  const dragRef = useRef<
    // offsetX/offsetY は掴んだ時点の値 。
    | { kind: 'portrait'; pointerId: number; startX: number; startY: number; offsetX: number; offsetY: number }
    | { kind: 'gaze'; pointerId: number }
    | null
  >(null)

  const aiStatusLabel = useMemo(() => {
    if (mode === 'lmstudio') return 'Thinking... ♡'
    if (mode === 'tts') return 'Speaking ♪'
    if (mode === 'playing') return 'Speaking ♪'
    if (mode === 'error') return 'Error'
    return 'Listening...'
  }, [mode])
  const isSpeakingStatus = aiStatusLabel === 'Speaking ♪'
  const canvasThemeStyle = useMemo(() => ({
    '--app-pri': themeColors.primary,
    '--app-pink': themeColors.pink,
    '--app-cyan': themeColors.cyan,
    '--app-blue': themeColors.blue,
    '--app-text': themeColors.text,
    '--app-glass': hexToRgba(themeColors.primary, 0.24),
    '--app-border': hexToRgba(themeColors.primary, 0.4),
    '--app-chat-bg': hexToRgba(themeColors.liveChatBackground, themeColors.liveChatBackgroundAlpha),
    '--app-chat-header-bg': hexToRgba(themeColors.primary, 0.24),
    '--app-chat-text': themeColors.liveChatText,
    '--app-chat-user': themeColors.liveChatUser,
    '--app-chat-user-card': themeColors.liveChatUserCard,
    '--app-chat-user-text': themeColors.liveChatUserText,
    '--app-topic-text': themeColors.topicText,
    '--app-comment-text': themeColors.commentText,
    '--app-comment-outline': themeColors.commentOutline,
    '--app-comment-author-outline': themeColors.commentAuthorOutline,
  }) as CSSProperties, [themeColors])
  const liveChatOverlayStyle = useMemo(() => ({
    left: `${liveChatLayout.x}px`,
    top: `${liveChatLayout.y}px`,
    width: `${liveChatLayout.width}px`,
    height: `${liveChatLayout.height}px`,
  }) as CSSProperties, [liveChatLayout])

  // The COMMENT deck is independently positioned/sized (like the Live Chat card),
  // overriding the CSS right/bottom anchor with explicit left/top/width/height.
  const commentDeckStyle = useMemo(() => ({
    left: `${commentCardLayout.x}px`,
    top: `${commentCardLayout.y}px`,
    right: 'auto',
    bottom: 'auto',
    width: `${commentCardLayout.width}px`,
    height: `${commentCardLayout.height}px`,
    '--app-comment-bg': hexToRgba(themeColors.commentBackground, commentCardLayout.alpha),
  }) as CSSProperties, [commentCardLayout, themeColors.commentBackground])

  // audio 要素は src を差し替えても volume を保持するので本来はこの effect だけで
  // 足りるが、要素自体が isCanvasWindow で通常窓/キャンバス窓の2箇所に分岐して
  // 存在するため、playSession 側 (audio.src 代入直後) にも保険として同じ代入を置く。
  useEffect(() => {
    if (audioRef.current) audioRef.current.volume = clampNumber(voiceVolume, 0, 100) / 100
  }, [voiceVolume])


  useEffect(() => {
    saveStoredThemeColors(themeColors)
  }, [themeColors])

  useEffect(() => {
    modeRef.current = mode
  }, [mode])


  useEffect(() => {
    messagesRef.current = messages
  }, [messages])

  useEffect(() => {
    saveStoredGazeMode(gazeMode)
  }, [gazeMode])

  useEffect(() => {
    saveStoredSettingsTab(activeSettingsTab)
  }, [activeSettingsTab])

  useEffect(() => {
    saveStoredGazeRoll(gazeRoll)
  }, [gazeRoll])


  useEffect(() => {
    saveStoredControlOnlyMode(controlOnlyMode)
  }, [controlOnlyMode])

  useEffect(() => {
    saveStoredShowStarFps(showStarFps)
  }, [showStarFps])



  useEffect(() => {
    if (!isCanvasWindow && !settingsSynced) return
    const settings = normalizeFrontendSettings({
      background: {
        kind: backgroundKind,
        name: backgroundName,
        url: backgroundUrl,
        color: backgroundSampleColor,
      },
      moodText,
      topicText,
      starParticlesEnabled,
      gazeMode,
      gazePointer,
      gazeRoll,
      liveChatLayout,
      speechCardLayout,
      commentCardLayout,
      themeColors,
      chroma: {
        enabled: chromaEnabled,
        whiteOnly: chromaWhiteOnly,
        serverMask: chromaServerMask,
        color: chromaColor,
        tolerance: chromaTolerance,
        softness: chromaSoftness,
        defringe: chromaDefringe,
      },
      faceCrossfade,
      voiceVolume,
      losslessFrames,
      mirrorAvatar,
      cardStyle,
      autoIdleSpeech: { enabled: autoIdleSpeechEnabled, silenceSec: autoIdleSpeechSilenceSec },
    })
    // Diff against the last-synced snapshot before overwriting the ref, so the PATCH below
    // only carries what actually changed since the last save (see createMergePatch above).
    const patch = createMergePatch(frontendSettingsRef.current as unknown as JsonObject, settings as unknown as JsonObject)
    frontendSettingsRef.current = settings
    saveStoredBackground(settings.background)
    saveStoredText(moodTextStorageKey, settings.moodText)
    saveStoredText(topicTextStorageKey, settings.topicText)
    saveStoredThemeColors(settings.themeColors)
    saveStoredLiveChatLayout(settings.liveChatLayout)
    saveStoredSpeechCardLayout(settings.speechCardLayout)
    saveStoredCommentCardLayout(settings.commentCardLayout)
    saveStoredChroma(settings.chroma)
    saveStoredStarParticlesEnabled(settings.starParticlesEnabled)
    saveStoredFaceCrossfade(settings.faceCrossfade)
    saveStoredVoiceVolume(settings.voiceVolume)
    saveStoredLosslessFrames(settings.losslessFrames)
    saveStoredMirrorAvatar(settings.mirrorAvatar)
    saveStoredCardStyle(settings.cardStyle)
    saveStoredAutoIdleSpeech(settings.autoIdleSpeech)
    if (isCanvasWindow) return
    if (patch === undefined) return
    void requestJson<FrontendSettings>(frontendStateUrl('/frontend/settings'), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    })
      .then((saved) => {
        // Broadcast the server's normalized/merged snapshot, not our local `settings`, so
        // other tabs converge on what actually got persisted.
        postCanvasBroadcast({ type: 'settings', settings: saved })
      })
      .catch(() => undefined)
  }, [
    backgroundKind,
    backgroundName,
    backgroundSampleColor,
    backgroundUrl,
    chromaColor,
    chromaDefringe,
    chromaEnabled,
    chromaSoftness,
    chromaTolerance,
    chromaWhiteOnly,
    chromaServerMask,
    gazePointer,
    gazeMode,
    gazeRoll,
    isCanvasWindow,
    liveChatLayout,
    moodText,
    speechCardLayout,
    commentCardLayout,
    starParticlesEnabled,
    themeColors,
    topicText,
    faceCrossfade,
    voiceVolume,
    losslessFrames,
    mirrorAvatar,
    cardStyle,
    autoIdleSpeechEnabled,
    autoIdleSpeechSilenceSec,
    settingsSynced,
  ])

  useEffect(() => {
    if (!isCanvasWindow && !transformSynced) return
    const transform = normalizePortraitTransform({ offset: portraitOffset, scale: portraitScale })
    portraitTransformRef.current = transform
    saveStoredPortraitTransform(transform)
    if (isCanvasWindow) return
    postCanvasBroadcast({ type: 'portrait-transform', transform })
    void requestJson<PortraitTransform>(frontendStateUrl('/frontend/portrait-transform'), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(transform),
    }).catch(() => undefined)
  }, [isCanvasWindow, portraitOffset, portraitScale, transformSynced])

  useEffect(() => {
    let active = true
    const applySharedTransform = (transform: PortraitTransform) => {
      if (!active) return
      const normalized = normalizePortraitTransform(transform)
      const current = portraitTransformRef.current
      if (
        current.offset.x === normalized.offset.x &&
        current.offset.y === normalized.offset.y &&
        current.scale === normalized.scale
      ) {
        return
      }
      portraitTransformRef.current = normalized
      setPortraitOffset(normalized.offset)
      setPortraitScale(normalized.scale)
    }

    const loadSharedTransform = async () => {
      try {
        applySharedTransform(await requestJson<PortraitTransform>(frontendStateUrl('/frontend/portrait-transform')))
      } catch {
        // OBS and normal browsers can still fall back to localStorage if the dev middleware is not ready.
      }
    }

    if (!isCanvasWindow) {
      // 通常タブは起動時に1回サーバ値を正として取り込み、それまで PUT を止める (read-before-write)。
      void loadSharedTransform().finally(() => setTransformSynced(true))
      return () => {
        active = false
      }
    }

    void loadSharedTransform()
    const timer = window.setInterval(() => {
      void loadSharedTransform()
    }, 500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [isCanvasWindow])

  // 操作タブも OBS の画面も「縦型」の切り替えに追従して自分の URL を付け替える。操作タブが横のままだと
  // 横用の設定ファイルに書いてしまい、縦の画面に編集が届かない。
  useEffect(() => {
    if (!followsSceneOrientation) return undefined
    const timer = window.setInterval(() => {
      requestJson<{ orientation: CanvasOrientation }>('/frontend/orientation')
        .then(({ orientation }) => {
          if (orientation !== canvasOrientation) window.location.replace(canvasOrientationUrl(window.location.href, orientation))
        })
        .catch(() => {})
    }, 1000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    if (isCanvasWindow && isPortraitCanvas) document.title = character.name
  }, [isCanvasWindow, character.name])

  useEffect(() => {
    let active = true
    const applySharedSettings = (settings: FrontendSettings) => {
      if (!active) return
      const normalized = normalizeFrontendSettings(settings)
      const current = frontendSettingsRef.current
      if (JSON.stringify(current) === JSON.stringify(normalized)) return

      frontendSettingsRef.current = normalized
      // backgroundImageRef はここで破棄しない。kind/url が変わればロード effect が
      // 再ロードして置き換える。同一値のまま null にすると effect が発火せず
      // ref が復元されない (キャッシュ済み画像の onload がサーバー応答より先に
      // 走るリロード時に白背景として再現)。
      setBackgroundKind(normalized.background.kind)
      setBackgroundName(normalized.background.name)
      setBackgroundUrl(normalized.background.url)
      setBackgroundSampleColor(normalized.background.color || defaultTopColor)
      setMoodText(normalized.moodText)
      setTopicText(normalized.topicText)
      setStarParticlesEnabled(normalized.starParticlesEnabled)
      setGazeMode(normalized.gazeMode)
      setGazePointer(normalized.gazePointer)
      setGazeRoll(normalized.gazeRoll)
      setLiveChatLayout(normalized.liveChatLayout)
      setSpeechCardLayout(normalized.speechCardLayout)
      setCommentCardLayout(normalized.commentCardLayout)
      setThemeColors(normalized.themeColors)
      setChromaEnabled(normalized.chroma.enabled)
      setChromaWhiteOnly(normalized.chroma.whiteOnly)
      setChromaServerMask(normalized.chroma.serverMask)
      setChromaColor(normalized.chroma.color)
      setChromaTolerance(normalized.chroma.tolerance)
      setChromaSoftness(normalized.chroma.softness)
      setChromaDefringe(normalized.chroma.defringe)
      setFaceCrossfade(normalized.faceCrossfade)
      setVoiceVolume(normalized.voiceVolume)
      setLosslessFrames(normalized.losslessFrames)
      setMirrorAvatar(normalized.mirrorAvatar)
      setCardStyle(normalized.cardStyle)
      setAutoIdleSpeechEnabled(normalized.autoIdleSpeech.enabled)
      setAutoIdleSpeechSilenceSec(normalized.autoIdleSpeech.silenceSec)
      setBackgroundVersion((version) => version + 1)
    }

    const loadSharedSettings = async () => {
      try {
        applySharedSettings(await requestJson<FrontendSettings>(frontendStateUrl('/frontend/settings')))
      } catch {
        // OBS and normal browsers can still fall back to localStorage if the dev middleware is not ready.
      }
    }

    if (!isCanvasWindow) {
      // 通常タブは起動時に1回サーバ値を正として取り込み、それまで PUT を止める (read-before-write)。
      void loadSharedSettings().finally(() => setSettingsSynced(true))
      // AUTO 独り言だけは通常タブ同士 (Chrome と OBS など) でも揃える。どの画面も独り言を
      // 始められるので、片方で OFF にしても他方が ON のままだと喋り続けてしまう。
      const timer = window.setInterval(() => {
        const startedAt = performance.now()
        void requestJson<FrontendSettings>(frontendStateUrl('/frontend/settings'))
          .then((raw) => {
            if (!active || startedAt < autoIdleSpeechEditedAtRef.current + 2000) return
            const remote = normalizeFrontendSettings(raw).autoIdleSpeech
            const current = frontendSettingsRef.current.autoIdleSpeech
            if (remote.enabled === current.enabled && remote.silenceSec === current.silenceSec) return
            // ref を先に合わせて、保存 effect が同じ値を PATCH し返さないようにする。
            frontendSettingsRef.current = { ...frontendSettingsRef.current, autoIdleSpeech: remote }
            setAutoIdleSpeechEnabled(remote.enabled)
            setAutoIdleSpeechSilenceSec(remote.silenceSec)
          })
          .catch(() => undefined)
      }, 1000)
      return () => {
        active = false
        window.clearInterval(timer)
      }
    }

    void loadSharedSettings()
    const timer = window.setInterval(() => {
      void loadSharedSettings()
    }, 500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [isCanvasWindow, setMoodText, setTopicText])

  const loadHealth = useCallback(async () => {
    try {
      const data = await requestJson<HealthPayload>('/health')
      backendOnlineRef.current = true
      setHealth(data)
      setImageRestorationEnabled(Boolean(data.enable_image_restoration))
      setImageRestorationMode(data.image_restoration_mode || 'off')
      if (typeof data.crop_factor === 'number') setCropFactorDraft(data.crop_factor)
      setLastRefresh(nowTime())
      setMode((current) => (current === 'error' ? 'idle' : current))
      // 顔フレームの自己連鎖はエラーで止まり、従来は rAF tick だけが再開経路だった。
      // 非表示タブでは rAF が止まるため、バックエンド再起動後に表示へ戻るまで顔が
      // 更新されないままになる。health 成功 (5秒毎) を再点火経路として追加する。
      // in-flight ゼロのときだけ蹴るので、稼働中の連鎖には影響しない。
      if (!playingRef.current && portraitInFlightRef.current === 0) {
        const idleTime = (performance.now() - idleStartRef.current) / 1000
        requestPortraitRef.current?.(
          `/idle/normal/frame.${frameExtension(losslessFramesRef.current)}?t=${idleTime.toFixed(3)}&_=${performance.now()}`,
        )
      }
    } catch (err) {
      backendOnlineRef.current = false
      setError(err instanceof Error ? err.message : String(err))
      setMode('error')
    }
  }, [])


  const updateImageRestoration = useCallback(async (mode: ImageRestorationMode) => {
    const previousMode = imageRestorationMode
    setImageRestorationMode(mode)
    setImageRestorationEnabled(mode !== 'off')
    setImageRestorationSaving(true)
    try {
      const data = await requestJson<{ enabled: boolean; mode: ImageRestorationMode }>('/debug/image_restoration', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      })
      setImageRestorationEnabled(data.enabled)
      setImageRestorationMode(data.mode)
      setHealth((current) => current ? { ...current, enable_image_restoration: data.enabled, image_restoration_mode: data.mode } : current)
    } catch (err) {
      setImageRestorationMode(previousMode)
      setImageRestorationEnabled(previousMode !== 'off')
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setImageRestorationSaving(false)
    }
  }, [imageRestorationMode])

  const updateCropFactor = useCallback(async () => {
    const cropFactor = Math.min(5, Math.max(0.5, cropFactorDraft))
    setCropFactorSaving(true)
    try {
      const data = await requestJson<{ crop_factor: number }>('/debug/crop_factor', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ crop_factor: cropFactor }),
      })
      setCropFactorDraft(data.crop_factor)
      setHealth((current) => current ? { ...current, crop_factor: data.crop_factor } : current)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setCropFactorSaving(false)
    }
  }, [cropFactorDraft])



  const currentPointerGaze = useCallback(() => {
    const transform = activePortraitRef.current
    const pointer = gazePointerRef.current
    const drawSize = portraitProcessSize * transform.scale
    const faceCenterX = canvasWidth / 2 + transform.offset.x
    const faceCenterY = canvasHeight * 0.75 - drawSize * 0.52 + transform.offset.y
    // 反転表示中は描画が左右逆なので視線 x も反転してポインタ側を向かせる。
    const mirrorSign = mirrorAvatarRef.current ? -1 : 1
    const targetX = clampNumber((mirrorSign * (pointer.x - faceCenterX)) / (drawSize * 0.62), -1, 1)
    const targetY = clampNumber((pointer.y - faceCenterY) / (drawSize * 0.62), -1, 1)
    const smoothed = gazeSmoothedRef.current
    smoothed.x += (targetX - smoothed.x) * 0.18
    smoothed.y += (targetY - smoothed.y) * 0.18
    return smoothed
  }, [])

  const appendPointerGaze = useCallback((url: string) => {
    if (gazeMode !== 'pointer') return url
    const gaze = currentPointerGaze()
    const targetUrl = new URL(url, window.location.origin)
    targetUrl.searchParams.set('gaze_x', gaze.x.toFixed(3))
    targetUrl.searchParams.set('gaze_y', gaze.y.toFixed(3))
    targetUrl.searchParams.set('gaze_roll', gazeRoll.toFixed(2))
    return `${targetUrl.pathname}${targetUrl.search}`
  }, [currentPointerGaze, gazeMode, gazeRoll])

  const appendServerMask = useCallback((url: string) => {
    if (!chromaServerMask) return url
    const targetUrl = new URL(url, window.location.origin)
    targetUrl.searchParams.set('mask', '1')
    return `${targetUrl.pathname}${targetUrl.search}`
  }, [chromaServerMask])

  const requestPortrait = useCallback((url: string) => {
    if (!shouldRenderCanvas) return
    const urlWithGaze = appendServerMask(appendPointerGaze(url))

    const loadImage = (targetUrl: string) => {
      const seq = ++portraitSeqRef.current
      portraitInFlightRef.current += 1
      const image = new Image()
      // 画像ロードは onload/onerror がどちらも来ないままハングすることがある
      // (バックエンド再起動中にプロキシが応答を返さず待ち続ける等)。in-flight が
      // 2 のまま固着すると以後の要求がすべて pending 止まりになり、リロードする
      // まで顔が凍る (2026-08-26 実障害)。番犬でエラー扱いにして必ず解放する。
      let settled = false
      const watchdog = window.setTimeout(() => {
        if (settled) return
        console.warn('[portrait] load watchdog fired (10s), releasing in-flight slot:', targetUrl.slice(0, 80))
        finish(false)
        image.src = ''
      }, 10_000)
      const finish = (loaded: boolean) => {
        if (settled) return
        settled = true
        window.clearTimeout(watchdog)
        portraitInFlightRef.current -= 1

        // Self-sustaining idle chain, up to 2 requests deep: fire the next
        // request now, before this frame's own display work below, so the
        // server (which renders frames serially) can be working on N+1 while
        // the client here decodes/draws N. In-flight is capped at 2; errors
        // fall back to the rAF tick so failures keep their natural backoff.
        const nextUrl = pendingPortraitUrlRef.current
        if (nextUrl && portraitInFlightRef.current < 2) {
          pendingPortraitUrlRef.current = null
          loadImage(nextUrl)
        } else if (loaded && !playingRef.current && backendOnlineRef.current && portraitInFlightRef.current < 2) {
          const idleTime = (performance.now() - idleStartRef.current) / 1000
          loadImage(appendServerMask(appendPointerGaze(
            `/idle/normal/frame.${frameExtension(losslessFramesRef.current)}?t=${idleTime.toFixed(3)}&_=${performance.now()}`,
          )))
        }

        // This frame's own display work. With 2 requests in flight, completions
        // can arrive out of order; only commit if still the newest arrival so a
        // late-arriving older frame never displays over a newer one.
        if (loaded && seq > portraitDisplayedSeqRef.current) {
          portraitDisplayedSeqRef.current = seq
          setPortraitKind(targetUrl.includes('/speech/frame/') ? 'lip' : 'idle')
          setPortraitUrl(targetUrl)
          faceFrameTimesRef.current.push(performance.now())
        }
      }
      image.onload = () => finish(true)
      image.onerror = () => finish(false)
      image.src = targetUrl
    }

    if (portraitInFlightRef.current >= 2) {
      pendingPortraitUrlRef.current = urlWithGaze
      return
    }

    loadImage(urlWithGaze)
  }, [appendPointerGaze, appendServerMask, shouldRenderCanvas])

  useEffect(() => {
    requestPortraitRef.current = requestPortrait
  }, [requestPortrait])






  const faceImageInputRef = useRef<HTMLInputElement>(null)
  const loadFaceImage = useCallback(async (file: File) => {
    setAvatarResourcesReloading(true)
    setAvatarResourcesStatus(`Loading ${file.name} ...`)
    try {
      const body = new FormData()
      body.append('image', file)
      const data = await requestJson<{
        ok: boolean
        avatar_path: string
        lip_avatar_path: string
        crop_factor: number
      }>('/debug/avatar_image', {
        method: 'POST',
        body,
      })
      setHealth((current) => current ? {
        ...current,
        avatar_path: data.avatar_path,
        lip_avatar_path: data.lip_avatar_path,
        crop_factor: data.crop_factor,
      } : current)
      setCropFactorDraft(data.crop_factor)
      setPortraitUrl((current) => `${current}${current.includes('?') ? '&' : '?'}resource_reload=${performance.now()}`)
      setAvatarResourcesStatus(`Loaded ${file.name}`)
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      setAvatarResourcesStatus(message)
      setError(message)
    } finally {
      setAvatarResourcesReloading(false)
    }
  }, [])






  useEffect(() => {
    if (backgroundKind !== 'image' || !backgroundUrl) {
      backgroundImageRef.current = null
      return undefined
    }

    let active = true
    const image = new Image()
    image.onload = () => {
      if (!active) return
      backgroundImageRef.current = image
      setBackgroundSampleColor(sampleTopColor(image))
      setBackgroundVersion((current) => current + 1)
    }
    image.src = backgroundUrl

    return () => {
      active = false
    }
  }, [backgroundKind, backgroundUrl])


  useEffect(() => {
    if (!shouldRenderCanvas) return undefined
    const canvas = canvasRef.current
    const portraitLayer = portraitLayerRef.current
    const foregroundLayer = foregroundLayerRef.current
    if (!canvas || !portraitLayer || !foregroundLayer) return undefined

    let active = true
    const image = new Image()
    const renderBackgroundLayer = (timeMs: number) => {
      const backgroundCanvas = backgroundCanvasRef.current ?? document.createElement('canvas')
      backgroundCanvasRef.current = backgroundCanvas
      if (backgroundCanvas.width !== canvasWidth) backgroundCanvas.width = canvasWidth
      if (backgroundCanvas.height !== canvasHeight) backgroundCanvas.height = canvasHeight

      const cacheKey = [
        backgroundKind,
        backgroundSampleColor,
        themeColors.canvasBackground,
        backgroundVersion,
        backgroundKind === 'image' ? backgroundUrl : '',
      ].join(':')

      if (!starParticlesEnabled && backgroundKind !== 'airi-wave' && backgroundCacheKeyRef.current === cacheKey) {
        return backgroundCanvas
      }

      const backgroundContext = backgroundCanvas.getContext('2d')
      if (!backgroundContext) return backgroundCanvas

      backgroundContext.clearRect(0, 0, canvasWidth, canvasHeight)
      backgroundContext.fillStyle = themeColors.canvasBackground
      backgroundContext.fillRect(0, 0, canvasWidth, canvasHeight)
      if (backgroundKind === 'airi-wave') {
        drawAiriWaveBackground(backgroundContext, canvasWidth, canvasHeight, timeMs, backgroundSampleColor, themeColors.canvasBackground)
      } else if (backgroundKind === 'image') {
        const background = backgroundImageRef.current
        if (background) {
          const backgroundWidth = background.naturalWidth || canvasWidth
          const backgroundHeight = background.naturalHeight || canvasHeight
          const backgroundScale = Math.max(canvasWidth / backgroundWidth, canvasHeight / backgroundHeight)
          const backgroundDrawWidth = Math.round(backgroundWidth * backgroundScale)
          const backgroundDrawHeight = Math.round(backgroundHeight * backgroundScale)
          const backgroundX = Math.round((canvasWidth - backgroundDrawWidth) / 2)
          const backgroundY = Math.round((canvasHeight - backgroundDrawHeight) / 2)
          backgroundContext.drawImage(background, backgroundX, backgroundY, backgroundDrawWidth, backgroundDrawHeight)
        }
      }
      if (starParticlesEnabled) {
        drawStarParticles(backgroundContext, canvasWidth, canvasHeight, timeMs)
      }
      if (backgroundKind !== 'image') {
        backgroundContext.beginPath()
        backgroundContext.rect(0, Math.round(canvasHeight * 0.75), canvasWidth, Math.ceil(canvasHeight * 0.25))
        fillGingham(backgroundContext, canvasWidth, canvasHeight, backgroundSampleColor)
        backgroundContext.save()
        backgroundContext.strokeStyle = accentPurple
        backgroundContext.lineWidth = 4
        backgroundContext.shadowColor = 'rgba(168, 85, 247, 0.3)'
        backgroundContext.shadowBlur = 6
        backgroundContext.beginPath()
        backgroundContext.moveTo(0, Math.round(canvasHeight * 0.75))
        backgroundContext.lineTo(canvasWidth, Math.round(canvasHeight * 0.75))
        backgroundContext.stroke()
        backgroundContext.restore()
      }
      backgroundCacheKeyRef.current = backgroundKind === 'airi-wave' || starParticlesEnabled ? '' : cacheKey
      return backgroundCanvas
    }

    // この effect インスタンス内で処理済みの顔画像 (クロスフェードの rAF 再描画で
    // 同一フレームのピクセル処理を繰り返さないためのキャッシュ)。設定変更は effect
    // 再生成でキャッシュごと破棄されるので古い設定の絵が残ることはない。
    let processedImageThisEffect: HTMLImageElement | null = null

    const drawFrame = (portraitImage?: HTMLImageElement) => {
      if (!active) return

      const width = canvasWidth
      const height = canvasHeight
      const now = performance.now()
      canvas.width = width
      canvas.height = height
      portraitLayer.width = width
      portraitLayer.height = height
      foregroundLayer.width = width
      foregroundLayer.height = height

      const context = canvas.getContext('2d')
      const portraitContext = portraitLayer.getContext('2d')
      const foregroundContext = foregroundLayer.getContext('2d')
      if (!context || !portraitContext || !foregroundContext) return

      context.clearRect(0, 0, width, height)
      portraitContext.clearRect(0, 0, width, height)
      foregroundContext.clearRect(0, 0, width, height)
      // デスクトップモードは背景を描かず透明のまま (Electron 窓の透過を活かす)。
      context.drawImage(renderBackgroundLayer(now), 0, 0)
      const speechText = playingRef.current ? session?.speech_text || session?.text || '' : ''
      const speechDuration = Math.max((session?.duration_ms ?? 0) / 1000, 0.1)
      const speechProgress = audioRef.current ? audioRef.current.currentTime / speechDuration : 1
      const captionText = visibleSpeechText(speechText, speechProgress)
      // 新しい発話が始まった瞬間だけ発話カードを弾ませる (かわいい・動きを減らす設定でない時)。
      if (speechText !== speechPopRef.current.text) {
        speechPopRef.current = { text: speechText, at: speechText ? now : Number.NEGATIVE_INFINITY }
      }
      const speechCardScale = cardStyleRef.current === 'cute' && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
        ? cutePopScale(now - speechPopRef.current.at)
        : 1
      // 縦型は画面が狭いのでスピーチカード (字幕) を出さない。文はライブチャットに出る。
      const drawSpeechCard = () => {
        if (!isPortraitCanvas) drawSpeechCaption(foregroundContext, captionText, { speechBackground, speechText: speechTextColor, speechOutline }, speechCardLayout, speechCardScale)
      }
      if (!portraitImage) {
        drawSpeechCard()
        if (gazeMode === 'pointer') drawGazePointer(foregroundContext, gazePointer, now)
        return
      }

      const renderProcessedImage = (source: HTMLImageElement, targetCanvas: HTMLCanvasElement, alignToBottom = false) => {
        const sourceWidth = source.naturalWidth || portraitProcessSize
        const sourceHeight = source.naturalHeight || portraitProcessSize
        // Server bakes real alpha into the PNG (composite_frame_with_alpha,
        // birefnet_matting.py) when both losslessFrames and chromaServerMask
        // are on, so drawImage below already carries correct per-pixel alpha.
        // Such frames are square (same width/height, not the wide packed
        // shape), so `packed` is false and they'd otherwise fall into the
        // white-key branch -- which would then punch a hole through any
        // opaque-but-near-white pixel (e.g. the collar), since it can't tell
        // "already transparent" from "white background". Skip chroma
        // entirely in that case; SAM debug masking below is unaffected.
        const serverAlphaBaked = losslessFramesRef.current && chromaServerMask
        // Server-mask frames arrive packed as [RGB (square, sourceHeight wide) |
        // downsized BiRefNet mask] side by side, so the packed image is wider
        // than it is tall; plain square frames from an older/disabled server
        // fall back to the white key below. This covers both the legacy 2x
        // width pack and the current narrower-mask pack.
        const packed = sourceWidth > sourceHeight
        const frameWidth = packed ? sourceHeight : sourceWidth
        const chromaActive = !serverAlphaBaked && (chromaEnabled || chromaWhiteOnly || packed)
        const targetWidth = portraitProcessSize
        const targetHeight = alignToBottom
          ? Math.max(1, Math.round((sourceHeight / frameWidth) * portraitProcessSize))
          : portraitProcessSize
        targetCanvas.width = targetWidth
        targetCanvas.height = targetHeight
        const targetContext = targetCanvas.getContext('2d', { willReadFrequently: chromaActive })
        if (!targetContext) return null

        targetContext.clearRect(0, 0, targetWidth, targetHeight)
        targetContext.drawImage(source, 0, 0, frameWidth, sourceHeight, 0, 0, targetWidth, targetHeight)

        if (!chromaActive) return targetCanvas

        const frame = targetContext.getImageData(0, 0, targetWidth, targetHeight)
        const data = frame.data

        if (chromaActive) {
          if (packed) {
            // BiRefNet mask packed to the right of the RGB square: render it
            // at the target size and multiply its red channel into alpha
            // (+ white de-fringe).
            const maskCanvas = serverMaskCanvasRef.current ?? document.createElement('canvas')
            serverMaskCanvasRef.current = maskCanvas
            maskCanvas.width = targetWidth
            maskCanvas.height = targetHeight
            const maskContext = maskCanvas.getContext('2d', { willReadFrequently: true })
            if (maskContext) {
              maskContext.clearRect(0, 0, targetWidth, targetHeight)
              // Mask region width in the source image is whatever's left after
              // the RGB square (sourceWidth - frameWidth), not frameWidth --
              // the server downsizes the mask before packing it.
              // Nearest-neighbor here: bilinear upscaling samples across the
              // pack seam and pulls the RGB square's bright right column into
              // the mask's left edge, painting a white line down frame x=0.
              maskContext.imageSmoothingEnabled = false
              maskContext.drawImage(source, frameWidth, 0, sourceWidth - frameWidth, sourceHeight, 0, 0, targetWidth, targetHeight)
              const maskData = maskContext.getImageData(0, 0, targetWidth, targetHeight).data
              applyServerAlphaMask(data, maskData, { defringe: chromaDefringe })
            }
          } else if (chromaWhiteOnly) {
            // Soft white key: anti-aliased ramp below 252 + white-spill de-fringe.
            // `softness` doubles as the ramp band width here.
            applySoftWhiteKey(data, { high: 252, band: chromaSoftness, defringe: chromaDefringe })
          } else {
            const key = hexToRgb(chromaColor)
            const tolerance = Math.max(0, chromaTolerance)
            const softness = Math.max(1, chromaSoftness)

            for (let index = 0; index < data.length; index += 4) {
              const red = data[index] - key.r
              const green = data[index + 1] - key.g
              const blue = data[index + 2] - key.b
              const distance = Math.sqrt(red * red + green * green + blue * blue)

              if (distance <= tolerance) {
                data[index + 3] = 0
              } else if (distance < tolerance + softness) {
                const alpha = (distance - tolerance) / softness
                data[index + 3] = Math.round(data[index + 3] * alpha)
                if (chromaDefringe && alpha > 0 && alpha < 1) {
                  // un-mix the key-color spill on soft-edge pixels
                  // (c = src*a + key*(1-a) -> src = (c - key*(1-a)) / a);
                  // Uint8ClampedArray clamps + rounds on assign
                  const inv = 1 / alpha
                  data[index] = (data[index] - key.r * (1 - alpha)) * inv
                  data[index + 1] = (data[index + 1] - key.g * (1 - alpha)) * inv
                  data[index + 2] = (data[index + 2] - key.b * (1 - alpha)) * inv
                }
              }
            }
          }
        }

        targetContext.putImageData(frame, 0, 0)
        return targetCanvas
      }

      // クロスフェード: 新しい顔フレームが来たらピンポン先を切り替え、直前フレームの
      // 処理結果をもう片方のバッファに残す。フェード時間は実測フレーム間隔の中央値。
      const cf = crossfadeStateRef.current
      if (cf.lastImage !== portraitImage) {
        if (cf.lastImage) cf.index = 1 - cf.index
        cf.lastImage = portraitImage
        cf.fadeStart = now
        const times = faceFrameTimesRef.current
        const gaps: number[] = []
        for (let i = Math.max(1, times.length - 6); i < times.length; i++) gaps.push(times[i] - times[i - 1])
        gaps.sort((a, b) => a - b)
        cf.fadeDuration = gaps.length >= 2 ? Math.min(250, Math.max(40, gaps[Math.floor(gaps.length / 2)])) : 100
      }
      let portraitCanvas = portraitPingPongRef.current[cf.index]
      if (!portraitCanvas) {
        portraitCanvas = document.createElement('canvas')
        portraitPingPongRef.current[cf.index] = portraitCanvas
      }
      let processedPortrait: HTMLCanvasElement | null
      if (processedImageThisEffect === portraitImage) {
        processedPortrait = portraitCanvas
      } else {
        processedPortrait = renderProcessedImage(portraitImage, portraitCanvas)
        if (processedPortrait) processedImageThisEffect = portraitImage
      }
      // 旧フレーム (不透明) の上に新フレームを alpha 0→1 で重ねる。両方とも処理済み
      // キャンバスなので追加コストは drawImage 2回だけ (GPU合成)。
      let portraitForFace: HTMLCanvasElement | null = processedPortrait
      if (faceCrossfade && processedPortrait) {
        const prevProcessed = portraitPingPongRef.current[1 - cf.index]
        const fadeAlpha = Math.min(1, (now - cf.fadeStart) / Math.max(1, cf.fadeDuration))
        if (
          prevProcessed && fadeAlpha < 1
          && prevProcessed.width === processedPortrait.width
          && prevProcessed.height === processedPortrait.height
        ) {
          const blendCanvas = crossfadeBlendCanvasRef.current ?? document.createElement('canvas')
          crossfadeBlendCanvasRef.current = blendCanvas
          if (blendCanvas.width !== processedPortrait.width) blendCanvas.width = processedPortrait.width
          if (blendCanvas.height !== processedPortrait.height) blendCanvas.height = processedPortrait.height
          const blendContext = blendCanvas.getContext('2d')
          if (blendContext) {
            // premultiplied な線形補間。source-over で旧フレームを不透明のまま敷いて
            // 新フレームを globalAlpha で重ねると、新フレームが透明な画素 (A1=0) では
            // 旧アルファがそのまま残り、動いた輪郭が「旧∪新」で二重に太る。しかも
            // フェード完了前に次フレームが来るので常時その状態になる。
            // copy で旧を (1-f) 倍にしてから lighter で新を f 倍加算すれば
            // P=(1-f)P0+fP1 / A=(1-f)A0+fA1 の正しい補間になる。
            blendContext.globalCompositeOperation = 'copy'
            blendContext.globalAlpha = 1 - fadeAlpha
            blendContext.drawImage(prevProcessed, 0, 0)
            blendContext.globalCompositeOperation = 'lighter'
            blendContext.globalAlpha = fadeAlpha
            blendContext.drawImage(processedPortrait, 0, 0)
            blendContext.globalAlpha = 1
            blendContext.globalCompositeOperation = 'source-over'
            portraitForFace = blendCanvas
          }
        }
      }
      if (processedPortrait && portraitForFace) {
        // portraitScale scales the whole avatar (face + body together). At
        // scale 1 this is identical to the previous fixed-size rendering.
        const portraitDrawWidth = (processedPortrait.width || portraitProcessSize) * portraitScale
        const portraitDrawHeight = (processedPortrait.height || portraitProcessSize) * portraitScale
        const drawX = Math.round((width - portraitDrawWidth) / 2 + portraitOffset.x)
        const drawY = Math.round(height * 0.75 - portraitDrawHeight + portraitOffset.y)
        // 左右反転: 顔の中心 (drawX + 幅/2) を軸に portraitContext だけ反転する。
        // 背景 (canvas) と字幕/ポインタ (foregroundLayer) は別キャンバスなので反転しない。
        // キャンバス中心で反転すると位置をずらした時に顔が逆側へ飛ぶので顔中心で折り返す。
        if (mirrorAvatar) {
          const mirrorAxisX = drawX + portraitDrawWidth / 2
          portraitContext.save()
          portraitContext.translate(mirrorAxisX * 2, 0)
          portraitContext.scale(-1, 1)
        }
        // Shared pseudo-head-tracking pan (gentle auto-orbit) for the WebGL face + body
        // so they turn together -- a 3D body under a flat face looks wrong.
        // neural 体 (画像サーバの絵) が 2 秒以内に届いていればそれで描く。無ければ従来の経路 (WebGL / WebP / 静止画)。
        drawPortraitImage(portraitContext, portraitForFace, drawX, drawY, portraitDrawWidth, portraitDrawHeight)
        if (mirrorAvatar) portraitContext.restore()
      }
      drawSpeechCard()
      if (gazeMode === 'pointer') drawGazePointer(foregroundContext, gazePointer, now)
      if (showStarFps) {
        // face FPS = 直近2秒間に「新しい顔フレーム画像のロードが完了した」回数 / 2。
        // starFps (キャンバス再描画ループ) とは別物で、Face-react が実際に何fpsで
        // 顔を届けているか (=カクカクの正体) を示す。
        const faceFps = measureFaceFps()
        foregroundContext.save()
        foregroundContext.font = 'bold 18px monospace'
        foregroundContext.fillStyle = 'rgba(0,0,0,0.55)'
        foregroundContext.fillRect(10, height - 58, 232, 48)
        foregroundContext.fillStyle = '#a3e635'
        foregroundContext.fillText(`canvas ${starFps} FPS`, 16, height - 40)
        foregroundContext.fillStyle = '#fbbf24'
        foregroundContext.fillText(`face   ${faceFps.toFixed(1)} FPS`, 16, height - 16)
        foregroundContext.restore()
      }
    }
    // クロスフェード中はフェード完了まで rAF で再描画を続ける (このキャンバスは
    // 通常フレーム到着毎にしか描かれないため、ここで alpha を進める)。同一フレームの
    // ピクセル処理は processedImageThisEffect キャッシュでスキップされるので、追加
    // コストは合成 drawImage のみ。
    let fadeRaf = 0
    const drawWithFade = (img: HTMLImageElement) => {
      drawFrame(img)
      if (!active || !faceCrossfade) return
      const cf = crossfadeStateRef.current
      if (cf.lastImage === img && performance.now() - cf.fadeStart < cf.fadeDuration) {
        fadeRaf = window.requestAnimationFrame(() => drawWithFade(img))
      }
    }
    image.onload = () => drawWithFade(image)
    image.onerror = () => drawFrame()
    image.src = portraitUrl

    return () => {
      active = false
      if (fadeRaf) window.cancelAnimationFrame(fadeRaf)
    }
  }, [backgroundKind, backgroundSampleColor, backgroundUrl, backgroundVersion, chromaColor, chromaEnabled, chromaServerMask, chromaSoftness, chromaTolerance, chromaWhiteOnly, faceCrossfade, gazeMode, gazePointer, portraitKind, portraitOffset, portraitScale, portraitUrl, session, shouldRenderCanvas, speechCardLayout, starParticlesEnabled, themeColors.canvasBackground, speechBackground, speechTextColor, speechOutline, showStarFps, starFps, mirrorAvatar, chromaDefringe, measureFaceFps])

  // OBS のブラウザソースでは FPS オーバーレイを出せない (配信画面に焼き込まれる)。
  // canvasWindow 側から実測 fps だけサーバーへ送り、GET /debug/client_fps で確認できる
  // ようにする。/perf/stats はサーバーが返せた速度で、実際に描画された fps とは
  // 7-9ms ぶん食い違う (JPEG デコード + canvas 合成 + 到着順が入れ替わったフレームの破棄)。
  useEffect(() => {
    if (!isCanvasWindow) return undefined
    const timer = window.setInterval(() => {
      void fetch('/debug/client_fps', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ face_fps: measureFaceFps(), label: 'canvasWindow' }),
      }).catch(() => undefined)
    }, 2000)
    return () => window.clearInterval(timer)
  }, [isCanvasWindow, measureFaceFps])







  const canvasPoint = useCallback((event: PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return { x: 0, y: 0 }
    const rect = canvas.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvasWidth,
      y: ((event.clientY - rect.top) / rect.height) * canvasHeight,
    }
  }, [])

  const moveGazePointerTo = useCallback((point: GazePointer) => {
    setGazePointer({
      x: Math.round(clampNumber(point.x, 0, canvasWidth)),
      y: Math.round(clampNumber(point.y, 0, canvasHeight)),
    })
  }, [])


  const startPortraitDrag = useCallback((event: PointerEvent<HTMLCanvasElement>) => {
    const point = canvasPoint(event)
    const pointer = gazePointerRef.current
    const pointerDistance = Math.hypot(point.x - pointer.x, point.y - pointer.y)
    if (gazeMode === 'pointer' && pointerDistance <= 58) {
      dragRef.current = { kind: 'gaze', pointerId: event.pointerId }
      moveGazePointerTo(point)
      event.currentTarget.setPointerCapture(event.pointerId)
      return
    }
    dragRef.current = {
      kind: 'portrait',
      pointerId: event.pointerId,
      startX: point.x,
      startY: point.y,
      offsetX: portraitOffset.x,
      offsetY: portraitOffset.y,
    }
    event.currentTarget.setPointerCapture(event.pointerId)
  }, [portraitOffset, canvasPoint, gazeMode, moveGazePointerTo])

  const movePortraitDrag = useCallback((event: PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    const point = canvasPoint(event)
    if (drag.kind === 'gaze') {
      moveGazePointerTo(point)
      return
    }
    const next = {
      x: Math.round(drag.offsetX + point.x - drag.startX),
      y: Math.round(drag.offsetY + point.y - drag.startY),
    }
    setPortraitOffset(next)
  }, [canvasPoint, moveGazePointerTo, setPortraitOffset])

  const endPortraitDrag = useCallback((event: PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current
    if (!drag || drag.pointerId !== event.pointerId) return
    dragRef.current = null
    event.currentTarget.releasePointerCapture(event.pointerId)
  }, [])

  // Mouse wheel over the avatar scales it (main window only). Scroll up = zoom in.
  // Uses a non-passive native listener so preventDefault stops the page scrolling.
  // The scale change is persisted by the existing portrait-transform save effect
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !shouldRenderCanvas || isCanvasWindow) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const factor = event.deltaY < 0 ? 1.06 : 1 / 1.06
      setPortraitScale((scale) => clampNumber(Number((scale * factor).toFixed(3)), 0.25, 2.5))
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })
    return () => canvas.removeEventListener('wheel', onWheel)
  }, [shouldRenderCanvas, isCanvasWindow, setPortraitScale])

  const loadBackground = useCallback((file: File | undefined) => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const nextBackground = { kind: 'image' as BackgroundKind, name: file.name, url: String(reader.result ?? '') }
      setBackgroundKind(nextBackground.kind)
      setBackgroundName(nextBackground.name)
      setBackgroundUrl(nextBackground.url)
      saveStoredBackground(nextBackground)
    }
    reader.readAsDataURL(file)
  }, [])



  const useAiriWaveBackground = useCallback(() => {
    const nextBackground = { kind: 'airi-wave' as BackgroundKind, name: 'Wave', url: '', color: backgroundSampleColor || defaultTopColor }
    backgroundImageRef.current = null
    setBackgroundKind(nextBackground.kind)
    setBackgroundName(nextBackground.name)
    setBackgroundUrl(nextBackground.url)
    setBackgroundSampleColor(nextBackground.color)
    saveStoredBackground(nextBackground)
    setBackgroundVersion((current) => current + 1)
  }, [backgroundSampleColor])

  const changeBackgroundColor = useCallback((color: string) => {
    setBackgroundSampleColor(color)
    if (backgroundKind === 'airi-wave') {
      saveStoredBackground({ kind: 'airi-wave', name: backgroundName || 'Wave', url: '', color })
      setBackgroundVersion((current) => current + 1)
    }
  }, [backgroundKind, backgroundName])

  // サーバーマスク(ハイブリッドアルファ)前提の既定値。汎用色キーを触って白い襟や
  // 肌のハイライトが半透明化したときの復帰用。
  const applyRecommendedChroma = useCallback(() => {
    const recommended: ChromaSettings = {
      ...defaultChromaSettings,
      enabled: true,
      serverMask: true,
      whiteOnly: true,
      defringe: true,
      softness: 6,
    }
    setChromaEnabled(recommended.enabled)
    setChromaServerMask(recommended.serverMask)
    setChromaWhiteOnly(recommended.whiteOnly)
    setChromaDefringe(recommended.defringe)
    setChromaColor(recommended.color)
    setChromaTolerance(recommended.tolerance)
    setChromaSoftness(recommended.softness)
    // 差分 PATCH は「ローカルが既に推奨値」だとサーバ側にドリフトした値を直せない
    // (差分が出ないので何も送らない)。修復ボタンなので chroma は明示的に送る。
    if (isCanvasWindow) return
    void requestJson<FrontendSettings>(frontendStateUrl('/frontend/settings'), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chroma: recommended }),
    }).catch(() => undefined)
  }, [isCanvasWindow])

  const clearBackground = useCallback(() => {
    backgroundImageRef.current = null
    setBackgroundKind('none')
    setBackgroundName('')
    setBackgroundUrl('')
    setBackgroundSampleColor('#ffffff')
    saveStoredBackground({ kind: 'none', name: '', url: '' })
    setBackgroundVersion((current) => current + 1)
  }, [])

  useEffect(() => {
    idleStartRef.current = performance.now()
    window.setTimeout(loadHealth, 0)
    window.setTimeout(loadVisemePresets, 0)
    window.setTimeout(loadDictionary, 0)
    window.setTimeout(loadProhibitedTerms, 0)
    window.setTimeout(loadIdleOverride, 0)
    window.setTimeout(loadPersona, 0)
    const timer = window.setInterval(loadHealth, 5000)
    return () => window.clearInterval(timer)
  }, [loadDictionary, loadHealth, loadIdleOverride, loadPersona, loadProhibitedTerms, loadVisemePresets])

  // 自動配信の最終防衛線 (2026-08-26): 既知の復帰経路 (画像ロード番犬 / health 再点火 /
  // リソースのリトライ) をすべてすり抜けた未知の固着でも、キャンバス窓は無状態なので
  // ページ再読込すれば必ず復帰できる。「バックエンドは生きているのに、可視状態で
  // 顔フレームが 60 秒以上コミットされない」を固着と判定して自己再読込する。
  // 非表示タブは rAF 停止で静止するのが正常なので対象外 (OBS のブラウザソースは
  // 常に visible 扱いなので配信面はカバーされる)。sessionStorage で 3 分の
  // バックオフを掛け、原因が直らない場合も再読込ループにはしない。
  useEffect(() => {
    if (!isCanvasWindow) return undefined
    const timer = window.setInterval(() => {
      if (!backendOnlineRef.current) return
      if (document.visibilityState !== 'visible') return
      const times = faceFrameTimesRef.current
      const lastCommit = times.length > 0 ? times[times.length - 1] : 0
      if (performance.now() - lastCommit < 60_000) return
      const backoffKey = 'canvasAutoReloadAt'
      let previous = 0
      try {
        previous = Number(sessionStorage.getItem(backoffKey) || 0)
      } catch {
        // sessionStorage が使えない環境では毎回リロード可 (バックオフ無しでも 60 秒に1回まで)
      }
      if (Date.now() - previous < 180_000) return
      try {
        sessionStorage.setItem(backoffKey, String(Date.now()))
      } catch {
        // 保存失敗は無視 (バックオフが効かないだけ)
      }
      console.error('[canvas] face frames stalled 60s while backend online -- self-reloading as last resort')
      window.location.reload()
    }, 10_000)
    return () => window.clearInterval(timer)
  }, [isCanvasWindow])

  // 起動直後は Face-react (:7861) が未起動で辞書ロードに失敗するため、成功するまでリトライする。
  useEffect(() => {
    if (dictionaryLoaded) return undefined
    const timer = window.setInterval(() => {
      void loadDictionary()
    }, 5000)
    return () => window.clearInterval(timer)
  }, [dictionaryLoaded, loadDictionary])

  useEffect(() => {
    const timer = window.setInterval(() => {
      setRuntimeSeconds((current) => current + 1)
    }, 1000)
    return () => {
      window.clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    if (!shouldRenderCanvas) return undefined
    let raf = 0
    const tick = () => {
      if (!playingRef.current && backendOnlineRef.current) {
        // フレーム番号での量子化(旧20fps固定)はしない。requestPortrait が直列+
        // 最新のみ保持で自己ペース制御するため、毎tick要求してもサーバの実供給
        // 速度が上限になる。
        const idleTime = (performance.now() - idleStartRef.current) / 1000
        requestPortrait(`/idle/normal/frame.${frameExtension(losslessFramesRef.current)}?t=${idleTime.toFixed(3)}&_=${performance.now()}`)
      }
      raf = window.requestAnimationFrame(tick)
    }
    raf = window.requestAnimationFrame(tick)
    return () => window.cancelAnimationFrame(raf)
  }, [requestPortrait, shouldRenderCanvas])

  useEffect(() => {
    if (!shouldRenderCanvas) return undefined
    // デスクトップモードは背景を描かないので、見えない背景のための 60fps 再描画は起動しない。
    if (backgroundKind !== 'airi-wave' && !starParticlesEnabled) return undefined
    let raf = 0
    let lastFrame = -1
    let fpsFrameCount = 0
    let fpsWindowStart = performance.now()
    const tick = () => {
      const now = performance.now()
      const frame = Math.floor(now / (1000 / starParticlesFps))
      if (frame !== lastFrame) {
        lastFrame = frame
        setBackgroundVersion((current) => current + 1)
        fpsFrameCount++
        const elapsed = now - fpsWindowStart
        if (elapsed >= 1000) {
          setStarFps(Math.round((fpsFrameCount * 1000) / elapsed))
          fpsFrameCount = 0
          fpsWindowStart = now
        }
      }
      raf = window.requestAnimationFrame(tick)
    }
    raf = window.requestAnimationFrame(tick)
    return () => window.cancelAnimationFrame(raf)
  }, [backgroundKind, shouldRenderCanvas, starParticlesEnabled])

  const postCanvasMessage = useCallback((message: CanvasBroadcastMessage) => {
    postCanvasBroadcast(message)
  }, [])

  const publishCanvasSession = useCallback((nextSession: SpeechSession, nextMessages: ChatMessage[]) => {
    postCanvasMessage({ type: 'play-session', session: nextSession, messages: nextMessages })
    if (isCanvasWindow) return
    void requestJson<CanvasSessionState>('/frontend/current-session', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session: nextSession, messages: nextMessages }),
    }).catch(() => undefined)
  }, [isCanvasWindow, postCanvasMessage])

  // ライブチャットに「ユーザーコメントのみ」を先行表示するための pending state。
  // session=null で PUT すると canvasWindow タブはポーリングで messages だけ更新する(playSession は呼ばない)。
  const publishPendingMessages = useCallback((pendingMessages: ChatMessage[]) => {
    postCanvasMessage({ type: 'messages', messages: pendingMessages })
    if (isCanvasWindow) return
    void requestJson<CanvasSessionState>('/frontend/current-session', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session: null, messages: pendingMessages }),
    }).catch(() => undefined)
  }, [isCanvasWindow, postCanvasMessage])

  useEffect(() => {
    gazePointerRef.current = gazePointer
    saveStoredGazePointer(gazePointer)
    if (!isCanvasWindow) postCanvasMessage({ type: 'gaze-pointer', pointer: gazePointer })
  }, [gazePointer, isCanvasWindow, postCanvasMessage])


  const clearPlaybackTimers = useCallback(() => {
    if (audioStartTimerRef.current !== null) {
      window.clearTimeout(audioStartTimerRef.current)
      audioStartTimerRef.current = null
    }
    if (playbackDeadlineTimerRef.current !== null) {
      window.clearTimeout(playbackDeadlineTimerRef.current)
      playbackDeadlineTimerRef.current = null
    }
  }, [])

  // 再生の後始末。**冪等** — audio の ended / 期限タイマー / タブ復帰 の3経路から
  // 呼ばれるので、二重に走っても壊れないこと。
  // stopPlayback (割り込み) とは別物: こちらはストリームを abort しない。
  const finishPlayback = useCallback((reason: string) => {
    if (!playingRef.current) return
    if (reason !== 'audio-ended') console.debug('[playback] finish:', reason)
    clearPlaybackTimers()
    playingRef.current = false
    sessionIdRef.current = null
    playbackDeadlineRef.current = null
    idleStartRef.current = performance.now()
    lastIdleFrameRef.current = -1
    setMode('idle')
  }, [clearPlaybackTimers])

  // 次のセッションへ進むか、終わるか、待つかを決める。判断は純ロジック
  // (lib/playbackLifecycle.nextPlaybackAction) に寄せてある。
  const advanceOrFinish = useCallback((reason: string) => {
    if (!playingRef.current) return
    const action = nextPlaybackAction({
      queueLength: sessionQueueRef.current.length,
      streamInFlight: false,
    })
    if (action === 'wait') return
    if (action === 'next') {
      const nextQueuedSession = sessionQueueRef.current.shift()
      if (nextQueuedSession) {
        publishCanvasSession(nextQueuedSession, messagesRef.current)
        void playSessionRef.current?.(nextQueuedSession)
        return
      }
    }
    finishPlayback(reason)
  }, [finishPlayback, publishCanvasSession])

  useEffect(() => {
    advanceOrFinishRef.current = advanceOrFinish
  }, [advanceOrFinish])

  const playSession = useCallback(async (nextSession: SpeechSession) => {
    setSession(nextSession)
    sessionIdRef.current = nextSession.session_id
    playingRef.current = true
    setMode('playing')

    // 前セッションのタイマーが残っていると、今のセッションを誤って終わらせる
    clearPlaybackTimers()

    const audio = audioRef.current
    if (audio) {
      audio.src = `${nextSession.audio_url}?_=${performance.now()}`
      audio.currentTime = 0
      audio.volume = clampNumber(voiceVolumeRef.current, 0, 100) / 100
    }

    const start = performance.now()

    // --- 音声の開始: rAF の外で行う (2026-08-13) ---
    // 従来は tick の中で audio.play() を呼んでいたため、バックグラウンドタブで
    // rAF が止まると音が鳴らず、ended も期限判定も来ずに固着していた。
    const startAudio = () => {
      if (!playingRef.current || sessionIdRef.current !== nextSession.session_id) return
      const el = audioRef.current
      if (!el) return
      el.currentTime = 0
      void el.play().catch((err: unknown) => {
        // 従来はここで握り潰していた。NotAllowedError・デコード失敗・非対応形式は
        // ended が来ないので、終端させないと無言のまま止まる。
        console.warn('[playback] audio.play rejected:', err)
        finishPlayback('play-rejected')
      })
    }
    const startDelay = audioStartDelayMs(nextSession)
    if (startDelay <= 0) startAudio()
    else audioStartTimerRef.current = window.setTimeout(startAudio, startDelay)

    // --- 終了の保険: 壁時計の期限 ---
    // setTimeout はバックグラウンドで絞られるが止まらない (rAF は止まる)。
    // 通常は audio の ended が先に来るので、これは鳴らなかった時の受け皿。
    const deadline = sessionDeadlineMs(start, nextSession)
    playbackDeadlineRef.current = deadline
    playbackDeadlineTimerRef.current = window.setTimeout(() => {
      playbackDeadlineTimerRef.current = null
      if (sessionIdRef.current !== nextSession.session_id) return
      advanceOrFinishRef.current?.('deadline')
    }, Math.max(deadline - performance.now(), 0))

    // --- 描画: rAF はここだけ担う ---
    let lastFrame = -1
    const playbackFps = Math.max(nextSession.fps || speechFps, 1)
    const tick = () => {
      if (!playingRef.current || sessionIdRef.current !== nextSession.session_id) return
      const t = (performance.now() - start) / 1000
      const frameRequest = speechFrameRequest(t, playbackFps, lastFrame)
      if (frameRequest) {
        lastFrame = frameRequest.slot
        const baseT = nextSession.base_t ?? 0
        requestPortrait(speechSessionFrameUrl({
          sessionId: nextSession.session_id,
          requestTime: frameRequest.requestTime,
          baseT,
          cacheBust: performance.now(),
          frameJpgUrl: nextSession.frame_jpg_url,
          extension: frameExtension(losslessFramesRef.current),
        }))
      }
      window.requestAnimationFrame(tick)
    }
    window.requestAnimationFrame(tick)
  }, [clearPlaybackTimers, finishPlayback, requestPortrait])

  useEffect(() => {
    playSessionRef.current = playSession
  }, [playSession])




  // 無音時の自発発話。brain の /api/idle_speech でテキストを作り、face-react の /chat/speak で声と顔にする。
  const speakIdleSpeech = useCallback(async (): Promise<boolean> => {
    if (modeRef.current === 'playing') return false
    modeRef.current = 'tts'
    setMode('tts')

    try {
      const idleRes = await requestJson<{ text: string; emotion?: { primary?: string | null }; display_emotion?: { primary?: string | null } | null; mode?: string }>('/api/idle_speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'idle' }),
      })
      if (typeof idleRes?.mode === 'string') {
        aptModeRef.current = idleRes.mode
        setAptMode(idleRes.mode)
      }
      if (!autoIdleSpeechEnabledRef.current) {
        console.log('[idle_speech] dropping monologue: AUTO was turned off during generation')
        modeRef.current = 'idle'
        setMode('idle')
        return false
      }
      if (!idleRes?.text) {
        console.warn('[idle_speech] idle_speech returned empty text')
        modeRef.current = 'idle'
        setMode('idle')
        return false
      }
      const session = await requestJson<SpeechSession>('/chat/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(chatSpeakRequestBody({
          text: idleRes.text,
          fps: speechFps,
          nowMs: performance.now(),
          idleStartMs: idleStartRef.current,
          idleEmotionMode: idleOverrideMode,
          emotion: idleRes.display_emotion?.primary ?? idleRes.emotion?.primary ?? 'default',
        })),
      })
      if (broadcastChatQueueLengthRef.current > 0 || !autoIdleSpeechEnabledRef.current) {
        console.log('[idle_speech] dropping monologue: a comment arrived or AUTO was turned off during generation')
        modeRef.current = 'idle'
        setMode('idle')
        return false
      }
      const nextMessages = [
        ...messagesRef.current,
        { role: 'ai' as const, text: idleRes.text, raw: idleRes.text, at: nowTime() },
      ]
      setMessages(nextMessages)
      publishCanvasSession(session, nextMessages)
      if (shouldRenderCanvas) {
        playbackKindRef.current = 'monologue'
        await playSession(session)
      } else {
        modeRef.current = 'idle'
        setMode('idle')
      }
      return true
    } catch (err) {
      console.error('[idle_speech] speak failed:', err)
      setError(err instanceof Error ? err.message : String(err))
      modeRef.current = 'error'
      setMode('error')
      return false
    }
  }, [idleOverrideMode, playSession, publishCanvasSession, shouldRenderCanvas])
  const autoIdleSpeechInFlightRef = useRef(false)
  const idleSpeechThresholdRef = useRef(autoIdleSpeechSilenceSec)

  useEffect(() => {
    idleSpeechThresholdRef.current = nextIdleSpeechThreshold(autoIdleSpeechSilenceSec, Math.random())
  }, [autoIdleSpeechSilenceSec])

  // brain の感情モード (APT) を定期的に取り込み、無音しきい値の倍率に使う。
  useEffect(() => {
    if (isCanvasWindow) return
    if (!autoIdleSpeechEnabled) return
    const fetchAptMode = async () => {
      try {
        const data = await requestJson<{ mode?: string }>('/api/emotion')
        const nextMode = typeof data?.mode === 'string' ? data.mode : null
        aptModeRef.current = nextMode
        setAptMode(nextMode)
      } catch (err) {
        console.warn('[apt_mode] /api/emotion failed:', err)
        aptModeRef.current = null
        setAptMode(null)
      }
    }
    void fetchAptMode()
    const intervalId = window.setInterval(() => { void fetchAptMode() }, 10000)
    return () => window.clearInterval(intervalId)
  }, [autoIdleSpeechEnabled, isCanvasWindow])

  // 無音が続いたら自発発話する (5 秒ごとに判定)。
  useEffect(() => {
    if (isCanvasWindow) return
    if (!autoIdleSpeechEnabled) return
    const intervalId = window.setInterval(() => {
      const fire = shouldFireIdleSpeech({
        enabled: true,
        isCanvasWindow: false,
        mode: modeRef.current,
        queueLength: broadcastChatQueue.length,
        chatProcessing: broadcastChatProcessingRef.current,
        autoSpeechInFlight: autoIdleSpeechInFlightRef.current,
        nowMs: performance.now(),
        idleStartMs: idleStartRef.current,
        thresholdSec: idleSpeechThresholdRef.current,
        aptMode: aptModeRef.current,
      })
      if (!fire) return
      autoIdleSpeechInFlightRef.current = true
      void (async () => {
        try {
          await speakIdleSpeech()
        } catch (err) {
          console.warn('[auto_idle_speech] failed:', err)
        } finally {
          autoIdleSpeechInFlightRef.current = false
          idleSpeechThresholdRef.current = nextIdleSpeechThreshold(autoIdleSpeechSilenceSec, Math.random())
        }
      })()
    }, 5000)
    return () => window.clearInterval(intervalId)
  }, [autoIdleSpeechEnabled, autoIdleSpeechSilenceSec, broadcastChatQueue.length, isCanvasWindow, speakIdleSpeech])

  const fetchLlmBackend = useCallback(async () => {
    try {
      const data = await requestJson<{ current: string; model?: string | null; available: string[] }>('/api/llm_backend')
      if (data && Array.isArray(data.available)) setLlmBackend(data)
    } catch (err) {
      console.warn('[llm_backend] fetch failed:', err)
    }
  }, [])




  useEffect(() => {
    if (isCanvasWindow) return
    // eslint-disable-next-line react-hooks/set-state-in-effect -- intentional: fetch / queue hand-off on state change
    void fetchLlmBackend()
  }, [fetchLlmBackend, isCanvasWindow])

  // LLM バックエンド (+ 任意でモデル) を切り替える (brain 側はメモリ上のみ、再起動で config.yaml に戻る)
  const switchLlmBackend = useCallback(async (backend: string, model?: string) => {
    try {
      const data = await requestJson<{ current: string; model?: string | null; available: string[] }>('/api/llm_backend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(model ? { backend, model } : { backend }),
      })
      if (data && Array.isArray(data.available)) setLlmBackend(data)
    } catch (err) {
      console.warn('[llm_backend] switch failed:', err)
      void fetchLlmBackend()
    }
  }, [fetchLlmBackend])



  // LLM カード: 選択中バックエンドのモデル一覧 + お気に入りを取得
  const fetchLlmModels = useCallback(async (backend: string) => {
    setLlmModelsLoading(true)
    try {
      const data = await requestJson<{ models: string[]; error?: string }>(
        `/api/llm_models?backend=${encodeURIComponent(backend)}`,
      )
      setLlmModels(Array.isArray(data?.models) ? data.models : [])
    } catch (err) {
      console.warn('[llm_models] fetch failed:', err)
      setLlmModels([])
    } finally {
      setLlmModelsLoading(false)
    }
  }, [])


  // バックエンドが変わるたびにそのバックエンドのモデル一覧を取り直す
  useEffect(() => {
    if (isCanvasWindow) return
    if (!llmBackend?.current) return
    // eslint-disable-next-line react-hooks/set-state-in-effect -- intentional: fetch / queue hand-off on state change
    void fetchLlmModels(llmBackend.current)
  }, [llmBackend?.current, isCanvasWindow, fetchLlmModels])

  // コメント / 手入力を brain に渡して返事を作り、face-react で声と顔にして再生する。
  const chatText = useCallback(async (text: string, viewer?: ChatViewer) => {
    const trimmedText = text.trim()
    if (!trimmedText) return
    // /name 以外のスラッシュコマンドは話しかけとして扱わない。
    if (/^[/／]/.test(trimmedText) && !/^[/／]name\s/i.test(trimmedText)) return
    if (modeRef.current === 'playing' && playbackKindRef.current === 'monologue') {
      stopPlaybackRef.current?.()
    }
    const currentMessages = messagesRef.current
    const userMessage: ChatMessage = {
      role: 'user',
      text: trimmedText,
      authorName: viewer?.authorName ?? defaultChatUserName,
      avatarUrl: viewer?.avatarUrl,
      externalId: viewer?.userId,
      at: nowTime(),
    }
    const userMessages = [...currentMessages, userMessage]
    setInput(trimmedText)
    setError('')
    modeRef.current = 'lmstudio'
    setMode('lmstudio')
    setMessages(userMessages)
    publishPendingMessages(userMessages)
    try {
      const requestBody: Record<string, unknown> = {
        ...chatSpeakRequestBody({
          text: trimmedText,
          fps: speechFps,
          nowMs: performance.now(),
          idleStartMs: idleStartRef.current,
          idleEmotionMode: idleOverrideMode,
        }),
        source: 'chat',
        author_name: viewer?.authorName ?? defaultChatUserName,
      }
      if (viewer?.userId) {
        requestBody.platform = 'youtube'
        requestBody.user_id = viewer.userId
      }
      const nextSession = await requestJson<SpeechSession>('/chat/complete_speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody),
      })
      if (!nextSession) {
        setMessages(currentMessages)
        publishPendingMessages(currentMessages)
        modeRef.current = 'idle'
        setMode('idle')
        return
      }
      const aiMessage: ChatMessage = {
        role: 'ai',
        text: nextSession.llm_raw_reply || nextSession.llm_reply || nextSession.speech_text || nextSession.text,
        raw: nextSession.llm_raw_reply || nextSession.llm_reply,
        at: nowTime(),
      }
      const nextMessages = [...userMessages, aiMessage]
      setMessages(nextMessages)
      publishCanvasSession(nextSession, nextMessages)
      if (shouldRenderCanvas) {
        playbackKindRef.current = 'chat'
        await playSession(nextSession)
      } else {
        modeRef.current = 'idle'
        setMode('idle')
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      modeRef.current = 'error'
      setMode('error')
    }
  }, [idleOverrideMode, playSession, publishCanvasSession, publishPendingMessages, shouldRenderCanvas])

  const stopMicMonitor = useCallback(() => {
    if (speechLevelFrameRef.current !== null) {
      window.cancelAnimationFrame(speechLevelFrameRef.current)
      speechLevelFrameRef.current = null
    }
    speechMediaStreamRef.current?.getTracks().forEach((track) => track.stop())
    speechMediaStreamRef.current = null
    void speechAudioContextRef.current?.close().catch(() => undefined)
    speechAudioContextRef.current = null
    setMicLevel(0)
  }, [])

  useEffect(() => () => {
    speechRecognitionRef.current?.abort()
    stopMicMonitor()
  }, [stopMicMonitor])

  const startMicMonitor = useCallback(async (onLevel?: (level: number) => void) => {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone access is not available in this browser.')
    }

    stopMicMonitor()
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    const audioContext = new AudioContext()
    const source = audioContext.createMediaStreamSource(stream)
    const analyser = audioContext.createAnalyser()
    const samples = new Uint8Array(analyser.fftSize)

    analyser.fftSize = 1024
    source.connect(analyser)
    speechMediaStreamRef.current = stream
    speechAudioContextRef.current = audioContext

    const updateLevel = () => {
      analyser.getByteTimeDomainData(samples)
      let sum = 0
      for (let index = 0; index < samples.length; index += 1) {
        const centered = samples[index] - 128
        sum += centered * centered
      }
      const rms = Math.sqrt(sum / samples.length)
      const level = Math.min(1, rms / 32)
      setMicLevel(level)
      onLevel?.(level)
      speechLevelFrameRef.current = window.requestAnimationFrame(updateLevel)
    }
    updateLevel()
  }, [stopMicMonitor])

  const startSpeechToText = useCallback(async () => {
    if (!speechRecognitionSupported) {
      setSpeechStatus('Speech recognition is not supported in this browser. Use Chrome or Edge on PC.')
      return
    }
    if (speechListening) return

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SpeechRecognition) return

    try {
      setSpeechStatus('Requesting microphone permission...')
      await startMicMonitor()
    } catch (err) {
      setSpeechStatus(err instanceof Error ? `Microphone error: ${err.message}` : `Microphone error: ${String(err)}`)
      setSpeechListening(false)
      return
    }

    speechRecognitionRef.current?.abort()
    const recognition = new SpeechRecognition()
    speechRecognitionRef.current = recognition
    let finalTranscript = ''
    let latestInterim = ''

    recognition.lang = 'ja-JP'
    recognition.continuous = false
    recognition.interimResults = true
    recognition.maxAlternatives = 1
    recognition.onstart = () => {
      setSpeechListening(true)
      setSpeechStatus('Listening... speak after the mic meter moves.')
    }
    recognition.onresult = (event) => {
      latestInterim = ''
      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        const result = event.results[index]
        const transcript = result[0]?.transcript ?? ''
        if (result.isFinal) {
          finalTranscript += transcript
        } else {
          latestInterim += transcript
        }
      }

      const displayText = (finalTranscript || latestInterim).trim()
      if (displayText) {
        setSpeechStatus(resultStatusText(finalTranscript, latestInterim))
      }
    }
    recognition.onerror = (event) => {
      const message = event.message ? `: ${event.message}` : ''
      setSpeechStatus(`Speech recognition error: ${event.error}${message}`)
      setSpeechListening(false)
      stopMicMonitor()
    }
    recognition.onend = () => {
      const recognizedText = (finalTranscript || latestInterim).trim()
      if (recognizedText) {
        setInput(recognizedText)
        setSpeechStatus(`Recognized: ${recognizedText}`)
      } else {
        setSpeechStatus('No speech detected. Check that the mic meter moves while speaking.')
      }
      setSpeechListening(false)
      speechRecognitionRef.current = null
      stopMicMonitor()
    }

    try {
      recognition.start()
    } catch (err) {
      setSpeechListening(false)
      setSpeechStatus(err instanceof Error ? err.message : String(err))
      speechRecognitionRef.current = null
      stopMicMonitor()
    }
  }, [speechListening, speechRecognitionSupported, startMicMonitor, stopMicMonitor])


  const speak = useCallback(async () => {
    const text = input.trim()
    if (!text) return
    const userMessage: ChatMessage = { role: 'user', text, at: nowTime() }
    setError('')
    setMode('tts')
    try {
      const nextSession = await requestJson<SpeechSession>('/chat/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(chatSpeakRequestBody({
          text,
          fps: speechFps,
          nowMs: performance.now(),
          idleStartMs: idleStartRef.current,
          idleEmotionMode: idleOverrideMode,
        })),
      })
      const nextMessages = [...messages, userMessage]
      setMessages(nextMessages)
      publishCanvasSession(nextSession, nextMessages)
      if (shouldRenderCanvas) {
        await playSession(nextSession)
      } else {
        setMode('idle')
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setMode('error')
    }
  }, [idleOverrideMode, input, messages, playSession, publishCanvasSession, shouldRenderCanvas])

  const stopPlayback = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current.currentTime = 0
    }
    clearPlaybackTimers()
    playingRef.current = false
    sessionIdRef.current = null
    playbackDeadlineRef.current = null
    sessionQueueRef.current = []
    playbackKindRef.current = null
    // STREAM 発話中なら fetch を中断し、受信ループ (consumeNdjson) を止める。
    idleStartRef.current = performance.now()
    lastIdleFrameRef.current = -1
    setMode('idle')
    if (!isCanvasWindow) {
      postCanvasMessage({ type: 'stop' })
      void requestJson<CanvasSessionState>('/frontend/current-session', {
        method: 'DELETE',
      }).catch(() => undefined)
    }
  }, [clearPlaybackTimers, isCanvasWindow, postCanvasMessage])

  // audio 要素の onEnded 用ハンドラ。**再生終了の主経路** (2026-08-13)。
  //
  // 従来はキューが空のときだけ stopPlayback を呼び、次文への連結は playSession の
  // rAF tick に任せていた。バックグラウンドタブでは rAF が止まるため、連結も終了も
  // 起きずに固着していた。今は3経路 (ended / 期限 / タブ復帰) すべてが
  // advanceOrFinish を通り、次文があればここから直接開始する。
  //
  // stopPlayback は呼ばない。あれは割り込み用でストリームを abort するため、
  // 1文目の音声が2文目の到着より先に終わった時に発話全体を殺してしまう
  // (advanceOrFinish はストリーム受信中なら 'wait' を返してこれを避ける)。
  const handleAudioEnded = useCallback(() => {
    advanceOrFinish('audio-ended')
  }, [advanceOrFinish])

  // 音声側の異常 (取得失敗・デコード失敗など)。ended が来ないので終端させる。
  const handleAudioError = useCallback(() => {
    const el = audioRef.current
    console.warn('[playback] audio error:', el?.error?.code, el?.error?.message)
    finishPlayback('audio-error')
  }, [finishPlayback])

  // タブ復帰時の取りこぼし回収。バックグラウンドではタイマーが大きく絞られるので、
  // 期限を過ぎたまま戻ってくることがある (rAF と違い止まりはしないが遅れる)。
  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState !== 'visible') return
      if (!playingRef.current) return
      const deadline = playbackDeadlineRef.current
      if (deadline !== null && performance.now() >= deadline) {
        advanceOrFinish('visibility-restored')
      }
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
  }, [advanceOrFinish])

  // chatText より前方で定義されているため、chatText 側は stopPlaybackRef 経由で呼び出す。
  useEffect(() => {
    stopPlaybackRef.current = stopPlayback
  }, [stopPlayback])

  // BroadcastChannel とサーバー監視の両方から呼ぶので関数に切り出してある。
  // (別オリジンで操作タブを開くと BroadcastChannel は届かない -- 下のポーリング参照)
  const applyFrontendSettings = useCallback((raw: Parameters<typeof normalizeFrontendSettings>[0]) => {
    const normalized = normalizeFrontendSettings(raw)
    frontendSettingsRef.current = normalized
    // backgroundImageRef はここで破棄しない。kind/url が変わればロード effect が
    // 再ロードして置き換える。同一値のまま null にすると effect が発火せず ref が
    // 復元されないまま背景だけ消える (applySharedSettings 側と同じ理由。設定を
    // 保存するたびに BroadcastChannel 経由でここへ来ていたため実害が出ていた)。
    setBackgroundKind(normalized.background.kind)
    setBackgroundName(normalized.background.name)
    setBackgroundUrl(normalized.background.url)
    setBackgroundSampleColor(normalized.background.color || defaultTopColor)
    setMoodText(normalized.moodText)
    setTopicText(normalized.topicText)
    setStarParticlesEnabled(normalized.starParticlesEnabled)
    setGazeMode(normalized.gazeMode)
    setGazePointer(normalized.gazePointer)
    setGazeRoll(normalized.gazeRoll)
    setLiveChatLayout(normalized.liveChatLayout)
    setSpeechCardLayout(normalized.speechCardLayout)
    setCommentCardLayout(normalized.commentCardLayout)
    setThemeColors(normalized.themeColors)
    setChromaEnabled(normalized.chroma.enabled)
    setChromaWhiteOnly(normalized.chroma.whiteOnly)
    setChromaServerMask(normalized.chroma.serverMask)
    setChromaColor(normalized.chroma.color)
    setChromaTolerance(normalized.chroma.tolerance)
    setChromaSoftness(normalized.chroma.softness)
    setChromaDefringe(normalized.chroma.defringe)
    setFaceCrossfade(normalized.faceCrossfade)
    setVoiceVolume(normalized.voiceVolume)
    setLosslessFrames(normalized.losslessFrames)
    setMirrorAvatar(normalized.mirrorAvatar)
    setCardStyle(normalized.cardStyle)
    setAutoIdleSpeechEnabled(normalized.autoIdleSpeech.enabled)
    setAutoIdleSpeechSilenceSec(normalized.autoIdleSpeech.silenceSec)
    setBackgroundVersion((version) => version + 1)
  }, [setMoodText, setTopicText])

  const applyPortraitTransform = useCallback((raw: Parameters<typeof normalizePortraitTransform>[0]) => {
    const normalized = normalizePortraitTransform(raw)
    portraitTransformRef.current = normalized
    setPortraitOffset(normalized.offset)
    setPortraitScale(normalized.scale)
  }, [])

  useEffect(() => {
    if (!isCanvasWindow || typeof BroadcastChannel === 'undefined') return undefined
    const channel = new BroadcastChannel(canvasBroadcastChannelName)
    channel.onmessage = (event: MessageEvent<CanvasBroadcastMessage>) => {
      const message = event.data
      if (message.type === 'messages') {
        setMessages(message.messages)
        return
      }
      if (message.type === 'play-session') {
        setMessages(message.messages)
        void playSession(message.session)
        return
      }
      if (message.type === 'gaze-pointer') {
        setGazePointer(message.pointer)
        return
      }
      if (message.type === 'settings') {
        applyFrontendSettings(message.settings)
        return
      }
      if (message.type === 'portrait-transform') {
        applyPortraitTransform(message.transform)
        return
      }
      if (message.type === 'stop') {
        stopPlayback()
      }
    }
    return () => channel.close()
  }, [isCanvasWindow, playSession, stopPlayback, applyFrontendSettings, applyPortraitTransform])


  useEffect(() => {
    if (!isCanvasWindow) return undefined
    let active = true
    const loadCurrentSession = async () => {
      try {
        const payload = await requestJson<CanvasSessionState>('/frontend/current-session')
        if (!active) return
        if (payload.version <= canvasSessionVersionRef.current) return
        // session=null は「ユーザーコメントを brain に送信中の中間状態」または
        // 「再生終了後の DELETE 状態」のどちらか。後者は messages=[] で来るため、
        // 空配列の場合はライブチャット履歴を保持するため何もしない。pending state は必ず messages.length>0。
        if (!payload.session) {
          canvasSessionVersionRef.current = payload.version
          if (Array.isArray(payload.messages) && payload.messages.length > 0) {
            setMessages(payload.messages)
          }
          return
        }
        const ageMs = Date.now() - payload.updatedAt
        const sessionDurationMs = Math.max(payload.session.duration_ms || 0, 0)
        if (sessionDurationMs > 0 && ageMs > sessionDurationMs + 5000) {
          canvasSessionVersionRef.current = payload.version
          return
        }
        canvasSessionVersionRef.current = payload.version
        setMessages(payload.messages)
        if (sessionIdRef.current !== payload.session.session_id) {
          void playSession(payload.session)
        }
      } catch {
        // BroadcastChannel usually covers normal browsers; polling is a fallback for OBS Browser Source.
      }
    }

    void loadCurrentSession()
    const timer = window.setInterval(loadCurrentSession, 500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [isCanvasWindow, playSession])

  useEffect(() => {
    let active = true

    const loadBroadcastComment = async () => {
      try {
        const payload = await requestJson<BroadcastLatestCommentPayload>(`/broadcast/latest-comment?_=${Date.now()}`)
        if (!active || !payload.comment) return
        const firstPoll = seenBroadcastCommentsRef.current === null
        const { fresh, seen } = unseenBroadcastComments(payload.comment, seenBroadcastCommentsRef.current)
        seenBroadcastCommentsRef.current = seen
        for (const comment of fresh) {
          const messageText = (comment.message || '').trim()
          const commentId = broadcastCommentKey(comment)

          const nextMessage: ChatMessage = {
            role: 'user',
            text: messageText,
            authorName: comment.author_name || 'viewer',
            avatarUrl: comment.author_image_url || undefined,
            externalId: commentId,
            at: timeFromIso(comment.received_at),
          }

          setBroadcastMessages((current) => {
            if (current.some((message) => message.externalId === commentId)) return current
            return [...current, nextMessage].slice(-12)
          })
          // 開いた時に残っていたコメントはカードに出すだけ。返事すると、縦横の切り替えや再読込のたびに同じコメントへ返事し直す。
          if (!isCanvasWindow && !firstPoll) {
            console.log('[broadcast-chat] enqueue:', messageText)
            setBroadcastChatQueue((queue) => enqueueBroadcastComment(queue, {
              text: messageText,
              userId: comment.author_channel_id,
              authorName: comment.author_name,
              avatarUrl: comment.author_image_url || undefined,
              priority: isPriorityComment(messageText, character.callNames),
            }))
          }
        }
      } catch {
        // The broadcast reader may not be running yet.
      }
    }

    void loadBroadcastComment()
    const timer = window.setInterval(loadBroadcastComment, 1000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [isCanvasWindow, character.callNames])

  useEffect(() => {
    if (isCanvasWindow) return
    if (broadcastChatProcessingRef.current) return
    // 独り言(monologue)再生中にコメントが来たら、chat/song の再生は守ったまま
    // 独り言だけを止めて即座にコメント処理へ進む。stopPlayback が mode='idle' にするので
    // この effect が再実行され、以降の既存ロジック(mode==='idle' ガード)がそのまま走る。
    if (shouldInterruptPlayback({
      queueLength: broadcastChatQueue.length,
      mode,
      playbackKind: playbackKindRef.current,
      chatProcessing: broadcastChatProcessingRef.current,
      // BroadcastChatItem に source フィールドが無いため常に null 固定。CONDUCTOR OFF の
      // フロント単体キューには STT アイテムが流れないため実挙動は不変 (gates.py とのパリティ目的)。
    })) {
      console.log('[broadcast-chat] interrupting monologue playback for pending comment')
      stopPlayback()
      return
    }
    if (mode !== 'idle' && mode !== 'error') return
    if (broadcastChatQueue.length === 0) return

    const next = broadcastChatQueue[0]
    console.log('[broadcast-chat] processing queue head:', next.text, 'queue length:', broadcastChatQueue.length, 'mode:', mode)
    // eslint-disable-next-line react-hooks/set-state-in-effect -- intentional: fetch / queue hand-off on state change
    setBroadcastChatQueue((queue) => queue.slice(1))
    broadcastChatProcessingRef.current = true
    void chatText(next.text, next.userId ? { userId: next.userId, authorName: next.authorName, avatarUrl: next.avatarUrl } : undefined)
      .catch((err) => {
        console.warn('[broadcast-chat] chatText failed:', err)
      })
      .finally(() => {
        broadcastChatProcessingRef.current = false
      })
  }, [mode, broadcastChatQueue, chatText, isCanvasWindow, stopPlayback])

  const resetColors = (keys: Array<keyof ThemeColors>) => {
    setThemeColors((colors) => ({ ...colors, ...Object.fromEntries(keys.map((key) => [key, defaultThemeColors[key]])) }))
  }

  const updateThemeColor = useCallback((key: ThemeColorKey, value: string) => {
    setThemeColors((colors) => ({ ...colors, [key]: value }))
  }, [])





  const updateLiveChatLayout = useCallback((key: keyof LiveChatLayout, value: number) => {
    const nextValue = Math.round(Number.isFinite(value) ? value : defaultLiveChatLayout[key])
    setLiveChatLayout((layout) => normalizeLiveChatLayout({ ...layout, [key]: nextValue }))
  }, [])




  // Chat ボタン (操作パネルの手入力の唯一の送信経路)。/game だけはここで処理し、chatText へは渡さない。
  const chat = useCallback(async () => {
    await chatText(input)
  }, [chatText, input])



  const updateCommentCardLayout = useCallback((key: keyof CommentCardLayout, value: number) => {
    const fallback = defaultCommentCardLayout[key]
    const nextValue = key === 'alpha'
      ? (Number.isFinite(value) ? value : fallback)
      : Math.round(Number.isFinite(value) ? value : fallback)
    setCommentCardLayout((layout) => normalizeCommentCardLayout({ ...layout, [key]: nextValue }))
  }, [])

  const updateSpeechCardLayout = useCallback((key: keyof SpeechCardLayout, value: number) => {
    const fallback = defaultSpeechCardLayout[key]
    const nextValue = key === 'alpha'
      ? (Number.isFinite(value) ? value : fallback)
      : Math.round(Number.isFinite(value) ? value : fallback)
    setSpeechCardLayout((layout) => normalizeSpeechCardLayout({ ...layout, [key]: nextValue }))
  }, [])

  const enableBroadcastMode = useCallback(() => {
    setError('')
    setControlOnlyMode(true)
  }, [])

  // 縦型のライブチャットは最新の 2 件だけ (長い文は portraitChatFontSize で文字を小さくして収める)。横型は全件。
  const visibleMessages = isPortraitCanvas ? messages.slice(-2) : messages
  const visibleBroadcastMessages = broadcastMessages.slice(-6)
  const currentTime = nowClockTime()
  const currentDate = nowDateLabel()

  const renderColorFields = (fields: typeof themeColorFields) => fields.map((field) => (
    <label className="fieldRow themeColorField" key={field.key}>
      <span>{field.label}</span>
      <input
        type="color"
        value={themeColors[field.key]}
        onChange={(event) => updateThemeColor(field.key, event.target.value)}
      />
      <strong>{themeColors[field.key]}</strong>
    </label>
  ))

  // Settings panels stay mounted (preserves audio playback, drafts, polling);
  // non-active tabs are hidden via CSS rather than unmounted.
  const tabHidden = (tab: SettingsTab) => (activeSettingsTab === tab ? '' : ' tabHidden')

  // Drag the handle to resize the settings pane. The pane is on the right, so its
  // width is the distance from the cursor to the right edge of the window.
  const startPaneResize = (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    let lastWidth = settingsPaneWidth
    const onMove = (move: globalThis.PointerEvent) => {
      const max = Math.min(maxSettingsPaneWidth, window.innerWidth - 160)
      lastWidth = clampNumber(window.innerWidth - move.clientX, minSettingsPaneWidth, max)
      setSettingsPaneWidth(lastWidth)
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      document.body.style.userSelect = ''
      saveStoredSettingsPaneWidth(lastWidth)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    document.body.style.userSelect = 'none'
  }

  return (
    <main
      className={`appShell ${settingsOpen && !isCanvasWindow ? 'settingsOpen' : ''}${isCanvasWindow ? ' canvasWindow' : ''}${isCanvasWindow && isPortraitCanvas ? ' portraitCanvas' : ''}${cardStyle === 'cute' ? ' cardStyleCute' : ''}`}
      style={settingsOpen && !isCanvasWindow ? { gridTemplateColumns: `minmax(0, 1fr) ${settingsPaneWidth}px` } : undefined}
    >
      {isCanvasWindow && <audio ref={audioRef} className="hiddenAudio" muted={isLocalAudioMuted} onEnded={handleAudioEnded} onError={handleAudioError} />}
      {settingsOpen && !isCanvasWindow && (
        <div
          className="paneResizeHandle"
          style={{ right: settingsPaneWidth }}
          onPointerDown={startPaneResize}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize settings panel"
          title="ドラッグで設定パネルの幅を変更"
        />
      )}
      <section className="stagePane" style={{ '--background-sample-color': backgroundSampleColor } as CSSProperties}>
        <div className="portraitFrame" style={{ '--canvas-w': `${canvasWidth}px`, '--canvas-h': `${canvasHeight}px` } as CSSProperties}>
          <div className={`canvasStage${!shouldRenderCanvas ? ' isControlOnly' : ''}${isPortraitCanvas ? ' cardsFront' : ''}`} style={canvasThemeStyle}>
            {!shouldRenderCanvas && (
              <div className="controlOnlyNotice">
                <strong>Broadcast Mode Active</strong>
                <span>Preview rendering is paused. Use OBS Browser Source: http://127.0.0.1:5173/?canvasWindow=1</span>
              </div>
            )}
            {shouldRenderCanvas && (
              <canvas
                ref={canvasRef}
                className="stageCanvas"
                aria-label="Live portrait"
                onPointerDown={startPortraitDrag}
                onPointerMove={movePortraitDrag}
                onPointerUp={endPortraitDrag}
                onPointerCancel={endPortraitDrag}
              />
            )}
            {shouldRenderCanvas && (
              <canvas
                ref={portraitLayerRef}
                className="portraitLayerCanvas"
                aria-hidden="true"
              />
            )}
            {shouldRenderCanvas && (
              <canvas
                ref={foregroundLayerRef}
                className="foregroundLayerCanvas"
                aria-hidden="true"
              />
            )}
            {['tl', 'tr', 'bl', 'br'].map((corner) => (
              <svg className={`cornerFrame ${corner}`} viewBox="0 0 60 60" fill="none" strokeWidth="2" key={corner} aria-hidden="true">
                <defs>
                  <linearGradient id={`cornerGradient-${corner}`} x1="0" y1="0" x2="60" y2="60">
                    <stop offset="0%" stopColor="#7c3aed" />
                    <stop offset="100%" stopColor="#f472b6" />
                  </linearGradient>
                </defs>
                <path d="M2 40L2 8A6 6 0 018 2L40 2" stroke={`url(#cornerGradient-${corner})`} />
                <circle cx="8" cy="8" r="2" fill={corner === 'tl' ? '#7c3aed' : corner === 'tr' ? '#f472b6' : corner === 'bl' ? '#22d3ee' : '#818cf8'} />
              </svg>
            ))}
            <div className="streamTopBar" aria-hidden="true">
              <div className="streamLogoArea">
                <div className="streamLogoIcon">{Array.from(character.name)[0]}</div>
                <div className="streamLogoText">
                  <span className="streamName">{character.name}</span>
                  <span className="streamSub">AITuber</span>
                </div>
              </div>
              <div className="streamPills">
                <div className="streamPill live"><span className="dot" />LIVE</div>
                <div className="streamPill viewers">{currentDate}</div>
                <div className="streamPill time">時間 {currentTime}</div>
              </div>
            </div>
            <section className={`conversationOverlay`} style={liveChatOverlayStyle} aria-label="Conversation">
              <div className="overlayHeader">
                <MessageSquare size={16} />
                <span>{labels.liveChat}</span>
              </div>
              <div className="messageList">
                {messages.length === 0 && <p className="empty">{labels.noMessages}</p>}
                {visibleMessages.map((message, index) => (
                  <article className={`message ${message.role}`} key={`${message.at}-${index}`}>
                    <header>
                      <span className="messageAvatar">
                        {message.role === 'user'
                          ? (message.avatarUrl
                              ? <img src={message.avatarUrl} alt="" referrerPolicy="no-referrer" loading="lazy" />
                              : 'U')
                          : Array.from(character.name)[0]}
                      </span>
                      <span>{message.role === 'user' ? message.authorName || labels.user : character.name}</span>
                      <time>{message.at}</time>
                    </header>
                    <p style={isPortraitCanvas ? { fontSize: `${portraitChatFontSize(message.text, liveChatLayout.width)}px` } : undefined}>{message.text}</p>
                  </article>
                ))}
              </div>
            </section>
            <div className="streamRightDeck" style={commentDeckStyle}>
              <section className="broadcastCommentCard" aria-label="Viewer comments">
                <div className="broadcastCommentHeader">
                  <MessageSquare size={15} />
                  <span>{labels.comment}</span>
                </div>
                <div className="broadcastCommentList">
                  {visibleBroadcastMessages.length === 0 && <p className="broadcastCommentEmpty">{labels.noComments}</p>}
                  {visibleBroadcastMessages.map((message) => (
                    <article className="broadcastCommentItem" key={message.externalId || `${message.at}-${message.text}`}>
                      <p>
                        {message.avatarUrl && (
                          <img
                            className="broadcastCommentAvatar"
                            src={message.avatarUrl}
                            alt=""
                            referrerPolicy="no-referrer"
                            loading="lazy"
                          />
                        )}
                        <span className="broadcastCommentAuthor">{message.authorName || 'viewer'}:</span>
                        {' '}
                        {message.text}
                      </p>
                    </article>
                  ))}
                </div>
              </section>
            </div>
            <div className="streamStatusDeck" aria-hidden="true">
                <div className="streamStatus mood">
                  <div className="statusIcon">♪</div>
                  <div>
                    <span>{labels.mood}</span>
                    <strong>{moodText}</strong>
                  </div>
                </div>
                <div className="streamStatus topic">
                  <div className="statusIcon">☆</div>
                  <div>
                    <span>{labels.topic}</span>
                    <strong>{topicText}</strong>
                  </div>
                </div>
                <div className="streamStatus ai">
                  <div className="statusIcon">❤</div>
                  <div>
                    <span>{labels.aiStatus(character.name)}</span>
                    <strong>{aiStatusLabel}</strong>
                  </div>
                </div>
              </div>
            <div className={`audioBars${isSpeakingStatus ? ' isActive' : ''}`} aria-hidden="true">
              {Array.from({ length: 24 }, (_, index) => (
                <span key={index} style={{ '--bar-height': `${14 + (index % 6) * 6}px`, '--bar-delay': `${index * 0.06}s` } as CSSProperties} />
              ))}
            </div>
            <div className="canvasUtilityButtons">
              <button
                type="button"
                className="settingsButton canvasSettingsButton"
                onClick={isCanvasWindow ? undefined : () => setSettingsOpen((current) => !current)}
                aria-label={settingsOpen ? 'Close settings' : 'Open settings'}
                aria-expanded={!isCanvasWindow && settingsOpen}
                aria-controls="settings-pane"
                title={isCanvasWindow ? 'Settings display only' : undefined}
              >
                <Settings size={22} />
              </button>
            </div>
          </div>
        </div>
      </section>

      {!isCanvasWindow && (
      <section className={`controlPane${settingsOpen ? '' : ' isClosed'}`} id="settings-pane" aria-hidden={!settingsOpen}>
        <nav className="settingsTabBar" aria-label="Settings sections">
          {settingsTabItems.map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              className={`settingsTab${activeSettingsTab === id ? ' isActive' : ''}`}
              onClick={() => setActiveSettingsTab(id)}
              aria-pressed={activeSettingsTab === id}
            >
              <Icon size={16} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className={`panel statusPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <Server size={18} />
            Backend
          </div>
          <div className="statusGrid">
            <span>Face-react</span>
            <strong>{health?.ok ? 'Online' : 'Checking'}</strong>
            <span>Device</span>
            <strong>{health?.cuda_device_name || health?.device || '-'}</strong>
            <span>Crop</span>
            <strong>{health?.crop_factor ?? '-'}</strong>
            <span>Updated</span>
            <strong>{lastRefresh || '-'}</strong>
          </div>
          <button type="button" className="iconButton" onClick={loadHealth}>
            <RefreshCw size={16} />
            Refresh
          </button>
          <button type="button" className="iconButton" onClick={enableBroadcastMode}>
            <Play size={16} />
            Broadcast Mode
          </button>
          {controlOnlyMode && (
            <button type="button" className="iconButton" onClick={() => setControlOnlyMode(false)}>
              <Play size={16} />
              Resume Preview
            </button>
          )}
          <div className="broadcastSourceUrl">
            OBS Source URL: http://127.0.0.1:5173/?canvasWindow=1
          </div>
        </div>

        <div className={`panel audioPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <Volume2 size={18} />
            Audio Player
          </div>
          <label className="fieldRow">
            <span>声の大きさ</span>
            <input type="range" min="0" max="100" step="5" value={voiceVolume}
              onChange={(event) => setVoiceVolume(Number(event.target.value))} />
            <strong>{voiceVolume}%</strong>
          </label>
          <audio ref={audioRef} controls muted={isLocalAudioMuted} onEnded={handleAudioEnded} onError={handleAudioError} />
        </div>

        <div className={`panel speechTopicsPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <MessageSquare size={18} />
            Speech &amp; Topics
          </div>
          <label className="fieldRow debugTextField">
            <span>MOOD</span>
            <input type="text" value={moodText} onChange={(event) => setMoodText(event.target.value)} />
          </label>
          <label className="fieldRow debugTextField">
            <span>TOPIC</span>
            <input type="text" value={topicText} onChange={(event) => setTopicText(event.target.value)} />
          </label>
          <div className="fieldRow debugTextField" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <label className="toggleRow" style={{ margin: 0, flex: '0 0 auto', gridTemplateColumns: 'auto auto' }}>
              <input
                type="checkbox"
                checked={autoIdleSpeechEnabled}
                onChange={(event) => {
                  autoIdleSpeechEditedAtRef.current = performance.now()
                  setAutoIdleSpeechEnabled(event.target.checked)
                }}
              />
              AUTO 独り言
            </label>
            {autoIdleSpeechEnabled && (
              <span style={{ opacity: 0.65, fontSize: 11 }}>
                {aptMode
                  ? `${aptMode} ×${aptThresholdScale(aptMode) === Number.POSITIVE_INFINITY ? '∞(沈黙)' : aptThresholdScale(aptMode)}`
                  : 'mode: ?'}
              </span>
            )}
            {autoIdleSpeechEnabled && (
              <label className="toggleRow" style={{ margin: 0, flex: '0 0 auto', gridTemplateColumns: 'auto auto' }}>
                無音しきい値(秒)
                <input
                  type="number"
                  min={15}
                  max={300}
                  step={5}
                  value={autoIdleSpeechSilenceSec}
                  onChange={(event) => {
                    const next = Number(event.target.value)
                    if (!Number.isFinite(next)) return
                    autoIdleSpeechEditedAtRef.current = performance.now()
                    setAutoIdleSpeechSilenceSec(clampNumber(next, 15, 300))
                  }}
                  style={{ width: 64 }}
                />
              </label>
            )}
          </div>
        </div>

        <div className={`panel llmPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <Bot size={18} />
            チャットLLM
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12, flexWrap: 'wrap' }}>
            <select
              value={llmBackend?.current ?? ''}
              disabled={!llmBackend}
              onChange={(event) => { void switchLlmBackend(event.target.value) }}
              style={{ flex: '0 0 auto' }}
            >
              {!llmBackend && <option value="">(接続待ち)</option>}
              {llmBackend && !llmBackend.available.includes(llmBackend.current) && (
                <option value={llmBackend.current}>{llmBackend.current}</option>
              )}
              {(llmBackend?.available ?? []).map((b) => (
                <option key={b} value={b}>{LLM_BACKEND_LABELS[b] ?? b}</option>
              ))}
            </select>
            <select
              value={llmBackend?.model ?? ''}
              disabled={!llmBackend || llmModelsLoading}
              onChange={(event) => {
                if (llmBackend?.current && event.target.value) {
                  void switchLlmBackend(llmBackend.current, event.target.value)
                }
              }}
              style={{ flex: '1 1 auto', minWidth: 0 }}
            >
              {llmModelsLoading && <option value="">読み込み中…</option>}
              {!llmModelsLoading && llmBackend?.model && !llmModels.includes(llmBackend.model) && (
                <option value={llmBackend.model}>{llmBackend.model}</option>
              )}
              {!llmModelsLoading && llmModels.length === 0 && !llmBackend?.model && (
                <option value="">(モデル一覧なし)</option>
              )}
              {llmModels.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>
        </div>

        <div className={`panel viewersPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <Users size={18} />
            Viewer Info
          </div>
          <div className="buttonRow tight">
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setViewersOpen((open) => {
                  if (!open) void loadViewers()
                  return !open
                })
              }}
            >
              <Users size={16} />
              Viewer Info
            </button>
            <button type="button" className="ghost" onClick={loadViewers}>
              <RefreshCw size={16} />
              Reload
            </button>
          </div>
          <div className="dictionaryMeta">
            <span>{viewersStatus || 'Ready'}</span>
            <strong>{viewers.length} viewers</strong>
          </div>
          {viewersOpen && (
            <div className="dictionaryBrowser" aria-label="Viewer records">
              <div className="dictionaryBrowserTitle">Viewers (viewers.db)</div>
              <div className="dictionaryRegisteredList">
                {viewers.length === 0 && (
                  <div className="dictionaryEmpty">No viewers in database.</div>
                )}
                {viewers.map((viewer) => {
                  const key = viewerKey(viewer)
                  const draft = viewerDrafts[key] ?? {
                    display_name: viewer.display_name ?? '',
                    name_registered: Boolean(viewer.name_registered),
                  }
                  return (
                    <div className="viewerRow" key={key}>
                      <div className="viewerEditRow">
                        <input
                          value={draft.display_name}
                          onChange={(event) => updateViewerDraft(key, viewer, 'display_name', event.target.value)}
                          placeholder="呼び名"
                        />
                        <label className="viewerRegisteredToggle" title="ON = /name 登録済み扱い (登録名を呼び捨てで呼ぶ)">
                          <input
                            type="checkbox"
                            checked={draft.name_registered}
                            onChange={(event) => updateViewerDraft(key, viewer, 'name_registered', event.target.checked)}
                          />
                          registered
                        </label>
                        <button
                          type="button"
                          className="iconOnlyButton"
                          onClick={() => void saveViewer(viewer)}
                          disabled={viewersSaving || !viewerDrafts[key]}
                          aria-label={`Save ${viewer.user_id}`}
                          title="Save"
                        >
                          <Save size={16} />
                        </button>
                        <button
                          type="button"
                          className="iconOnlyButton"
                          onClick={() => void deleteViewer(viewer)}
                          disabled={viewersSaving}
                          aria-label={`Delete ${viewer.user_id}`}
                          title="Delete"
                        >
                          <Trash2 size={16} />
                        </button>
                      </div>
                      <div className="viewerMetaLine">
                        {viewer.platform}/{viewer.user_id}
                        {' ・ '}Lv{viewer.level} (exp {viewer.exp}) ・ 好感度 {viewer.affinity} ・ {viewer.comment_count} comments
                        {' ・ '}最終 {new Date(viewer.last_seen * 1000).toLocaleString('ja-JP')}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </div>

        <div className={`panel dictionaryPanel${tabHidden('dictionary')}`}>
          <div className="panelTitle">
            <BookOpen size={18} />
            TTS Dictionary
          </div>
          <div className="dictionaryList">
            {dictionaryDraftEntries.length === 0 && (
              <div className="dictionaryEmpty">Add a new word and reading here.</div>
            )}
            {dictionaryDraftEntries.map((entry) => (
              <div className="dictionaryRow" key={entry.id}>
                <input
                  value={entry.source}
                  onChange={(event) => updateDictionaryEntry(entry.id, 'source', event.target.value)}
                  placeholder="Word"
                />
                <input
                  value={entry.reading}
                  onChange={(event) => updateDictionaryEntry(entry.id, 'reading', event.target.value)}
                  placeholder="Reading"
                />
                <button type="button" className="iconOnlyButton" onClick={() => removeDictionaryEntry(entry.id)} aria-label="Remove dictionary entry" title="Remove">
                  <Trash2 size={16} />
                </button>
              </div>
            ))}
          </div>
          <div className="buttonRow tight">
            <button type="button" className="secondary" onClick={addDictionaryEntry}>
              <Plus size={16} />
              Add
            </button>
            <button type="button" onClick={saveDictionary} disabled={dictionarySaving || dictionaryDraftEntries.length === 0}>
              <Save size={16} />
              Save
            </button>
            <button type="button" className="secondary" onClick={() => setDictionaryBrowserOpen((open) => !open)}>
              <BookOpen size={16} />
              Dictionary
            </button>
            <button type="button" className="ghost" onClick={loadDictionary}>
              <RefreshCw size={16} />
              Reload
            </button>
          </div>
          <div className="dictionaryMeta">
            <span>{dictionaryStatus || 'Ready'}</span>
            <strong>{dictionaryEntries.length} registered / {dictionaryDraftEntries.length} new</strong>
          </div>
          {dictionaryPath && <div className="dictionaryPath">{dictionaryPath}</div>}
          {dictionaryBrowserOpen && (
            <div className="dictionaryBrowser" aria-label="Registered dictionary words">
              <div className="dictionaryBrowserTitle">Registered Words</div>
              <div className="dictionaryRegisteredList">
                {dictionaryEntries.length === 0 && (
                  <div className="dictionaryEmpty">No registered words.</div>
                )}
                {dictionaryEntries.map((entry) => (
                  <div className="dictionaryRegisteredRow" key={entry.id}>
                    <span>{entry.source}</span>
                    <strong>{entry.reading}</strong>
                    <button
                      type="button"
                      className="iconOnlyButton"
                      onClick={() => removeRegisteredDictionaryEntry(entry.id)}
                      disabled={dictionarySaving}
                      aria-label={`Remove ${entry.source}`}
                      title="Remove"
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
          <div className="dictionaryBrowserTitle">Reading Suggestions</div>
          <div className="dictionaryBrowser" aria-label="TTS reading suggestions">
            <div className="buttonRow tight">
              <label className="toggleRow" style={{ margin: 0, flex: '0 0 auto', gridTemplateColumns: 'auto auto' }}>
                <input
                  type="checkbox"
                  checked={suggestionShowHighConfidence}
                  onChange={(event) => setSuggestionShowHighConfidence(event.target.checked)}
                />
                Show high-confidence (alkana/acronym)
              </label>
              <button type="button" className="ghost" onClick={loadSuggestions}>
                <RefreshCw size={16} />
                Reload
              </button>
            </div>
            <div className="dictionaryRegisteredList">
              {visibleSuggestions.length === 0 && (
                <div className="dictionaryEmpty">No pending suggestions.</div>
              )}
              {visibleSuggestions.map((suggestion) => {
                const draftReading = suggestionDrafts[suggestion.word] ?? suggestion.reading
                return (
                  <div className="suggestionRow" key={suggestion.word}>
                    <span>{suggestion.word}</span>
                    <input
                      value={draftReading}
                      onChange={(event) => updateSuggestionDraft(suggestion.word, event.target.value)}
                      placeholder="Reading"
                    />
                    <span className="suggestionBadge">{suggestion.method}</span>
                    <button
                      type="button"
                      className="iconOnlyButton"
                      onClick={() => void resolveSuggestion(suggestion.word, draftReading, 'approve')}
                      disabled={!draftReading.trim()}
                      aria-label={`Approve ${suggestion.word}`}
                      title="Approve"
                    >
                      <Check size={16} />
                    </button>
                    <button
                      type="button"
                      className="iconOnlyButton"
                      onClick={() => void resolveSuggestion(suggestion.word, suggestion.reading, 'reject')}
                      aria-label={`Reject ${suggestion.word}`}
                      title="Reject"
                    >
                      <X size={16} />
                    </button>
                  </div>
                )
              })}
            </div>
            <div className="dictionaryMeta">
              <span>{suggestionsStatus || 'Ready'}</span>
              <strong>{visibleSuggestions.length} pending</strong>
            </div>
          </div>

          <div className="dictionaryBrowserTitle">Prohibited Terms</div>
          <div className="dictionaryList">
            {prohibitedDraftTerms.length === 0 && (
              <div className="dictionaryEmpty">Add words that should not be sent to the LLM.</div>
            )}
            {prohibitedDraftTerms.map((entry) => (
              <div className="dictionaryRow" key={entry.id}>
                <input
                  value={entry.source}
                  onChange={(event) => updateProhibitedTerm(entry.id, event.target.value)}
                  placeholder="Prohibited word"
                />
                <button type="button" className="iconOnlyButton" onClick={() => removeProhibitedTerm(entry.id)} aria-label="Remove prohibited term" title="Remove">
                  <Trash2 size={16} />
                </button>
              </div>
            ))}
          </div>
          <div className="buttonRow tight">
            <button type="button" className="secondary" onClick={addProhibitedTerm}>
              <Plus size={16} />
              Add
            </button>
            <button type="button" onClick={saveProhibitedTerms} disabled={prohibitedTermsSaving || prohibitedDraftTerms.length === 0}>
              <Save size={16} />
              Save
            </button>
            <button type="button" className="secondary" onClick={() => setProhibitedTermsBrowserOpen((open) => !open)}>
              <BookOpen size={16} />
              Dictionary
            </button>
            <button type="button" className="ghost" onClick={loadProhibitedTerms}>
              <RefreshCw size={16} />
              Reload
            </button>
          </div>
          <div className="dictionaryMeta">
            <span>{prohibitedTermsStatus || 'Ready'}</span>
            <strong>{prohibitedTerms.length} registered / {prohibitedDraftTerms.length} new</strong>
          </div>
          {prohibitedTermsReply && <div className="dictionaryMeta">Reply: {prohibitedTermsReply}</div>}
          {prohibitedTermsPath && <div className="dictionaryPath">{prohibitedTermsPath}</div>}
          {prohibitedTermsBrowserOpen && (
            <div className="dictionaryBrowser" aria-label="Registered prohibited terms">
              <div className="dictionaryBrowserTitle">Registered Prohibited Terms</div>
              <div className="dictionaryRegisteredList">
                {prohibitedTerms.length === 0 && (
                  <div className="dictionaryEmpty">No prohibited terms.</div>
                )}
                {prohibitedTerms.map((entry) => (
                  <div className="dictionaryRegisteredRow" key={entry.id}>
                    <span>{entry.source}</span>
                    <button
                      type="button"
                      className="iconOnlyButton"
                      onClick={() => removeRegisteredProhibitedTerm(entry.id)}
                      disabled={prohibitedTermsSaving}
                      aria-label={`Remove ${entry.source}`}
                      title="Remove"
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className={`panel personalityPanel${tabHidden('personality')}`}>
          <div className="panelTitle">
            <ScrollText size={18} />
            Personality
          </div>
          <p className="panelNote">
            キャラクターの人格・性格・話し方・好きな話題などを書きます。この文章がシステムプロンプトの「キャラクター設定」に入り、保存した次の返事から使われます。
          </p>
          <textarea
            id="persona-text"
            className="personaTextarea"
            value={personaDraft}
            onChange={(event) => setPersonaDraft(event.target.value)}
            rows={20}
            spellCheck={false}
            aria-label="Personality system prompt"
          />
          <div className="buttonRow">
            <button
              type="button"
              onClick={() => void savePersona(personaDraft)}
              disabled={personaSaving || !personaDraft.trim() || personaDraft === personaText}
            >
              <Save size={16} />
              Save
            </button>
            <button type="button" className="ghost" onClick={() => setPersonaDraft(personaText)} disabled={personaDraft === personaText}>
              <X size={16} />
              Discard
            </button>
            <button type="button" className="ghost" onClick={loadPersona}>
              <RefreshCw size={16} />
              Reload
            </button>
          </div>
          <div className="dictionaryMeta">
            <span>{personaDraft !== personaText ? 'Unsaved changes' : personaStatus || 'Ready'}</span>
            <strong>{personaDraft.length} chars</strong>
          </div>
          {personaPath && <div className="dictionaryPath">{personaPath}</div>}
        </div>

        <div className={`panel composerPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">
            <MessageSquare size={18} />
            Message
          </div>
          <div className="statusGrid compact">
            <span>LLM Response</span>
            <strong>{formatMs(session?.llm_elapsed_ms)}</strong>
            <span>TTS Response</span>
            <strong>{formatMs(session?.tts_elapsed_ms)}</strong>
          </div>
          <textarea value={input} onChange={(event) => setInput(event.target.value)} rows={4} />
          <div className="speechInputRow">
            <button
              type="button"
              className="secondary"
              onClick={startSpeechToText}
              disabled={!speechRecognitionSupported || speechListening || mode === 'lmstudio' || mode === 'tts'}
              title={speechRecognitionSupported ? 'Speech to text' : 'Use Chrome or Edge for speech recognition'}
            >
              <Mic2 size={16} />
              {speechListening ? 'Listening...' : 'Speech to Text'}
            </button>
            <span className={speechRecognitionSupported ? 'speechInputStatus' : 'speechInputStatus error'}>
              {speechStatus || (speechRecognitionSupported ? 'PC browser microphone input.' : 'Speech recognition is not supported.')}
            </span>
            <div className="micLevelMeter" aria-label="Microphone input level">
              <i style={{ transform: `scaleX(${micLevel})` }} />
            </div>
          </div>
          <div className="buttonRow">
            <button type="button" onClick={chat} disabled={mode === 'lmstudio' || mode === 'tts'}>
              <Send size={16} />
              Chat
            </button>
            <button type="button" className="secondary" onClick={speak} disabled={mode === 'lmstudio' || mode === 'tts'}>
              <Mic2 size={16} />
              Speak
            </button>
            <button type="button" className="ghost" onClick={stopPlayback}>
              <Play size={16} />
              Idle
            </button>
          </div>
        </div>

        <div className={`panel messageToolsPanel${tabHidden('avatar')}`}>
          <label className="fieldRow debugTextField">
            <span>Image Restoration</span>
            <select
              value={imageRestorationMode}
              disabled={imageRestorationSaving}
              onChange={(event) => updateImageRestoration(event.target.value as ImageRestorationMode)}
            >
              <option value="off">Off</option>
              <option value="face">RealESRGAN Face Only</option>
              <option value="full">RealESRGAN Full</option>
            </select>
            <strong>{imageRestorationEnabled ? 'On' : 'Off'}</strong>
          </label>
          <label className="fieldRow debugTextField cropFactorField">
            <span>Crop Factor</span>
            <input
              type="range"
              min="0.5"
              max="5"
              step="0.05"
              value={cropFactorDraft}
              disabled={cropFactorSaving}
              onChange={(event) => setCropFactorDraft(Number(event.target.value))}
            />
            <input
              type="number"
              min="0.5"
              max="5"
              step="0.05"
              value={cropFactorDraft}
              disabled={cropFactorSaving}
              onChange={(event) => setCropFactorDraft(Number(event.target.value))}
            />
            <button type="button" className="secondary" onClick={updateCropFactor} disabled={cropFactorSaving}>
              Apply
            </button>
            <strong>{health?.crop_factor ?? '-'}</strong>
          </label>
          <div className="debugModeSwitch">
            <span>Face Motion</span>
            <div className="segmentedButtons">
              <button
                type="button"
                className={gazeMode === 'pointer' ? 'isActive' : ''}
                onClick={() => setGazeMode('pointer')}
              >
                Pointer Follow
              </button>
              <button
                type="button"
                className={gazeMode === 'idle' ? 'isActive' : ''}
                onClick={() => setGazeMode('idle')}
              >
                Idle
              </button>
            </div>
          </div>
          <label className="fieldRow debugTextField">
            <span>Idle Motion</span>
            <select
              value={idleOverrideMode}
              disabled={idleOverrideSaving}
              onChange={(event) => updateIdleOverride(event.target.value as IdleOverrideMode)}
            >
              {idleOverrideOptions.map((option) => (
                <option value={option.value} key={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="fieldRow pointerRollField">
            <span>Roll</span>
            <input
              type="range"
              min="-20"
              max="20"
              step="0.5"
              value={gazeRoll}
              disabled={gazeMode !== 'pointer'}
              onChange={(event) => setGazeRoll(Number(event.target.value))}
            />
            <strong>{gazeRoll.toFixed(1)}</strong>
          </label>
          <div className="avatarResourceTools">
            <input
              ref={faceImageInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(event) => {
                const file = event.target.files?.[0]
                event.target.value = ''
                if (file) void loadFaceImage(file)
              }}
            />
            <button
              type="button"
              className="iconButton fullWidth"
              onClick={() => faceImageInputRef.current?.click()}
              disabled={avatarResourcesReloading}
            >
              <ImageUp size={16} />
              {avatarResourcesReloading ? 'Loading Face Image ...' : 'Load Face Image'}
            </button>
            {avatarResourcesStatus && <div className="dictionaryMeta">{avatarResourcesStatus}</div>}
          </div>
        </div>

        <div className={`panel visemeEditorPanel${tabHidden('avatar')}`}>
          <div className="panelTitle">
            <Activity size={18} />
            Mouth Shape Editor
          </div>
          <div className="visemeEmotionTabBar">
            <button
              type="button"
              className={`visemeEmotionTab${activeVisemeTab === 'default' ? ' isActive' : ''}`}
              onClick={() => setActiveVisemeTab('default')}
              aria-pressed={activeVisemeTab === 'default'}
            >
              デフォルト
            </button>
            {plutchikEmotions.map(({ id, label }) => (
              <button
                key={id}
                type="button"
                className={`visemeEmotionTab${activeVisemeTab === id ? ' isActive' : ''}${editedVisemeEmotions.has(id) ? ' isEdited' : ''}`}
                onClick={() => setActiveVisemeTab(id)}
                aria-pressed={activeVisemeTab === id}
                title={editedVisemeEmotions.has(id) ? `${label}: カスタム設定あり` : `${label}: デフォルトに追従中`}
              >
                {label}
              </button>
            ))}
          </div>
          {activeVisemeTab !== 'default' && (
            <div className="buttonRow tight">
              <button
                type="button"
                className="ghost"
                onClick={() => resetVisemeEmotion(activeVisemeTab as PlutchikEmotion)}
                disabled={!editedVisemeEmotions.has(activeVisemeTab as PlutchikEmotion)}
              >
                <RefreshCw size={16} />
                デフォルトに戻す
              </button>
            </div>
          )}
          <div className="visemePreview">
            {visemePreviewUrl
              ? <img src={visemePreviewUrl} alt={`口形「${previewViseme}」のプレビュー`} />
              : <div className="visemePreviewEmpty">{visemePreviewError || 'レンダリング中...'}</div>}
            <div className="visemePreviewCaption">
              プレビュー: <strong>{previewViseme}</strong>
              {visemePreviewUrl && visemePreviewError && <span className="visemePreviewStale">{visemePreviewError}</span>}
            </div>
          </div>
          <div className="visemeEditor">
            {visemeOrder.map((viseme) => (
              <div
                className={`visemeCard${previewViseme === viseme ? ' isPreviewing' : ''}`}
                key={viseme}
                onPointerDown={() => setPreviewViseme(viseme)}
                onFocusCapture={() => setPreviewViseme(viseme)}
              >
                <div className="visemeName">{viseme}</div>
                <div className="visemeControls">
                  {mouthParamKeys.map((key) => {
                    const [min, max] = mouthParamLimits[key]
                    const value = visemeDraftsByTab[activeVisemeTab][viseme][key]
                    return (
                      <label className="visemeParamRow" key={`${viseme}-${key}`}>
                        <span>{key}</span>
                        <input
                          type="range"
                          min={min}
                          max={max}
                          step="0.1"
                          value={value}
                          onChange={(event) => updateVisemeDraft(activeVisemeTab, viseme, key, Number(event.target.value))}
                        />
                        <input
                          type="number"
                          min={min}
                          max={max}
                          step="0.1"
                          value={value}
                          onChange={(event) => updateVisemeDraft(activeVisemeTab, viseme, key, Number(event.target.value))}
                        />
                      </label>
                    )
                  })}
                </div>
              </div>
            ))}
          </div>
          <div className="dictionaryMeta">
            <span>{visemePresetStatus || 'Ready'}</span>
            <strong>{visemePresetSaving ? 'Auto saving' : `${visemeOrder.length} visemes / ${mouthParamKeys.join(' ')}`}</strong>
          </div>
          {visemePresetPath && <div className="dictionaryPath">{visemePresetPath}</div>}
        </div>

        <div className={`panel backgroundPanel${tabHidden('scene')}`}>
          <div className="panelTitle">Canvas Background</div>
          <div className="buttonRow tight">
            <button type="button" className="secondary" onClick={useAiriWaveBackground}>
              Wave
            </button>
            <button type="button" className="secondary" onClick={() => void switchCanvasOrientation(isPortraitCanvas ? 'landscape' : 'portrait')}>
              {isPortraitCanvas ? '横型 (1920x1080)' : '縦型 (1080x1920)'}
            </button>
          </div>
          <label className="fileButton">
            Select Image
            <input type="file" accept="image/*" onChange={(event) => loadBackground(event.target.files?.[0])} />
          </label>
          <div className="statusGrid compact">
            <span>Image</span>
            <strong>{backgroundName || 'None'}</strong>
            <span>Mode</span>
            <strong>{backgroundKind === 'airi-wave' ? 'Script Wave' : backgroundKind === 'image' ? 'Cover' : 'None'}</strong>
            <span>Top color</span>
            <strong className="colorValue"><i style={{ background: backgroundSampleColor }} />{backgroundSampleColor}</strong>
          </div>
          <label className="fieldRow">
            <span>Top color</span>
            <input type="color" value={backgroundSampleColor} onChange={(event) => changeBackgroundColor(event.target.value)} />
            <strong>{backgroundSampleColor}</strong>
          </label>
          <label className="toggleRow">
            <input type="checkbox" checked={faceCrossfade} onChange={(event) => setFaceCrossfade(event.target.checked)} />
            顔クロスフェード補間 (低FPSのカクつき緩和)
          </label>
          <label className="toggleRow">
            <input type="checkbox" checked={starParticlesEnabled} onChange={(event) => setStarParticlesEnabled(event.target.checked)} />
            Star particles
          </label>
          {starParticlesEnabled && (
            <label className="toggleRow" style={{ paddingLeft: 20 }}>
              <input type="checkbox" checked={showStarFps} onChange={(event) => setShowStarFps(event.target.checked)} />
              フレームレート表示
            </label>
          )}
          <button type="button" className="iconButton fullWidth" onClick={clearBackground} disabled={backgroundKind === 'none'}>
            Clear Background
          </button>
        </div>

        <div className={`panel maskPanel${tabHidden('avatar')}`}>
          <div className="panelTitle">Portrait Transform</div>
          <div className="statusGrid compact">
            <span>Position</span>
            <strong>{portraitOffset.x}, {portraitOffset.y}</strong>
            <span>Scale</span>
            <strong>{Math.round(portraitScale * 100)}%</strong>
          </div>
          <label className="fieldRow">
            <span>Scale</span>
            <input
              type="range"
              min="0.25"
              max="2.5"
              step="0.05"
              value={portraitScale}
              onChange={(event) => setPortraitScale(Number(event.target.value))}
            />
            <strong>{portraitScale.toFixed(2)}</strong>
          </label>
          <label className="toggleRow">
            <input type="checkbox" checked={mirrorAvatar} onChange={(event) => setMirrorAvatar(event.target.checked)} />
            左右反転 (顔・体)
          </label>
          <button type="button" className="iconButton fullWidth" onClick={() => setPortraitOffset({ x: 0, y: 0 })}>
            Reset Position
          </button>
          <button
            type="button"
            className="iconButton fullWidth"
            onClick={() => {
              setPortraitOffset({ x: 0, y: 0 })
              setPortraitScale(1)
            }}
          >
            Reset Transform
          </button>
        </div>

        <div className={`panel chromaPanel${tabHidden('avatar')}`}>
          <div className="panelTitle">Chroma Key</div>
          <label className="toggleRow">
            <input type="checkbox" checked={chromaEnabled} onChange={(event) => setChromaEnabled(event.target.checked)} />
            Enabled (背景の透過処理 全体ON/OFF)
          </label>
          <label className="toggleRow">
            <input
              type="checkbox"
              checked={chromaServerMask}
              onChange={(event) => setChromaServerMask(event.target.checked)}
            />
            サーバーマスク (サーバー側で背景を抜く) — 推奨ON
          </label>
          <label className="toggleRow">
            <input
              type="checkbox"
              checked={chromaWhiteOnly}
              onChange={(event) => {
                setChromaWhiteOnly(event.target.checked)
                if (event.target.checked) setChromaEnabled(true)
              }}
            />
            白ソフトキー (RGB 252+) — サーバーマスク未着時のフォールバック
          </label>
          <label className="fieldRow">
            <span>Key (汎用色キー用)</span>
            <input type="color" value={chromaColor} onChange={(event) => setChromaColor(event.target.value)} disabled={chromaWhiteOnly} />
          </label>
          <label className="fieldRow">
            <span>Tolerance (汎用色キー用)</span>
            <input
              type="range"
              min="0"
              max="180"
              value={chromaTolerance}
              onChange={(event) => setChromaTolerance(Number(event.target.value))}
              disabled={chromaWhiteOnly}
            />
            <strong>{chromaTolerance}</strong>
          </label>
          <label className="fieldRow">
            <span>Softness (白キーのランプ幅 / 推奨6)</span>
            <input
              type="range"
              min="1"
              max="120"
              value={chromaSoftness}
              onChange={(event) => setChromaSoftness(Number(event.target.value))}
            />
            <strong>{chromaSoftness}</strong>
          </label>
          <label className="toggleRow">
            <input type="checkbox" checked={chromaDefringe} onChange={(event) => setChromaDefringe(event.target.checked)} />
            De-fringe (エッジの白フチ除去) — 推奨ON
          </label>
          <label className="toggleRow">
            <input
              type="checkbox"
              checked={losslessFrames}
              onChange={(event) => setLosslessFrames(event.target.checked)}
            />
            可逆フレーム (PNG) — サーバでα合成、マスクが無劣化。転送量が約13倍
          </label>
          <button type="button" className="iconButton fullWidth" onClick={applyRecommendedChroma}>
            推奨設定に戻す
          </button>
          {!chromaServerMask && (
            <div className="hintRow">
              サーバーマスクOFF: 下のキー処理が白い襟・肌のハイライトを半透明にします
              (中抜け)。ONに戻すと解消します。
            </div>
          )}
        </div>

        <div className={`panel metricsPanel${tabHidden('broadcast')}`}>
          <div className="metric">
            <Activity size={18} />
            <span>LLM</span>
            <strong>{formatMs(session?.llm_elapsed_ms)}</strong>
          </div>
          <div className="metric">
            <Volume2 size={18} />
            <span>TTS</span>
            <strong>{formatMs(session?.tts_elapsed_ms)}</strong>
          </div>
          <div className="metric">
            <Bot size={18} />
            <span>Duration</span>
            <strong>{session ? `${(session.duration_ms / 1000).toFixed(2)}s` : '-'}</strong>
          </div>
        </div>

        <div className={`panel responseTextPanel${tabHidden('broadcast')}`}>
          <div className="panelTitle">Response Text</div>
          <dl>
            <dt>LM Studio raw</dt>
            <dd>{session?.llm_raw_reply || session?.llm_reply || '-'}</dd>
            <dt>TTS text</dt>
            <dd>{session?.tts_text || '-'}</dd>
            <dt>Face-react text</dt>
            <dd>{session?.speech_text || session?.text || '-'}</dd>
          </dl>
        </div>

        {error && <div className={`errorBox${tabHidden('broadcast')}`}>{error}</div>}

        <div className={`panel sceneOverlayPanel${tabHidden('scene')}`}>
          <div className="panelTitle">Theme &amp; Layout</div>
          <label className="fieldRow">
            <span>カード表示</span>
            <select value={cardStyle} onChange={(event) => setCardStyle(event.target.value === 'cute' ? 'cute' : 'default')}>
              {cardStyleOptions.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
          <div className="themeEditor" aria-label="Theme Colors">
            <div className="themeEditorTitle">Theme Colors</div>
            {renderColorFields(themeColorFields)}
            <button type="button" className="iconButton fullWidth" onClick={() => resetColors(themeColorFields.map((field) => field.key))}>
              Reset Theme Colors
            </button>
          </div>
          <div className="themeEditor liveChatLayoutEditor" aria-label="Live Chat Layout">
            <div className="themeEditorTitle">Live Chat</div>
            {renderColorFields(cardColorFields.liveChat)}
            <div className="statusGrid compact portraitCoordinateReadout">
              <span>X</span>
              <strong>{liveChatLayout.x}px</strong>
              <span>Y</span>
              <strong>{liveChatLayout.y}px</strong>
              <span>Width</span>
              <strong>{liveChatLayout.width}px</strong>
              <span>Height</span>
              <strong>{liveChatLayout.height}px</strong>
            </div>
            <label className="fieldRow debugTransformField">
              <span>X</span>
              <input
                type="range"
                min="0"
                max={canvasWidth - liveChatLayout.width}
                step="1"
                value={liveChatLayout.x}
                onChange={(event) => updateLiveChatLayout('x', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasWidth - liveChatLayout.width}
                value={liveChatLayout.x}
                onChange={(event) => updateLiveChatLayout('x', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Y</span>
              <input
                type="range"
                min="0"
                max={canvasHeight - liveChatLayout.height}
                step="1"
                value={liveChatLayout.y}
                onChange={(event) => updateLiveChatLayout('y', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasHeight - liveChatLayout.height}
                value={liveChatLayout.y}
                onChange={(event) => updateLiveChatLayout('y', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Width</span>
              <input
                type="range"
                min="260"
                max={canvasWidth}
                step="1"
                value={liveChatLayout.width}
                onChange={(event) => updateLiveChatLayout('width', Number(event.target.value))}
              />
              <input
                type="number"
                min="260"
                max={canvasWidth}
                value={liveChatLayout.width}
                onChange={(event) => updateLiveChatLayout('width', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Height</span>
              <input
                type="range"
                min="220"
                max={canvasHeight}
                step="1"
                value={liveChatLayout.height}
                onChange={(event) => updateLiveChatLayout('height', Number(event.target.value))}
              />
              <input
                type="number"
                min="220"
                max={canvasHeight}
                value={liveChatLayout.height}
                onChange={(event) => updateLiveChatLayout('height', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow themeAlphaField">
              <span>Opacity</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={themeColors.liveChatBackgroundAlpha}
                onChange={(event) => {
                  const liveChatBackgroundAlpha = Number(event.target.value)
                  setThemeColors((colors) => ({ ...colors, liveChatBackgroundAlpha }))
                }}
              />
              <strong>{Math.round(themeColors.liveChatBackgroundAlpha * 100)}%</strong>
            </label>
            <div className="buttonRow tight">
              <button type="button" className="secondary" onClick={() => setLiveChatLayout(() => defaultLiveChatLayout)}>
                Reset Live Chat Layout
              </button>
              <button type="button" className="secondary" onClick={() => resetColors([...cardColorFields.liveChat.map((field) => field.key), 'liveChatBackgroundAlpha'])}>
                Reset Live Chat Colors
              </button>
            </div>
            <div className="dictionaryMeta">
              <span>Saved automatically</span>
              <strong>{liveChatLayout.x}, {liveChatLayout.y} / {liveChatLayout.width}x{liveChatLayout.height}</strong>
            </div>
          </div>
          <div className="themeEditor commentCardLayoutEditor" aria-label="Comment Card Layout">
            <div className="themeEditorTitle">Comment Card</div>
            {renderColorFields(cardColorFields.comment)}
            <div className="statusGrid compact portraitCoordinateReadout">
              <span>X</span>
              <strong>{commentCardLayout.x}px</strong>
              <span>Y</span>
              <strong>{commentCardLayout.y}px</strong>
              <span>Width</span>
              <strong>{commentCardLayout.width}px</strong>
              <span>Height</span>
              <strong>{commentCardLayout.height}px</strong>
              <span>Opacity</span>
              <strong>{Math.round(commentCardLayout.alpha * 100)}%</strong>
            </div>
            <label className="fieldRow debugTransformField">
              <span>X</span>
              <input
                type="range"
                min="0"
                max={canvasWidth - commentCardLayout.width}
                step="1"
                value={commentCardLayout.x}
                onChange={(event) => updateCommentCardLayout('x', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasWidth - commentCardLayout.width}
                value={commentCardLayout.x}
                onChange={(event) => updateCommentCardLayout('x', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Y</span>
              <input
                type="range"
                min="0"
                max={canvasHeight - commentCardLayout.height}
                step="1"
                value={commentCardLayout.y}
                onChange={(event) => updateCommentCardLayout('y', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasHeight - commentCardLayout.height}
                value={commentCardLayout.y}
                onChange={(event) => updateCommentCardLayout('y', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Width</span>
              <input
                type="range"
                min="200"
                max={canvasWidth}
                step="1"
                value={commentCardLayout.width}
                onChange={(event) => updateCommentCardLayout('width', Number(event.target.value))}
              />
              <input
                type="number"
                min="200"
                max={canvasWidth}
                value={commentCardLayout.width}
                onChange={(event) => updateCommentCardLayout('width', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Height</span>
              <input
                type="range"
                min="100"
                max={canvasHeight}
                step="1"
                value={commentCardLayout.height}
                onChange={(event) => updateCommentCardLayout('height', Number(event.target.value))}
              />
              <input
                type="number"
                min="100"
                max={canvasHeight}
                value={commentCardLayout.height}
                onChange={(event) => updateCommentCardLayout('height', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Opacity</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={commentCardLayout.alpha}
                onChange={(event) => updateCommentCardLayout('alpha', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={commentCardLayout.alpha}
                onChange={(event) => updateCommentCardLayout('alpha', Number(event.target.value))}
              />
            </label>
            <div className="buttonRow tight">
              <button type="button" className="secondary" onClick={() => setCommentCardLayout(() => defaultCommentCardLayout)}>
                Reset Comment Card Layout
              </button>
              <button type="button" className="secondary" onClick={() => resetColors(cardColorFields.comment.map((field) => field.key))}>
                Reset Comment Card Colors
              </button>
            </div>
            <div className="dictionaryMeta">
              <span>Saved automatically</span>
              <strong>{commentCardLayout.x}, {commentCardLayout.y} / {commentCardLayout.width}x{commentCardLayout.height} / {Math.round(commentCardLayout.alpha * 100)}%</strong>
            </div>
          </div>
          <div className={`themeEditor speechCardLayoutEditor${isPortraitCanvas ? ' tabHidden' : ''}`} aria-label="Speech Card Layout">
            <div className="themeEditorTitle">Speech Card</div>
            {renderColorFields(cardColorFields.speech)}
            <div className="statusGrid compact portraitCoordinateReadout">
              <span>X</span>
              <strong>{speechCardLayout.x}px</strong>
              <span>Y</span>
              <strong>{speechCardLayout.y}px</strong>
              <span>Width</span>
              <strong>{speechCardLayout.width}px</strong>
              <span>Height</span>
              <strong>{speechCardLayout.height}px</strong>
              <span>Opacity</span>
              <strong>{Math.round(speechCardLayout.alpha * 100)}%</strong>
            </div>
            <label className="fieldRow debugTransformField">
              <span>X</span>
              <input
                type="range"
                min="0"
                max={canvasWidth - speechCardLayout.width}
                step="1"
                value={speechCardLayout.x}
                onChange={(event) => updateSpeechCardLayout('x', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasWidth - speechCardLayout.width}
                value={speechCardLayout.x}
                onChange={(event) => updateSpeechCardLayout('x', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Y</span>
              <input
                type="range"
                min="0"
                max={canvasHeight - speechCardLayout.height}
                step="1"
                value={speechCardLayout.y}
                onChange={(event) => updateSpeechCardLayout('y', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max={canvasHeight - speechCardLayout.height}
                value={speechCardLayout.y}
                onChange={(event) => updateSpeechCardLayout('y', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Width</span>
              <input
                type="range"
                min="240"
                max={canvasWidth}
                step="1"
                value={speechCardLayout.width}
                onChange={(event) => updateSpeechCardLayout('width', Number(event.target.value))}
              />
              <input
                type="number"
                min="240"
                max={canvasWidth}
                value={speechCardLayout.width}
                onChange={(event) => updateSpeechCardLayout('width', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Height</span>
              <input
                type="range"
                min="80"
                max={canvasHeight}
                step="1"
                value={speechCardLayout.height}
                onChange={(event) => updateSpeechCardLayout('height', Number(event.target.value))}
              />
              <input
                type="number"
                min="80"
                max={canvasHeight}
                value={speechCardLayout.height}
                onChange={(event) => updateSpeechCardLayout('height', Number(event.target.value))}
              />
            </label>
            <label className="fieldRow debugTransformField">
              <span>Opacity</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={speechCardLayout.alpha}
                onChange={(event) => updateSpeechCardLayout('alpha', Number(event.target.value))}
              />
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={speechCardLayout.alpha}
                onChange={(event) => updateSpeechCardLayout('alpha', Number(event.target.value))}
              />
            </label>
            <div className="buttonRow tight">
              <button type="button" className="secondary" onClick={() => setSpeechCardLayout(() => defaultSpeechCardLayout)}>
                Reset Speech Card Layout
              </button>
              <button type="button" className="secondary" onClick={() => resetColors(cardColorFields.speech.map((field) => field.key))}>
                Reset Speech Card Colors
              </button>
            </div>
            <div className="dictionaryMeta">
              <span>Saved automatically</span>
              <strong>{speechCardLayout.x}, {speechCardLayout.y} / {speechCardLayout.width}x{speechCardLayout.height} / {Math.round(speechCardLayout.alpha * 100)}%</strong>
            </div>
          </div>
        </div>
      </section>
      )}
    </main>
  )
}

export default App
