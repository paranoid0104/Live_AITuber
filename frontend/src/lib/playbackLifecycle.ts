// 音声セッション再生の「いつ終わるか」を決める純ロジック。
//
// 従来は playSession の requestAnimationFrame ループの中で、音声の開始も終了判定も
// キューの連結もすべてやっていた。Chrome はバックグラウンドタブで rAF を呼ばないので、
// タブが隠れている間に発話が始まると:
//
//   setMode('playing') は実行される (React effect)
//     → 最初の tick が来ない
//       → audio.play() が呼ばれない → 音が鳴らないので ended も来ない
//         → t >= duration の終了判定にも到達しない
//           → idle へ戻る経路が一つも残らない
//
// となり、タブを表示に戻すまで任意の長さ固着する。
//
// setTimeout はバックグラウンドで「絞られる」が「止まらない」。rAF は完全に止まる。
// この差が修正の芯で、終了判定は setTimeout + audio の ended に載せ替える。
// rAF は顔フレームの描画専用に戻す。
//
// ここには判断だけを置き、タイマーと audio の操作は呼び出し側 (App.tsx) が持つ。

export type PlaybackSessionTiming = {
  // 発話開始前のポーズ準備時間 (ms)。未設定/不正なら 0 扱い。
  pose_prepare_ms?: number | null
  // 音声の長さ (ms)。
  duration_ms?: number | null
}

// 音声が鳴らなかった等で ended が来ない場合に、期限で終端するまでの上乗せ (ms)。
// 通常は ended の方が先に来るので、これは保険が働くまでの余裕。
// 短すぎると正常な再生を途中で切り、長すぎると無言の時間が伸びる。
export const DEFAULT_DEADLINE_GRACE_MS = 1500

// duration_ms が 0/欠損/NaN でも、最低これだけは再生時間として見込む (秒)。
// 従来の playSession と同じ下限。
const MIN_SPEECH_SEC = 0.1

function safeNonNegative(value: number | null | undefined, fallback = 0): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback
  return Math.max(value, 0)
}

/** ポーズ準備 + 発話の合計秒。従来 playSession が duration として使っていた値と同じ。 */
export function sessionTotalSec(session: PlaybackSessionTiming): number {
  const prepareSec = safeNonNegative(session.pose_prepare_ms) / 1000
  const speechSec = Math.max(safeNonNegative(session.duration_ms) / 1000, MIN_SPEECH_SEC)
  return prepareSec + speechSec
}

/** 音声を鳴らし始めるまでの待ち (ms)。0 なら即再生してよい。 */
export function audioStartDelayMs(session: PlaybackSessionTiming): number {
  return safeNonNegative(session.pose_prepare_ms)
}

/** 壁時計での終了期限 (ms)。ended が来なかった時の保険として使う。 */
export function sessionDeadlineMs(
  startMs: number,
  session: PlaybackSessionTiming,
  graceMs: number = DEFAULT_DEADLINE_GRACE_MS,
): number {
  return startMs + sessionTotalSec(session) * 1000 + safeNonNegative(graceMs)
}

export type PlaybackProgress = {
  // sessionQueueRef に積まれている次セッションの数
  queueLength: number
  // NDJSON ストリームを受信中か (streamAbortRef.current !== null)。
  // 受信中はこの後キューに文が追加されうる。
  streamInFlight: boolean
}

export type PlaybackAction = 'next' | 'finish' | 'wait'

/**
 * 次に何をするかを決める。audio の ended / 期限 / タブ復帰 の3つの契機が
 * すべてこの関数を通ることで、判断が一箇所に集まる。
 *
 *   'next'   … キューの次セッションを開始する
 *   'finish' … 再生を終了して idle へ戻す
 *   'wait'   … まだ終われない (ストリームの続きを待つ)
 *
 * ストリーム受信中でキューが空なら 'wait' を返すのが肝。ここを 'finish' にすると、
 * 1文目の音声が2文目の到着より先に終わった時に再生が終了してしまう
 * (従来 handleAudioEnded が stopPlayback を呼んでいたため、ストリームごと
 * abort される事故になる)。rAF のタイマー判定が先に効いていたので表面化して
 * いなかったが、ended を主経路にすると顕在化する。
 */
export function nextPlaybackAction(input: PlaybackProgress): PlaybackAction {
  if (input.queueLength > 0) return 'next'
  if (input.streamInFlight) return 'wait'
  return 'finish'
}

/**
 * audio の ended で再生を終わらせてよいか。
 * nextPlaybackAction の薄いラッパ (呼び出し側の意図が読めるように名前を分けている)。
 */
export function shouldFinishOnAudioEnded(input: PlaybackProgress): boolean {
  return nextPlaybackAction(input) === 'finish'
}
