// broadcast コメントキューの優先度付けと割り込み判定を行う純関数群。
// App.tsx の broadcastChatQueue 周りから呼び出される想定で、副作用は一切持たない。

import type { BroadcastChatItem, BroadcastComment } from '../types'
import { isCalled } from './character'

export const broadcastCommentKey = (comment: BroadcastComment): string =>
  comment.id || `${comment.timestamp || ''}-${(comment.message || '').trim()}`

// latest_comment.json の 1 回分から、まだ処理していないコメントを古い順に返す。
// 1 秒のポーリングの間に複数届いても recent に全部載っているので取りこぼさない。
// 最初の 1 回 (seen=null) は、開く前に溜まっていた分を拾わないよう最新の 1 件だけにする。
export function unseenBroadcastComments(
  latest: BroadcastComment,
  seen: ReadonlySet<string> | null,
): { fresh: BroadcastComment[]; seen: Set<string> } {
  const items = latest.recent?.length ? latest.recent : [latest]
  const keys = items.map(broadcastCommentKey)
  const fresh = items.filter((comment, i) => (comment.message || '').trim()
    && (seen ? !seen.has(keys[i]) : i === items.length - 1))
  return { fresh, seen: new Set(keys) }
}

// コメント本文がキャラクターへの呼びかけかどうか (部分一致。判定は isCalled に委ねる)。
export function isPriorityComment(text: string, callNames: string[]): boolean {
  return isCalled(text, callNames)
}

// broadcastChatQueue へのエンキュー。
// priority なコメントは「キュー先頭から連続する priority 群」の直後に挿入する
// (priority 同士は到着順=FIFOを維持、非 priority はそのまま末尾維持)。
// max を超えたら最古の非 priority を1件間引く。全件 priority なら先頭(最古)を間引く。
// 引数の queue は変更しない (immutable)。
export function enqueueBroadcastComment(
  queue: BroadcastChatItem[],
  item: BroadcastChatItem,
  max = 5,
): BroadcastChatItem[] {
  let next: BroadcastChatItem[]
  if (item.priority) {
    let insertAt = 0
    while (insertAt < queue.length && queue[insertAt].priority) insertAt += 1
    next = [...queue.slice(0, insertAt), item, ...queue.slice(insertAt)]
  } else {
    next = [...queue, item]
  }

  if (next.length > max) {
    const nonPriorityIndex = next.findIndex((entry) => !entry.priority)
    const dropIndex = nonPriorityIndex === -1 ? 0 : nonPriorityIndex
    next = [...next.slice(0, dropIndex), ...next.slice(dropIndex + 1)]
  }

  return next
}

// 現在再生中の発話の種別。chat=視聴者コメント応答、monologue=自発発話。
export type PlaybackKind = 'chat' | 'monologue'

// 再生中の発話にコメントが割り込んでよいかどうかを判定する。
// - queueLength<=0 または mode!=='playing' なら常に false。
// - playbackKind==='monologue' (独り言): chatProcessing でなければ割り込む。
// - それ以外 (視聴者応答の再生中など) は割り込まない。
export function shouldInterruptPlayback(input: {
  queueLength: number
  mode: string
  playbackKind: PlaybackKind | null
  chatProcessing: boolean
}): boolean {
  if (input.queueLength <= 0 || input.mode !== 'playing') return false
  return input.playbackKind === 'monologue' && !input.chatProcessing
}
