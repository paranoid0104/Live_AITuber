import { describe, expect, it } from 'vitest'
import { enqueueBroadcastComment, isPriorityComment, shouldInterruptPlayback, unseenBroadcastComments } from './broadcastQueue'
import type { BroadcastChatItem } from '../types'

describe('isPriorityComment', () => {
  it('call by character name is prioritized', () => {
    expect(isPriorityComment('ユイちゃん元気？', ['ユイ'])).toBe(true)
    expect(isPriorityComment('Hana', ['ユイ'])).toBe(false)
  })

  it('any of several call names matches', () => {
    expect(isPriorityComment('hello Yui', ['ユイ', 'Yui'])).toBe(true)
  })

  it('is a plain substring match, so regex symbols in a name are harmless', () => {
    expect(isPriorityComment('ユイ+ちゃん', ['ユイ+'])).toBe(true)
    expect(isPriorityComment('こんにちは', ['(', '[', '*'])).toBe(false)
  })

  it('plain greetings and an empty call-name list are not priority', () => {
    expect(isPriorityComment('こんにちは', ['ユイ'])).toBe(false)
    expect(isPriorityComment('ユイ', [])).toBe(false)
  })
})

describe('enqueueBroadcastComment', () => {
  function item(text: string, priority = false): BroadcastChatItem {
    return { text, priority }
  }

  it('通常コメントのみなら FIFO で末尾に積まれる', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('a'))
    queue = enqueueBroadcastComment(queue, item('b'))
    queue = enqueueBroadcastComment(queue, item('c'))
    expect(queue.map((i) => i.text)).toEqual(['a', 'b', 'c'])
  })

  it('優先コメントは非優先コメントの前に挿入される', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('normal1'))
    queue = enqueueBroadcastComment(queue, item('normal2'))
    queue = enqueueBroadcastComment(queue, item('priority1', true))
    expect(queue.map((i) => i.text)).toEqual(['priority1', 'normal1', 'normal2'])
  })

  it('優先コメント同士は FIFO を維持する', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('normal1'))
    queue = enqueueBroadcastComment(queue, item('priority1', true))
    queue = enqueueBroadcastComment(queue, item('priority2', true))
    expect(queue.map((i) => i.text)).toEqual(['priority1', 'priority2', 'normal1'])
  })

  it('max 超過時は最古の非優先コメントを1件除去する', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('n1'), 3)
    queue = enqueueBroadcastComment(queue, item('n2'), 3)
    queue = enqueueBroadcastComment(queue, item('n3'), 3)
    queue = enqueueBroadcastComment(queue, item('n4'), 3)
    expect(queue.map((i) => i.text)).toEqual(['n2', 'n3', 'n4'])
  })

  it('全件優先で max 超過時は先頭(最古の優先)を除去する', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('p1', true), 3)
    queue = enqueueBroadcastComment(queue, item('p2', true), 3)
    queue = enqueueBroadcastComment(queue, item('p3', true), 3)
    queue = enqueueBroadcastComment(queue, item('p4', true), 3)
    expect(queue.map((i) => i.text)).toEqual(['p2', 'p3', 'p4'])
  })

  it('優先コメントで非優先を間引く場合も最古の非優先が除去される', () => {
    let queue: BroadcastChatItem[] = []
    queue = enqueueBroadcastComment(queue, item('n1'), 3)
    queue = enqueueBroadcastComment(queue, item('n2'), 3)
    queue = enqueueBroadcastComment(queue, item('p1', true), 3)
    // 挿入直後: [p1, n1, n2] (3件, 超過なし)
    expect(queue.map((i) => i.text)).toEqual(['p1', 'n1', 'n2'])
    queue = enqueueBroadcastComment(queue, item('p2', true), 3)
    // 挿入で [p1, p2, n1, n2] (4件) → 最古の非優先 n1 を除去 → [p1, p2, n2]
    expect(queue.map((i) => i.text)).toEqual(['p1', 'p2', 'n2'])
  })

  it('元の配列は変更しない (immutable)', () => {
    const original: BroadcastChatItem[] = [item('a')]
    const originalCopy = [...original]
    const result = enqueueBroadcastComment(original, item('b'))
    expect(original).toEqual(originalCopy)
    expect(result).not.toBe(original)
  })
})

describe('shouldInterruptPlayback', () => {
  function baseInput(overrides: Partial<Parameters<typeof shouldInterruptPlayback>[0]> = {}) {
    return {
      queueLength: 1,
      mode: 'playing',
      playbackKind: 'monologue' as const,
      chatProcessing: false,
      ...overrides,
    }
  }

  it('全条件を満たせば true', () => {
    expect(shouldInterruptPlayback(baseInput())).toBe(true)
  })

  it('queueLength=0 なら false', () => {
    expect(shouldInterruptPlayback(baseInput({ queueLength: 0 }))).toBe(false)
  })

  it("mode!=='playing' なら false", () => {
    expect(shouldInterruptPlayback(baseInput({ mode: 'idle' }))).toBe(false)
  })

  it("playbackKind='chat' なら false (視聴者応答は割り込まない)", () => {
    expect(shouldInterruptPlayback(baseInput({ playbackKind: 'chat' }))).toBe(false)
  })

  it('playbackKind=null なら false', () => {
    expect(shouldInterruptPlayback(baseInput({ playbackKind: null }))).toBe(false)
  })

  it('chatProcessing=true なら false (二重処理防止)', () => {
    expect(shouldInterruptPlayback(baseInput({ chatProcessing: true }))).toBe(false)
  })

})

describe('unseenBroadcastComments', () => {
  const c = (id: string, message = id) => ({ id, message })

  it('first poll takes only the newest comment', () => {
    const { fresh } = unseenBroadcastComments({ ...c('b'), recent: [c('a'), c('b')] }, null)
    expect(fresh.map((x) => x.id)).toEqual(['b'])
  })

  it('returns every comment that arrived between two polls, oldest first', () => {
    const first = unseenBroadcastComments({ ...c('a'), recent: [c('a')] }, null)
    const latest = { ...c('d'), recent: [c('a'), c('b'), c('c'), c('d')] }
    const next = unseenBroadcastComments(latest, first.seen)
    expect(next.fresh.map((x) => x.id)).toEqual(['b', 'c', 'd'])
    expect(unseenBroadcastComments(latest, next.seen).fresh).toEqual([])
  })

  it('still reads an old single-comment file and skips empty messages', () => {
    expect(unseenBroadcastComments(c('x'), new Set()).fresh.map((x) => x.id)).toEqual(['x'])
    expect(unseenBroadcastComments(c('y', '  '), new Set()).fresh).toEqual([])
  })
})
