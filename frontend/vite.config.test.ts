import { EventEmitter } from 'node:events'
import type { IncomingMessage } from 'node:http'
import { describe, expect, it } from 'vitest'

import { createCommentClaims, parseRange, portraitSeed, readRequestBody, withSharedName } from './vite.config'

describe('parseRange', () => {
  it('clamps to the file and ignores headers it cannot serve', () => {
    expect(parseRange('bytes=0-', 100)).toEqual({ start: 0, end: 99 })
    expect(parseRange('bytes=10-19', 100)).toEqual({ start: 10, end: 19 })
    expect(parseRange('bytes=90-500', 100)).toEqual({ start: 90, end: 99 })
    expect(parseRange('bytes=100-', 100)).toBeNull()
    expect(parseRange('items=0-1', 100)).toBeNull()
    expect(parseRange(undefined, 100)).toBeNull()
  })
})

describe('withSharedName', () => {
  it('always takes the name from the landscape settings', () => {
    expect(withSharedName({ avatarName: 'old', voiceVolume: 35 }, { avatarName: 'ミオ', voiceVolume: 80 }))
      .toEqual({ avatarName: 'ミオ', voiceVolume: 35 })
  })
})

describe('createCommentClaims', () => {
  it('gives each comment to one page, main page or the longest-open canvas', () => {
    const claims = createCommentClaims()
    claims.sawCanvas('obs', 0)
    claims.sawCanvas('chrome', 10)
    expect(claims.claim('a', 'main', false, 1000)).toBe(true)
    expect(claims.claim('a', 'obs', true, 3000)).toBe(false)
    expect(claims.claim('b', 'chrome', true, 3000)).toBe(false)
    expect(claims.claim('b', 'obs', true, 3000)).toBe(true)
    expect(claims.claim('b', 'main', false, 60000)).toBe(false)
  })

  it('moves on to the next canvas when the first one is closed', () => {
    const claims = createCommentClaims()
    claims.sawCanvas('obs', 0)
    claims.sawCanvas('chrome', 10)
    claims.sawCanvas('chrome', 6000)
    expect(claims.claim('a', 'chrome', true, 6000)).toBe(true)
  })
})

describe('portraitSeed', () => {
  it('carries the look over but not the landscape positions', () => {
    expect(portraitSeed({ voiceVolume: 35, cardStyle: 'cute', liveChatLayout: {}, speechCardLayout: {}, commentCardLayout: {}, gazePointer: {} }))
      .toEqual({ voiceVolume: 35, cardStyle: 'cute' })
  })
})

describe('readRequestBody', () => {
  it('keeps a Japanese character that is split across two chunks', async () => {
    const req = new EventEmitter()
    const body = readRequestBody(req as IncomingMessage)
    const bytes = Buffer.from('{"t":"あ"}')
    req.emit('data', bytes.subarray(0, 7))
    req.emit('data', bytes.subarray(7))
    req.emit('end')
    expect(JSON.parse(await body)).toEqual({ t: 'あ' })
  })
})
