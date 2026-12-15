import { EventEmitter } from 'node:events'
import type { IncomingMessage } from 'node:http'
import { describe, expect, it } from 'vitest'

import { portraitSeed, readRequestBody, withSharedName } from './vite.config'

describe('withSharedName', () => {
  it('always takes the name from the landscape settings', () => {
    expect(withSharedName({ avatarName: 'old', voiceVolume: 35 }, { avatarName: 'ミオ', voiceVolume: 80 }))
      .toEqual({ avatarName: 'ミオ', voiceVolume: 35 })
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
