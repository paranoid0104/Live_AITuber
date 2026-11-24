import { EventEmitter } from 'node:events'
import type { IncomingMessage } from 'node:http'
import { describe, expect, it } from 'vitest'

import { readRequestBody } from './vite.config'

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
