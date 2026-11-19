import { describe, expect, it } from 'vitest'

import {
  chatSpeakRequestBody, currentIdleBaseTime, frameExtension, speechFrameRequest, speechSessionFrameUrl,
} from './speechPlayback'

describe('speechFrameRequest', () => {
  it('throttles by speech fps but keeps the continuous request time', () => {
    const first = speechFrameRequest(0.049, 60, -1)

    expect(first).toEqual({ slot: 2, requestTime: 0.049 })
  })

  it('skips duplicate requests inside the same speech frame slot', () => {
    const first = speechFrameRequest(0.049, 60, -1)
    const duplicate = speechFrameRequest(0.048, 60, first?.slot ?? -1)

    expect(duplicate).toBeNull()
  })

  it('clamps negative playback time to zero', () => {
    expect(speechFrameRequest(-0.25, 60, -1)).toEqual({ slot: 0, requestTime: 0 })
  })
})

describe('currentIdleBaseTime', () => {
  it('uses the same idle timeline as the preview frame loop', () => {
    expect(currentIdleBaseTime(4500, 1000)).toBe(3.5)
  })

  it('clamps clocks before idle start to zero', () => {
    expect(currentIdleBaseTime(750, 1000)).toBe(0)
  })
})

describe('chatSpeakRequestBody', () => {
  it('includes the current idle emotion mode with the idle timeline snapshot', () => {
    expect(chatSpeakRequestBody({
      text: 'hello',
      fps: 60,
      nowMs: 4500,
      idleStartMs: 1000,
      idleEmotionMode: 'idle_fear',
    })).toEqual({
      text: 'hello',
      character: 'default',
      emotion: 'default',
      text_language: 'ja',
      fps: 60,
      base_t: 3.5,
      idle_emotion_mode: 'idle_fear',
    })
  })

  it('passes an explicit emotion label through to the request body', () => {
    expect(chatSpeakRequestBody({
      text: 'hello',
      fps: 60,
      nowMs: 4500,
      idleStartMs: 1000,
      idleEmotionMode: 'auto',
      emotion: 'joy',
    }).emotion).toBe('joy')
  })

  it('falls back to the default emotion when none is given', () => {
    expect(chatSpeakRequestBody({
      text: 'hello',
      fps: 60,
      nowMs: 4500,
      idleStartMs: 1000,
      idleEmotionMode: 'auto',
    }).emotion).toBe('default')
  })
})

describe('speechSessionFrameUrl', () => {
  it('uses the speech frame endpoint for normal speech sessions', () => {
    expect(speechSessionFrameUrl({
      sessionId: 'speech-1',
      requestTime: 1.23456,
      baseT: 3.5,
      cacheBust: 100,
    })).toBe('/speech/frame/speech-1.jpg?t=1.2346&base_t=3.500&_=100')
  })

  it('switches to .png when an explicit extension is passed (losslessFrames A/B, 2026-08-02)', () => {
    expect(speechSessionFrameUrl({
      sessionId: 'speech-1',
      requestTime: 1.23456,
      baseT: 3.5,
      cacheBust: 100,
      extension: 'png',
    })).toBe('/speech/frame/speech-1.png?t=1.2346&base_t=3.500&_=100')
  })
})

describe('frameExtension', () => {
  it('returns jpg by default (losslessFrames off) and png when lossless is requested', () => {
    expect(frameExtension(false)).toBe('jpg')
    expect(frameExtension(true)).toBe('png')
  })
})
