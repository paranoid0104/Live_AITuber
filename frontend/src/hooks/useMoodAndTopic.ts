// Mood / topic text state with localStorage persistence, extracted from App.tsx.

import { useEffect, useState } from 'react'
import { moodTextStorageKey, topicTextStorageKey } from '../constants'
import { loadStoredText, saveStoredText } from '../lib/storage'

export function useMoodAndTopic() {
  const [moodText, setMoodText] = useState(() => loadStoredText(moodTextStorageKey, 'わくわく'))
  const [topicText, setTopicText] = useState(() => loadStoredText(topicTextStorageKey, 'チャット雑談'))

  useEffect(() => {
    saveStoredText(moodTextStorageKey, moodText)
  }, [moodText])

  useEffect(() => {
    saveStoredText(topicTextStorageKey, topicText)
  }, [topicText])

  return { moodText, setMoodText, topicText, setTopicText }
}
