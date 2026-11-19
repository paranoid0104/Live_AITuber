// Cross-window (canvas / OBS) broadcast channel.

import { canvasBroadcastChannelName } from '../constants'
import type { CanvasBroadcastMessage } from '../types'

export function postCanvasBroadcast(message: CanvasBroadcastMessage) {
  if (typeof BroadcastChannel === 'undefined') return
  const channel = new BroadcastChannel(canvasBroadcastChannelName)
  channel.postMessage(message)
  channel.close()
}
