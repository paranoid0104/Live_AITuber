import { defineConfig, type Plugin, type PreviewServer, type ProxyOptions, type ViteDevServer } from 'vite'
import react from '@vitejs/plugin-react'
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import type { IncomingMessage, ServerResponse } from 'node:http'
import path from 'node:path'

// chat-reader writes the newest viewer comment here (relative to this directory).
const broadcastOutputDir = path.resolve(__dirname, '..', 'chat-reader', 'output')
const broadcastLatestCommentPath = path.join(broadcastOutputDir, 'latest_comment.json')

// Looped as background music by src/hooks/useBgm.ts when the file exists.
const bgmPath = path.resolve(__dirname, '..', 'asset', 'BGM', 'bgm.mp3')

// Settings changed in the browser are saved here, next to the character's pictures (git-ignored).
const settingsDir = path.resolve(__dirname, '..', 'characters')
// Landscape or portrait, shared by every tab: pages without ?orientation follow it.
const canvasOrientationPath = path.join(settingsDir, 'frontend-orientation.json')
// Not a setting: the conversation on screen, dropped at every start.
const currentSessionPath = path.resolve(__dirname, 'tmp', 'current-session.json')

type StateProfile = 'landscape' | 'portrait'
const profileFromUrl = (url: string | undefined): StateProfile =>
  new URL(url ?? '/', 'http://127.0.0.1').searchParams.get('profile') === 'portrait' ? 'portrait' : 'landscape'
const stateFilePath = (name: 'frontend-settings' | 'portrait-transform', profile: StateProfile) =>
  path.join(settingsDir, profile === 'portrait' ? `${name}.portrait.json` : `${name}.json`)

type JsonObject = Record<string, unknown>
const isPlainObject = (value: unknown): value is JsonObject =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

// JSON Merge Patch (RFC 7396): null removes a key, objects merge recursively.
const mergePatch = (current: JsonObject, patch: JsonObject): JsonObject => {
  const merged: JsonObject = { ...current }
  for (const [key, value] of Object.entries(patch)) {
    if (value === null) {
      delete merged[key]
    } else if (isPlainObject(value) && isPlainObject(merged[key])) {
      merged[key] = mergePatch(merged[key] as JsonObject, value)
    } else {
      merged[key] = value
    }
  }
  return merged
}

// Chunks are joined as bytes and decoded once: decoding each chunk breaks a UTF-8
// character (Japanese is 3 bytes) that happens to straddle a chunk boundary.
export const readRequestBody = (req: IncomingMessage) => new Promise<string>((resolve, reject) => {
  const chunks: Buffer[] = []
  let size = 0
  req.on('data', (chunk: Buffer) => {
    chunks.push(chunk)
    size += chunk.length
    if (size > 10 * 1024 * 1024) reject(new Error('Request body too large'))
  })
  req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')))
  req.on('error', reject)
})

const sendJson = (res: ServerResponse, status: number, body: unknown) => {
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Cache-Control', 'no-cache')
  res.end(JSON.stringify(body))
}

const readJsonFile = <T>(filePath: string, fallback: T): T => {
  try {
    return existsSync(filePath) ? (JSON.parse(readFileSync(filePath, 'utf8')) as T) : fallback
  } catch {
    return fallback
  }
}

const writeJsonFile = (filePath: string, value: unknown) => {
  mkdirSync(path.dirname(filePath), { recursive: true })
  writeFileSync(filePath, JSON.stringify(value, null, 2), 'utf8')
}

const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))

// Until portrait has settings of its own it starts from the landscape ones (theme, voice volume,
// chroma key...) so switching does not reset them. Positions only make sense per orientation.
export const portraitSeed = (landscape: JsonObject): JsonObject => {
  const seed = { ...landscape }
  for (const key of ['liveChatLayout', 'speechCardLayout', 'commentCardLayout', 'gazePointer']) delete seed[key]
  return seed
}

// The name on screen is the same in both orientations, so it is kept in the landscape file only.
export const withSharedName = (settings: JsonObject, landscape: JsonObject): JsonObject =>
  ({ ...settings, avatarName: landscape.avatarName })

// Byte range of a `Range: bytes=start-end` header, or null to send the whole file.
// The browser can only loop audio it is able to seek in, which needs range requests.
export const parseRange = (header: string | undefined, size: number): { start: number; end: number } | null => {
  const match = /^bytes=(\d+)-(\d*)$/.exec(header ?? '')
  if (!match) return null
  const start = Number(match[1])
  const end = Math.min(match[2] ? Number(match[2]) : size - 1, size - 1)
  return start <= end ? { start, end } : null
}

const handleBgm = (req: IncomingMessage, res: ServerResponse) => {
  if (!existsSync(bgmPath)) return sendJson(res, 404, { ok: false, error: 'asset/BGM/bgm.mp3 not found' })
  const { size } = statSync(bgmPath)
  const range = parseRange(req.headers.range, size)
  const { start, end } = range ?? { start: 0, end: size - 1 }
  res.statusCode = range ? 206 : 200
  res.setHeader('Content-Type', 'audio/mpeg')
  res.setHeader('Accept-Ranges', 'bytes')
  res.setHeader('Cache-Control', 'no-cache')
  res.setHeader('Content-Length', end - start + 1)
  if (range) res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`)
  const stream = createReadStream(bgmPath, { start, end })
  stream.on('error', () => res.destroy())
  res.on('close', () => stream.destroy())
  stream.pipe(res)
}

// Decides which open page answers a comment: each comment goes to one page only. The main page may always
// take it; of the canvas pages only the longest-open one still polling may, so two never talk over each other.
const canvasAliveMs = 5000
export const createCommentClaims = () => {
  const canvases = new Map<string, number>()
  const claimed = new Set<string>()
  return {
    sawCanvas: (page: string, now: number) => {
      for (const [id, at] of canvases) if (now - at > canvasAliveMs) canvases.delete(id)
      canvases.set(page, now)
    },
    claim: (comment: string, page: string, canvas: boolean, now: number) => {
      if (claimed.has(comment)) return false
      if (canvas && [...canvases].find(([, at]) => now - at <= canvasAliveMs)?.[0] !== page) return false
      claimed.add(comment)
      return true
    },
  }
}

// The server only persists what the client sends. Defaults and clamping live in
// src/lib/normalize.ts, which runs on every read, so there is a single source of truth.
function frontendStatePlugin(): Plugin {
  const emptySession = () => ({ version: 0, session: null, messages: [], updatedAt: 0 })

  const handleSettings = async (req: IncomingMessage, res: ServerResponse) => {
    const profile = profileFromUrl(req.url)
    const filePath = stateFilePath('frontend-settings', profile)
    const landscapePath = stateFilePath('frontend-settings', 'landscape')
    const readSettings = () => {
      const landscape = readJsonFile<JsonObject>(landscapePath, {})
      return profile === 'portrait'
        ? withSharedName(readJsonFile<JsonObject>(filePath, portraitSeed(landscape)), landscape)
        : landscape
    }
    if (req.method === 'GET') return sendJson(res, 200, readSettings())
    if (req.method !== 'PUT' && req.method !== 'PATCH') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    try {
      const parsed = JSON.parse(await readRequestBody(req)) as unknown
      if (!isPlainObject(parsed)) return sendJson(res, 400, { ok: false, error: 'JSON object required' })
      const next = req.method === 'PUT' ? parsed : mergePatch(readSettings(), parsed)
      writeJsonFile(filePath, next)
      if (profile === 'portrait' && 'avatarName' in parsed) {
        writeJsonFile(landscapePath, withSharedName(readJsonFile<JsonObject>(landscapePath, {}), next))
      }
      sendJson(res, 200, next)
    } catch (error) {
      sendJson(res, 400, { ok: false, error: errorMessage(error) })
    }
  }

  const handlePortraitTransform = async (req: IncomingMessage, res: ServerResponse) => {
    const profile = profileFromUrl(req.url)
    const filePath = stateFilePath('portrait-transform', profile)
    // Portrait starts at 2x: the 512px avatar would look small on a 1920px tall canvas.
    const defaults = { offset: { x: 0, y: 0 }, scale: profile === 'portrait' ? 2 : 1 }
    if (req.method === 'GET') return sendJson(res, 200, readJsonFile<JsonObject>(filePath, defaults))
    if (req.method !== 'PUT') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    try {
      const parsed = JSON.parse(await readRequestBody(req)) as unknown
      if (!isPlainObject(parsed)) return sendJson(res, 400, { ok: false, error: 'JSON object required' })
      writeJsonFile(filePath, parsed)
      sendJson(res, 200, parsed)
    } catch (error) {
      sendJson(res, 400, { ok: false, error: errorMessage(error) })
    }
  }

  const handleOrientation = async (req: IncomingMessage, res: ServerResponse) => {
    if (req.method === 'GET') return sendJson(res, 200, readJsonFile(canvasOrientationPath, { orientation: 'landscape' }))
    if (req.method !== 'PUT') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    try {
      const { orientation } = JSON.parse(await readRequestBody(req)) as { orientation?: unknown }
      if (orientation !== 'landscape' && orientation !== 'portrait') throw new Error('orientation must be landscape or portrait')
      writeJsonFile(canvasOrientationPath, { orientation })
      sendJson(res, 200, { orientation })
    } catch (error) {
      sendJson(res, 400, { ok: false, error: errorMessage(error) })
    }
  }

  const handleCurrentSession = async (req: IncomingMessage, res: ServerResponse) => {
    if (req.method === 'GET') return sendJson(res, 200, readJsonFile(currentSessionPath, emptySession()))
    if (req.method === 'DELETE') {
      const payload = { version: Date.now(), session: null, messages: [], updatedAt: Date.now() }
      writeJsonFile(currentSessionPath, payload)
      return sendJson(res, 200, payload)
    }
    if (req.method !== 'PUT') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    try {
      const parsed = JSON.parse(await readRequestBody(req)) as { session?: { session_id?: unknown } | null; messages?: unknown }
      // session === null is the "comment sent, reply pending" state; otherwise a session id is required.
      if (parsed.session !== null && typeof parsed.session?.session_id !== 'string') {
        return sendJson(res, 400, { ok: false, error: 'session.session_id is required (or pass null for pending state)' })
      }
      const payload = {
        version: Date.now(),
        session: parsed.session ?? null,
        messages: Array.isArray(parsed.messages) ? parsed.messages : [],
        updatedAt: Date.now(),
      }
      writeJsonFile(currentSessionPath, payload)
      sendJson(res, 200, payload)
    } catch (error) {
      sendJson(res, 400, { ok: false, error: errorMessage(error) })
    }
  }

  const commentClaims = createCommentClaims()
  const handleClaimComment = async (req: IncomingMessage, res: ServerResponse) => {
    if (req.method !== 'POST') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    try {
      const { id, page, canvas } = JSON.parse(await readRequestBody(req)) as { id?: unknown; page?: unknown; canvas?: unknown }
      if (typeof id !== 'string' || typeof page !== 'string') throw new Error('id and page are required')
      sendJson(res, 200, { granted: commentClaims.claim(id, page, canvas === true, Date.now()) })
    } catch (error) {
      sendJson(res, 400, { ok: false, error: errorMessage(error) })
    }
  }

  const handleLatestComment = (req: IncomingMessage, res: ServerResponse) => {
    if (req.method !== 'GET') return sendJson(res, 405, { ok: false, error: 'Method not allowed' })
    const canvas = new URL(req.url ?? '/', 'http://127.0.0.1').searchParams.get('canvas')
    if (canvas) commentClaims.sawCanvas(canvas, Date.now())
    try {
      const comment = existsSync(broadcastLatestCommentPath)
        ? JSON.parse(readFileSync(broadcastLatestCommentPath, 'utf8'))
        : null
      sendJson(res, 200, { ok: true, comment })
    } catch (error) {
      sendJson(res, 500, { ok: false, error: errorMessage(error) })
    }
  }

  const routes: Record<string, (req: IncomingMessage, res: ServerResponse) => unknown> = {
    '/frontend/settings': handleSettings,
    '/frontend/portrait-transform': handlePortraitTransform,
    '/frontend/orientation': handleOrientation,
    '/frontend/current-session': handleCurrentSession,
    '/frontend/bgm': handleBgm,
    '/broadcast/latest-comment': handleLatestComment,
    '/broadcast/claim': handleClaimComment,
  }

  const serve = (req: IncomingMessage, res: ServerResponse) => {
    const handler = routes[req.url?.split('?')[0] ?? '']
    if (!handler) return false
    void handler(req, res)
    return true
  }

  return {
    name: 'frontend-state',
    configureServer(server: ViteDevServer) {
      server.middlewares.use((req, res, next) => {
        if (!serve(req, res)) next()
      })
    },
    configurePreviewServer(server: PreviewServer) {
      server.middlewares.use((req, res, next) => {
        if (!serve(req, res)) next()
      })
    },
  }
}

// Backend origins; override with FACE_REACT_URL / BRAIN_URL to point at another host.
const faceReactUrl = process.env.FACE_REACT_URL ?? 'http://127.0.0.1:7861'
const brainUrl = process.env.BRAIN_URL ?? 'http://127.0.0.1:8765'

// Face frames are proxied 30-40 times per second. Without a keep-alive agent every request
// opens and closes a TCP connection and the closed side keeps a TIME_WAIT entry for 2 minutes,
// which exhausts Windows' dynamic ports (net::ERR_NO_BUFFER_SPACE, 502s).
const upstreamAgent = new http.Agent({
  keepAlive: true,
  keepAliveMsecs: 30_000,
  maxSockets: 64,
  maxFreeSockets: 16,
})

// If the upstream dies mid-response, http-proxy leaves the browser side open; close it so
// the caller sees the failure and can retry.
const closeOnUpstreamAbort: ProxyOptions['configure'] = (proxy) => {
  proxy.on('proxyRes', (proxyRes, _req, res) => {
    proxyRes.on('close', () => {
      if (!proxyRes.complete) res.destroy()
    })
  })
}

// proxyTimeout: a backend restart must not leave browser fetches hanging forever.
const viaKeepAlive = (target: string) => ({
  target, agent: upstreamAgent, proxyTimeout: 120_000, configure: closeOnUpstreamAbort,
})

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), frontendStatePlugin()],
  cacheDir: process.env.VITE_CACHE_DIR || 'node_modules/.vite',
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/chat': viaKeepAlive(faceReactUrl),
      '/speech': viaKeepAlive(faceReactUrl),
      '/idle': viaKeepAlive(faceReactUrl),
      '/expression': viaKeepAlive(faceReactUrl),
      '/health': viaKeepAlive(faceReactUrl),
      '/tts': viaKeepAlive(faceReactUrl),
      '/prohibited_terms': viaKeepAlive(faceReactUrl),
      '/viewers': viaKeepAlive(faceReactUrl),
      '/debug': viaKeepAlive(faceReactUrl),
      '/face': viaKeepAlive(faceReactUrl),
      '/api': viaKeepAlive(brainUrl),
    },
    // tmp/ holds runtime state written by the middleware above; watching it would restart vite.
    watch: { ignored: ['**/tmp/**'] },
  },
})
