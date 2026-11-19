// Viewer info browser (settings screen) CRUD state, modeled on useDictionary.ts.
// viewers.db (Face-react) の視聴者一覧を表示し、呼び名と登録フラグを編集する。

import { useCallback, useState } from 'react'
import { requestJson } from '../lib/http'
import type { ViewerRecord, ViewersPayload } from '../types'

// 行キー (platform + user_id) — React key と編集ドラフトの識別に使う
export function viewerKey(viewer: Pick<ViewerRecord, 'platform' | 'user_id'>): string {
  return `${viewer.platform}/${viewer.user_id}`
}

export function useViewers() {
  const [viewers, setViewers] = useState<ViewerRecord[]>([])
  // 行ごとの編集ドラフト (display_name / name_registered)。キーは viewerKey()。
  const [viewerDrafts, setViewerDrafts] = useState<Record<string, { display_name: string; name_registered: boolean }>>({})
  const [viewersStatus, setViewersStatus] = useState('')
  const [viewersSaving, setViewersSaving] = useState(false)
  const [viewersOpen, setViewersOpen] = useState(false)

  const loadViewers = useCallback(async () => {
    try {
      const payload = await requestJson<ViewersPayload>('/viewers')
      setViewers(payload.viewers)
      setViewerDrafts({})
      setViewersStatus(`Loaded (${payload.viewers.length})`)
    } catch (err) {
      setViewersStatus(err instanceof Error ? err.message : String(err))
    }
  }, [])

  const updateViewerDraft = useCallback((key: string, base: ViewerRecord, field: 'display_name' | 'name_registered', value: string | boolean) => {
    setViewerDrafts((drafts) => {
      const current = drafts[key] ?? {
        display_name: base.display_name ?? '',
        name_registered: Boolean(base.name_registered),
      }
      return { ...drafts, [key]: { ...current, [field]: value } }
    })
  }, [])

  const saveViewer = useCallback(async (viewer: ViewerRecord) => {
    const key = viewerKey(viewer)
    const draft = viewerDrafts[key]
    if (!draft) return
    setViewersSaving(true)
    setViewersStatus('')
    try {
      await requestJson<{ viewer: ViewerRecord }>(
        `/viewers/${encodeURIComponent(viewer.platform)}/${encodeURIComponent(viewer.user_id)}`,
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(draft),
        },
      )
      setViewersStatus(`Saved: ${draft.display_name || viewer.user_id}`)
      await loadViewers()
    } catch (err) {
      setViewersStatus(err instanceof Error ? err.message : String(err))
    } finally {
      setViewersSaving(false)
    }
  }, [loadViewers, viewerDrafts])

  const deleteViewer = useCallback(async (viewer: ViewerRecord) => {
    setViewersSaving(true)
    setViewersStatus('')
    try {
      await requestJson<{ deleted: boolean }>(
        `/viewers/${encodeURIComponent(viewer.platform)}/${encodeURIComponent(viewer.user_id)}`,
        { method: 'DELETE' },
      )
      setViewersStatus(`Deleted: ${viewer.display_name || viewer.user_id}`)
      await loadViewers()
    } catch (err) {
      setViewersStatus(err instanceof Error ? err.message : String(err))
    } finally {
      setViewersSaving(false)
    }
  }, [loadViewers])

  return {
    viewers, viewerDrafts, viewersStatus, viewersSaving,
    viewersOpen, setViewersOpen,
    loadViewers, updateViewerDraft, saveViewer, deleteViewer,
  }
}
