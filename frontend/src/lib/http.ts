// Tiny fetch-JSON helper shared across the frontend, extracted from App.tsx.

import { frontendStateProfileQuery } from '../constants'

export async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = data?.detail ?? data?.error ?? response.statusText
    throw new Error(String(detail))
  }
  return data as T
}

// サーバ永続化される設定 2 種は縦横でプロファイルを分ける (vite.config.ts 側で別ファイル)。
export function frontendStateUrl(path: '/frontend/settings' | '/frontend/portrait-transform'): string {
  return path + frontendStateProfileQuery
}
