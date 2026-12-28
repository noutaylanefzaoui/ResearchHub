export const SESSION_KEY = 'researchhub.session'
export const MODES = [
  ['auto', 'Smart recommendation'],
  ['popularity', 'Popularity'],
  ['content', 'Content-based'],
  ['collaborative', 'Collaborative filtering'],
  ['hybrid', 'Hybrid'],
  ['diverse', 'Hybrid + diversity (MMR)'],
]
export const modeLabel = mode => MODES.find(([key]) => key === mode)?.[1] ?? mode
export const sourceLabel = source => ({
  popularity: 'Popularity', content: 'Content-based', collaborative: 'Collaborative',
  hybrid: 'Hybrid', content_only_fallback: 'Content fallback',
  collaborative_only_fallback: 'Collaborative fallback', popularity_fallback: 'Popularity fallback',
}[source] ?? source)

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message)
    this.status = status
  }
}

export async function api(path, { token, method = 'GET', body, signal } = {}) {
  let response
  try {
    response = await fetch(path, {
      method, signal, cache: 'no-store',
      headers: {
        ...(token ? { Authorization: 'Bearer ' + token } : {}),
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new ApiError('Cannot reach ResearchHub. Check that the backend is running.')
  }
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    if (response.status === 401 && token && sessionStorage.getItem(SESSION_KEY) === token) {
      window.dispatchEvent(new Event('researchhub:expired'))
    }
    const message = Array.isArray(data?.detail)
      ? data.detail.map(err => (err.loc?.at(-1) ?? 'Input') + ': ' + err.msg).join(' · ')
      : typeof data?.detail === 'string' ? data.detail
      : response.status === 503 ? 'The dataset and model are not ready. Follow the backend setup instructions.'
      : 'The request could not be completed. Please try again.'
    throw new ApiError(message, response.status)
  }
  if (data === null) throw new ApiError('Unexpected API response. Check that the backend is running.')
  return data
}

export function query(path, params) {
  const entries = Object.entries(params).filter(([, value]) => value !== '' && value !== null && value !== undefined)
  return path + (entries.length ? '?' + new URLSearchParams(entries) : '')
}
