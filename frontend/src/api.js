/**
 * Imbed API client
 * Talks to the FastAPI backend at VITE_API_URL (defaults to localhost:8000)
 */

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

/** @param {Response} res */
async function handleResponse(res) {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      msg = body.detail || JSON.stringify(body);
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

/**
 * Text query search.
 * @param {string} query
 * @param {'siglip'|'openclip'|'both'} model
 * @param {number} limit
 */
export async function searchText(query, model = 'both', limit = 20) {
  const res = await fetch(`${BASE_URL}/search/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, model, limit }),
  });
  return handleResponse(res);
}

/**
 * Reverse image search.
 * @param {File} file
 * @param {'siglip'|'openclip'|'both'} model
 * @param {number} limit
 */
export async function searchImage(file, model = 'both', limit = 20) {
  const form = new FormData();
  form.append('file', file);
  const url = new URL(`${BASE_URL}/search/image`);
  url.searchParams.set('model', model);
  url.searchParams.set('limit', String(limit));
  const res = await fetch(url.toString(), { method: 'POST', body: form });
  return handleResponse(res);
}

/** Health check */
export async function healthCheck() {
  const res = await fetch(`${BASE_URL}/health`);
  return handleResponse(res);
}
