/** Resize a source_url from Unsplash for thumbnail display. */
export function thumbUrl(sourceUrl, width = 400) {
  if (!sourceUrl) return '';
  try {
    const url = new URL(sourceUrl);
    url.searchParams.set('w', String(width));
    url.searchParams.set('q', '75');
    url.searchParams.set('fm', 'jpg');
    url.searchParams.set('fit', 'crop');
    return url.toString();
  } catch {
    return sourceUrl;
  }
}

/** Format a 0–1 similarity score as a percentage string. */
export function fmtScore(score) {
  return `${(score * 100).toFixed(1)}%`;
}

/** Format milliseconds with one decimal. */
export function fmtMs(ms) {
  return `${ms.toFixed(1)} ms`;
}
