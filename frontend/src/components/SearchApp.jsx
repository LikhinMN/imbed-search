import { useState, useCallback, useRef } from 'react';
import { searchText, searchImage } from '../api';
import { ImageGrid, SkeletonGrid } from './ImageGrid';
import { DropZone } from './DropZone';
import { fmtMs } from '../utils';

// ── Icons ──────────────────────────────────────────────────────────────────
const SearchIcon = () => (
  <svg width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2.5" viewBox="0 0 24 24">
    <circle cx="11" cy="11" r="8"/>
    <path d="m21 21-4.35-4.35"/>
  </svg>
);
const ErrorIcon = () => (
  <svg width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
    <circle cx="12" cy="12" r="10"/>
    <line x1="12" y1="8" x2="12" y2="12"/>
    <line x1="12" y1="16" x2="12.01" y2="16"/>
  </svg>
);
const GhostIcon = () => (
  <svg width="64" height="64" fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24">
    <path d="M9 10h.01M15 10h.01M12 2a9 9 0 0 1 9 9v7l-3-3-2 2-2-2-2 2-2-2-3 3v-7a9 9 0 0 1 9-9Z"/>
  </svg>
);

// ── Model toggle ───────────────────────────────────────────────────────────
const MODELS = [
  { id: 'siglip',  label: 'SigLIP' },
  { id: 'openclip', label: 'OpenCLIP' },
  { id: 'both',    label: 'Compare both' },
];

function ModelToggle({ value, onChange }) {
  return (
    <div className="model-toggle">
      <span className="model-label">Model</span>
      <div className="toggle-group" role="group" aria-label="Select embedding model">
        {MODELS.map((m) => (
          <button
            key={m.id}
            className={`toggle-btn${value === m.id ? ' active' : ''}`}
            onClick={() => onChange(m.id)}
            aria-pressed={value === m.id}
          >
            {m.label}
          </button>
        ))}
      </div>
    </div>
  );
}

// ── Status bar ─────────────────────────────────────────────────────────────
function StatusBar({ count, embedding_ms, search_ms }) {
  return (
    <div className="status-bar">
      <div className="status-count">
        Found <strong>{count}</strong> result{count !== 1 ? 's' : ''}
      </div>
      <div className="latency-badges">
        <div className="badge">Embed <span>{fmtMs(embedding_ms)}</span></div>
        <div className="badge">Search <span>{fmtMs(search_ms)}</span></div>
      </div>
    </div>
  );
}

// ── Compare column ─────────────────────────────────────────────────────────
function CompareColumn({ modelKey, results, embedding_ms, search_ms }) {
  return (
    <div>
      <div className="compare-col-header">
        <span className={`model-pill ${modelKey}`}>
          {modelKey === 'siglip' ? 'SigLIP' : 'OpenCLIP'}
        </span>
        <div className="latency-badges">
          <div className="badge">Embed <span>{fmtMs(embedding_ms)}</span></div>
          <div className="badge">Search <span>{fmtMs(search_ms)}</span></div>
        </div>
      </div>
      <ImageGrid results={results} narrow />
    </div>
  );
}

// ── Main SearchApp component ───────────────────────────────────────────────
export default function SearchApp() {
  const [searchMode, setSearchMode] = useState('text'); // 'text' | 'image'
  const [query, setQuery]           = useState('');
  const [imageFile, setImageFile]   = useState(null);
  const [model, setModel]           = useState('both');
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState(null);
  const [data, setData]             = useState(null);      // last API response

  const inputRef = useRef(null);

  const runSearch = useCallback(async () => {
    if (searchMode === 'text' && !query.trim()) return;
    if (searchMode === 'image' && !imageFile) return;

    setLoading(true);
    setError(null);
    setData(null);

    try {
      const result =
        searchMode === 'text'
          ? await searchText(query.trim(), model, 20)
          : await searchImage(imageFile, model, 20);
      setData(result);
    } catch (err) {
      setError(err.message || 'Search failed. Is the backend running?');
    } finally {
      setLoading(false);
    }
  }, [searchMode, query, imageFile, model]);

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') runSearch();
  };

  // Determine result mode
  const isBoth = data?.model === 'both';

  return (
    <>
      {/* ── Hero ─────────────────────────────────────────────────────── */}
      <section className="hero">
        <h1 className="hero-title">
          Search images with <span>AI embeddings</span>
        </h1>
        <p className="hero-subtitle">
          Find visually and semantically similar photos using SigLIP or OpenCLIP.
          Compare both models side by side.
        </p>

        {/* ── Mode tabs ───────────────────────────────────────────────── */}
        <div className="tabs" style={{ marginBottom: '1.5rem' }}>
          {['text', 'image'].map((m) => (
            <button
              key={m}
              className={`tab-btn${searchMode === m ? ' active' : ''}`}
              onClick={() => setSearchMode(m)}
            >
              {m === 'text' ? '🔤 Text search' : '🖼  Image search'}
            </button>
          ))}
        </div>

        {/* ── Search panel ────────────────────────────────────────────── */}
        <div className="search-panel">
          {searchMode === 'text' ? (
            <div className="search-input-row">
              <input
                ref={inputRef}
                className="search-input"
                type="text"
                placeholder="e.g. sunset over mountains, golden hour…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleKeyDown}
                id="text-query-input"
                aria-label="Text search query"
                autoFocus
              />
              <button
                className="search-btn"
                onClick={runSearch}
                disabled={loading || !query.trim()}
                id="search-submit-btn"
                aria-label="Run search"
              >
                <SearchIcon />
                {loading ? 'Searching…' : 'Search'}
              </button>
            </div>
          ) : (
            <>
              <DropZone onFile={setImageFile} />
              {imageFile && (
                <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                  <button
                    className="search-btn"
                    onClick={runSearch}
                    disabled={loading}
                    id="image-search-btn"
                  >
                    <SearchIcon />
                    {loading ? 'Searching…' : 'Find similar'}
                  </button>
                </div>
              )}
            </>
          )}

          {/* ── Model toggle ─────────────────────────────────────────── */}
          <ModelToggle value={model} onChange={setModel} />
        </div>
      </section>

      {/* ── Results ──────────────────────────────────────────────────── */}
      <main className="main">
        {/* Error banner */}
        {error && (
          <div className="error-banner" role="alert">
            <ErrorIcon />
            <span>{error}</span>
          </div>
        )}

        {/* Loading skeletons */}
        {loading && <SkeletonGrid count={isBoth || model === 'both' ? 16 : 12} />}

        {/* Results */}
        {!loading && data && (
          <>
            {isBoth ? (
              <>
                <div className="status-bar" style={{ marginBottom: '1.5rem' }}>
                  <div style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
                    Comparing <strong style={{ color: 'var(--text-primary)' }}>SigLIP</strong> vs <strong style={{ color: 'var(--text-primary)' }}>OpenCLIP</strong>
                  </div>
                  <div className="latency-badges">
                    <div className="badge">Embed <span>{fmtMs(data.embedding_ms)}</span></div>
                    <div className="badge">Search <span>{fmtMs(data.search_ms)}</span></div>
                  </div>
                </div>
                <div className="compare-layout">
                  <CompareColumn
                    modelKey="siglip"
                    results={data.both?.siglip || []}
                    embedding_ms={data.embedding_ms}
                    search_ms={data.search_ms}
                  />
                  <CompareColumn
                    modelKey="openclip"
                    results={data.both?.openclip || []}
                    embedding_ms={data.embedding_ms}
                    search_ms={data.search_ms}
                  />
                </div>
              </>
            ) : (
              <>
                <StatusBar
                  count={(data.results || []).length}
                  embedding_ms={data.embedding_ms}
                  search_ms={data.search_ms}
                />
                {data.results?.length ? (
                  <ImageGrid results={data.results} />
                ) : (
                  <EmptyState message="No results found. Try a different query." />
                )}
              </>
            )}
          </>
        )}

        {/* Initial empty state */}
        {!loading && !data && !error && (
          <div className="empty-state">
            <GhostIcon />
            <h3>Start searching</h3>
            <p>Type a text query or upload an image above to find visually similar photos from the Unsplash dataset.</p>
          </div>
        )}
      </main>
    </>
  );
}

function EmptyState({ message }) {
  return (
    <div className="empty-state">
      <GhostIcon />
      <h3>No results</h3>
      <p>{message}</p>
    </div>
  );
}
