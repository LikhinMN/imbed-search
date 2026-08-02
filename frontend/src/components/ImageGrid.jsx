import { useState, useRef } from 'react';
import { thumbUrl, fmtScore } from '../utils';

/** Single image result card with hover overlay */
function ImageCard({ result }) {
  const [imgError, setImgError] = useState(false);
  const thumb = thumbUrl(result.source_url, 500);

  return (
    <div className="image-card" onClick={() => window.open(result.source_url, '_blank')}>
      {!imgError ? (
        <img
          src={thumb}
          alt={result.tags?.join(', ') || result.filename}
          loading="lazy"
          onError={() => setImgError(true)}
        />
      ) : (
        <div style={{ height: 160, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
          No preview
        </div>
      )}
      <div className="card-overlay">
        <div className="card-score">
          <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
            <circle cx="5" cy="5" r="4" fill="currentColor" opacity="0.7" />
          </svg>
          {fmtScore(result.score)}
        </div>
        {result.tags?.length > 0 && (
          <div className="card-tags">
            {result.tags.slice(0, 4).map((t, i) => (
              <span key={i} className="tag-chip">{t}</span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/** Masonry grid of image cards */
export function ImageGrid({ results, narrow = false }) {
  if (!results?.length) return null;
  return (
    <div className={`image-grid${narrow ? ' narrow' : ''}`}>
      {results.map((r) => (
        <ImageCard key={r.id} result={r} />
      ))}
    </div>
  );
}

/** Skeleton loading placeholders */
export function SkeletonGrid({ count = 12 }) {
  const heights = [200, 260, 180, 240, 200, 220, 180, 260, 200, 240, 180, 220];
  return (
    <div className="skeleton-grid">
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="skeleton-card" style={{ marginBottom: '1rem' }}>
          <div className="skeleton-img" style={{ height: heights[i % heights.length] }} />
        </div>
      ))}
    </div>
  );
}
