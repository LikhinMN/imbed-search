import { useState, useRef, useCallback } from 'react';

const UploadIcon = () => (
  <svg width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
    <polyline points="17 8 12 3 7 8"/>
    <line x1="12" y1="3" x2="12" y2="15"/>
  </svg>
);

/**
 * File upload dropzone.
 * Props:
 *   onFile(file: File) — called when a file is selected or dropped
 *   accept — MIME types string, default "image/*"
 */
export function DropZone({ onFile, accept = 'image/*' }) {
  const inputRef = useRef(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [fileName, setFileName] = useState(null);

  const handleFile = useCallback((file) => {
    if (!file) return;
    setFileName(file.name);
    onFile(file);
  }, [onFile]);

  const onDragOver = (e) => { e.preventDefault(); setIsDragOver(true); };
  const onDragLeave = () => setIsDragOver(false);
  const onDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  return (
    <div
      className={`upload-zone${isDragOver ? ' drag-over' : ''}`}
      onClick={() => inputRef.current?.click()}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
      aria-label="Upload an image for reverse image search"
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        style={{ display: 'none' }}
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
      <UploadIcon />
      {fileName ? (
        <>
          <span style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>Searching with:</span>
          <span className="file-name">{fileName}</span>
        </>
      ) : (
        <span>Drop an image here, or <strong style={{ color: 'var(--accent-violet)' }}>click to upload</strong></span>
      )}
    </div>
  );
}
