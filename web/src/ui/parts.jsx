// Small pieces shared by the pages.

import { useId, useRef, useState } from 'react';
import { CircleCheck, CircleDashed, CircleHelp, Minus, ShieldCheck, TriangleAlert } from 'lucide-react';
import { LEANING, LIKELY, UNLIKELY } from '../lib/verdict.js';

export const LEVELS = {
  proven: { tone: 'bad', icon: TriangleAlert },
  likely: { tone: 'bad', icon: TriangleAlert },
  leaning: { tone: 'warn', icon: TriangleAlert },
  unclear: { tone: 'warn', icon: CircleHelp },
  clear: { tone: 'good', icon: CircleCheck },
  captured: { tone: 'good', icon: ShieldCheck },
};

export const BASIS = {
  signed: 'Signed record',
  embedded: 'Hidden in the pixels',
  user: 'Checked by you',
  claimed: 'Claim in the file',
  statistical: 'Model estimate',
};

export function StatusMark({ evidence }) {
  const alarming = evidence.direction === 'generated' || evidence.direction === 'manipulated';
  const p = evidence.p;
  if (evidence.status === 'todo') return <CircleDashed className="mark mark-idle" size={20} aria-label="Not checked" />;
  if (evidence.status === 'skipped') return <Minus className="mark mark-idle" size={20} aria-label="Could not run" />;
  if (evidence.status === 'found' && alarming) {
    return <TriangleAlert className={`mark ${p === undefined || p >= LIKELY ? 'mark-bad' : 'mark-warn'}`} size={20} aria-label="Found something" />;
  }
  if (p > UNLIKELY) return <CircleHelp className="mark mark-warn" size={20} aria-label="Ambiguous" />;
  if (evidence.status === 'found' && evidence.direction === 'camera') return <ShieldCheck className="mark mark-good" size={20} aria-label="Supports a camera origin" />;
  if (evidence.status === 'found') return <CircleHelp className="mark mark-warn" size={20} aria-label="Needs a look" />;
  // Only a model that looked and found the file clean earns a tick. A missing
  // signature or watermark says nothing either way.
  if (p === undefined) return <Minus className="mark mark-idle" size={20} aria-label="Nothing found" />;
  return <CircleCheck className="mark mark-good" size={20} aria-label="No signs found" />;
}

/** Never claims certainty. */
export const percent = (p) => (p > 0.99 ? '>99%' : p < 0.01 ? '<1%' : `${Math.round(p * 100)}%`);

export const fileSize = (bytes) =>
  bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;

/**
 * The probability ruler: where each model stands between "camera" and
 * "generated", with the decision bands drawn underneath.
 */
export function Ruler({ readings }) {
  const spots = readings.filter((r) => typeof r.p === 'number').sort((a, b) => a.p - b.p);
  return (
    <figure className="ruler" style={{ '--rows': spots.length }}>
      <div className="ruler-bands" aria-hidden="true">
        <span style={{ width: `${UNLIKELY * 100}%` }} className="band-good">no signs</span>
        <span style={{ width: `${(LEANING - UNLIKELY) * 100}%` }} className="band-idle">inconclusive</span>
        <span style={{ width: `${(LIKELY - LEANING) * 100}%` }} className="band-warn">possible</span>
        <span style={{ width: `${(1 - LIKELY) * 100}%` }} className="band-bad" title="likely">likely</span>
      </div>
      <ul>
        {spots.map((r, row) => (
          <li key={r.title} style={{ '--at': r.p, '--row': row }} className={r.p > 0.62 ? 'flip' : undefined}>
            <span className="ruler-pin" aria-hidden="true" />
            <span className="ruler-label">{r.title} <b>{percent(r.p)}</b></span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

/** Big drop target that is also a file input, so it works by keyboard. */
export function DropZone({ onFiles, multiple = false, accept = 'image/*,video/*,audio/*', children, className = '' }) {
  const id = useId();
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  return (
    <div
      className={`drop ${over ? 'is-over' : ''} ${className}`}
      onDragEnter={(e) => { e.preventDefault(); depth.current += 1; setOver(true); }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={() => { depth.current -= 1; if (!depth.current) setOver(false); }}
      onDrop={(e) => {
        e.preventDefault();
        depth.current = 0;
        setOver(false);
        const files = [...e.dataTransfer.files];
        if (files.length) onFiles(multiple ? files : files.slice(0, 1));
      }}
    >
      {children}
      <input
        id={id} type="file" accept={accept} multiple={multiple} className="visually-hidden"
        onChange={(e) => { const files = [...e.target.files]; e.target.value = ''; if (files.length) onFiles(files); }}
      />
      <label htmlFor={id} className="button button-main">{multiple ? 'Choose files' : 'Choose a file'}</label>
    </div>
  );
}

export function Progress({ step, value }) {
  return (
    <div className="progress" role="status">
      <span>{step}</span>
      <progress max="1" value={value ?? undefined} aria-label={step} />
    </div>
  );
}

export function download(name, text, type = 'application/json') {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
