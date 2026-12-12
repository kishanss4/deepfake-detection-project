// The engraved line-work: everything here is drawn from formulas, the way
// banknote ornaments are.

import { useId, useMemo } from 'react';
import { engrave, inMask, MASK } from './portrait.js';

const TAU = Math.PI * 2;

function closedPath(radius, steps = 360) {
  let d = '';
  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) * TAU;
    const r = radius(t);
    d += `${i ? 'L' : 'M'}${(r * Math.cos(t)).toFixed(2)} ${(r * Math.sin(t)).toFixed(2)}`;
  }
  return `${d}Z`;
}

/**
 * A guilloche rosette computed from a SHA-256. The same file always gives the
 * same rosette, and one changed byte gives another, so two printed case files
 * can be compared at a glance.
 */
export function Rosette({ hash, className = '', title }) {
  const bands = useMemo(() => {
    const bytes = hash?.match(/../g)?.map((h) => parseInt(h, 16)) ?? Array.from({ length: 32 }, (_, i) => (i * 73 + 41) % 256);
    const at = (i) => bytes[i % bytes.length] / 255;
    return [0, 1, 2, 3].map((band) => {
      const k = band * 7;
      const petals = 5 + Math.round(at(k) * 13) + band * 2;
      const inner = 14 + band * 20;
      const swing = 6 + at(k + 1) * 9;
      const second = 2 + Math.round(at(k + 2) * 5);
      const lines = 7 + Math.round(at(k + 3) * 4);
      const turn = at(k + 4) * TAU;
      return Array.from({ length: lines }, (_, i) => {
        const phase = (i / lines) * TAU;
        return closedPath((t) => inner + swing * Math.sin(petals * t + phase + turn) + 3.2 * Math.cos(second * petals * t - phase * 2) + i * 0.9);
      }).join('');
    });
  }, [hash]);
  return (
    <svg className={`rosette ${className}`} viewBox="-104 -104 208 208" role={title ? 'img' : undefined} aria-label={title} aria-hidden={title ? undefined : true}>
      {bands.map((d, i) => <path key={i} d={d} className={i % 2 ? 'engrave-b' : 'engrave-a'} />)}
    </svg>
  );
}

/** A band of interlaced waves, used where a page would otherwise draw a rule. */
export function Guilloche({ className = '' }) {
  const id = useId();
  const d = useMemo(() => {
    const width = 120;
    let path = '';
    for (let line = 0; line < 9; line++) {
      const phase = (line / 9) * TAU;
      for (let x = 0; x <= width; x += 2) {
        const t = (x / width) * TAU;
        const y = 12 + 9 * Math.sin(t * 2 + phase) * Math.cos(t + phase / 2);
        path += `${x ? 'L' : 'M'}${x} ${y.toFixed(2)}`;
      }
    }
    return path;
  }, []);
  return (
    <svg className={`guilloche ${className}`} aria-hidden="true" height="24" width="100%">
      <defs>
        <pattern id={id} width="120" height="24" patternUnits="userSpaceOnUse"><path d={d} className="engrave-a" /></pattern>
      </defs>
      <rect width="100%" height="24" fill={`url(#${id})`} />
    </svg>
  );
}

/** Security fibres: dull threads by day, fluorescent under the lamp. */
export function Fibres({ count = 70, seed = 7 }) {
  const fibres = useMemo(() => {
    let state = seed;
    const random = () => {
      state = (state * 16807) % 2147483647;
      return state / 2147483647;
    };
    return Array.from({ length: count }, () => {
      const [x, y, a, length, bend] = [random() * 1600, random() * 1000, random() * TAU, 14 + random() * 26, (random() - 0.5) * 22];
      const [dx, dy] = [Math.cos(a) * length, Math.sin(a) * length];
      return { d: `M${x} ${y}q${dx / 2 - (dy / length) * bend} ${dy / 2 + (dx / length) * bend} ${dx} ${dy}`, colour: Math.floor(random() * 4) };
    });
  }, [count, seed]);
  return (
    <svg className="fibres" viewBox="0 0 1600 1000" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      {fibres.map((f, i) => <path key={i} d={f.d} className={`fibre-${f.colour}`} />)}
    </svg>
  );
}

/** Reads as a hairline until you lean in: banknotes do this too. */
export function Microprint({ children }) {
  return <div className="microprint" aria-hidden="true">{`${children} `.repeat(Math.ceil(700 / (String(children).length + 1)))}</div>;
}

/**
 * Keeps the lamp position in CSS variables, measured from the element itself or
 * from a descendant, so the lamp can already approach from outside of it.
 */
export function lampHandlers(selector) {
  const move = (event) => {
    const lit = selector ? event.currentTarget.querySelector(selector) : event.currentTarget;
    const box = lit.getBoundingClientRect();
    lit.style.setProperty('--lamp-x', `${event.clientX - box.left}px`);
    lit.style.setProperty('--lamp-y', `${event.clientY - box.top}px`);
  };
  return { onPointerMove: move, onPointerDown: move };
}

const inFrame = (x, y) => (x / 0.98) ** 2 + (y / 1.23) ** 2 < 1;

/**
 * The note on the start page. By daylight an ordinary engraved portrait; under
 * the lamp it turns out that the face was cut by another hand.
 */
export function Note() {
  const art = useMemo(() => ({
    day: engrave({ keep: inFrame }),
    head: engrave({ glow: true, keep: (x, y) => inFrame(x, y) && !inMask(x, y) }),
    face: engrave({ glow: true, vertical: true, keep: inMask }),
  }), []);
  const oval = <ellipse rx="101" ry="126" className="note-oval" />;
  return (
    <div className="note" aria-hidden="true">
      <div className="note-side note-day">
        <Guilloche />
        <svg viewBox="-104 -130 208 260" className="note-portrait"><path d={art.day} className="ink-main" />{oval}</svg>
        <Rosette className="note-rosette" />
        <Microprint>what you see is not always what was there</Microprint>
        <Guilloche />
      </div>
      <div className="note-side note-uv">
        <Guilloche />
        <svg viewBox="-104 -130 208 260" className="note-portrait">
          <path d={art.head} className="ink-main" />
          <path d={art.face} className="ink-alien" />
          <ellipse cx={MASK.cx * 100} cy={MASK.cy * 100 - 2} rx={MASK.rx * 100 + 2.5} ry={MASK.ry * 100 + 2.5} className="seam" />
          {oval}
        </svg>
        <Rosette className="note-rosette" />
        <Fibres count={46} seed={23} />
        <Microprint>this face was put here by someone else</Microprint>
        <Guilloche />
      </div>
    </div>
  );
}
