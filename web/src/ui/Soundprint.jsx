// The recording under the lamp: its sound drawn over time (low notes at the
// bottom), and above it a UV copy that glows over the stretches that sound
// synthesised. The lamp follows the pointer, as on pictures.

import { useEffect, useMemo, useRef, useState } from 'react';
import { voiceStretches } from '../lib/examine.js';
import { LEANING, UNLIKELY } from '../lib/verdict.js';
import { clock, RATE, WINDOW } from '../lib/voice.js';
import { lampHandlers } from './engraving.jsx';
import { percent } from './parts.jsx';

const SPAN = WINDOW / RATE;
const DAY = [[15, 31, 28], [223, 233, 227]]; // specimen background to paper
const UV = [[28, 17, 80], [123, 92, 255]];
const GLOW = [214, 255, 92];
const mix = (a, b, t) => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t));

/** How strongly each column glows: the most suspicious stretch that covers it. */
function glowColumns(columns, duration, stretches) {
  const out = new Float32Array(columns);
  for (const s of stretches) {
    const g = Math.max(0, (s.p - UNLIKELY) / (1 - UNLIKELY)) ** 1.4;
    const from = Math.max(0, Math.floor((s.start / duration) * columns));
    const to = Math.min(columns, Math.ceil(((s.start + SPAN) / duration) * columns));
    for (let c = from; c < to; c++) out[c] = Math.max(out[c], g);
  }
  return out;
}

function paint(canvas, { columns, bins, data }, glow) {
  canvas.width = columns;
  canvas.height = bins;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(columns, bins);
  const [low, high] = glow ? UV : DAY;
  for (let c = 0; c < columns; c++) {
    const g = glow ? glow[c] : 0;
    for (let b = 0; b < bins; b++) {
      const v = (data[c * bins + b] / 255) ** 1.6;
      const rgb = g ? mix(mix(low, high, v), GLOW, g * (0.25 + 0.75 * v)) : mix(low, high, v);
      image.data.set([rgb[0], rgb[1], rgb[2], 255], ((bins - 1 - b) * columns + c) * 4);
    }
  }
  ctx.putImageData(image, 0, 0);
}

/**
 * @param voice  raw.voice of the examination: duration, drawing, windows, done
 * @param url    the recording, to play it; leave out for the sound of a video
 */
export function Soundprint({ voice, calibration, url = null, busy = false, className = 'stage', label = 'The recording you dropped' }) {
  const [flood, setFlood] = useState(false);
  const [at, setAt] = useState(0);
  const day = useRef(null);
  const uv = useRef(null);
  const audio = useRef(null);
  const drawing = voice?.drawing;
  const duration = Math.max(voice?.duration ?? 0, 1e-3);
  const stretches = useMemo(() => (voice?.done && calibration ? voiceStretches(voice, calibration) : []), [voice, calibration]);
  const ready = stretches.length > 0;

  useEffect(() => {
    if (drawing && day.current) paint(day.current, drawing, null);
  }, [drawing]);
  useEffect(() => {
    if (drawing && uv.current && ready) paint(uv.current, drawing, glowColumns(drawing.columns, duration, stretches));
  }, [drawing, duration, stretches, ready]);

  const play = (seconds) => {
    if (!audio.current) return;
    audio.current.currentTime = seconds;
    audio.current.play().catch(() => {}); // a browser may refuse to play without a gesture it counts
  };
  const pick = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    play(((event.clientX - box.left) / box.width) * duration);
  };

  return (
    <section className={`${className} sound`} aria-label={label}>
      <div
        className={`specimen sound-specimen ${flood ? 'is-flooded' : ''} ${ready ? 'has-uv' : ''} ${url ? 'is-playable' : ''}`}
        {...lampHandlers()}
        onClick={url ? pick : undefined}
      >
        <canvas ref={day} className="sound-day" aria-hidden="true" />
        <canvas ref={uv} className="uv-copy" aria-hidden="true" />
        {url && <span className="playhead" style={{ left: `${Math.min(1, at) * 100}%` }} aria-hidden="true" />}
        {busy && <div className="scan" aria-hidden="true" />}
      </div>
      <div className="sound-axis" aria-hidden="true">
        <span>0:00</span>
        <span>{clock(duration / 2)}</span>
        <span>{clock(duration)}</span>
      </div>
      {ready && (
        <ol className="stretches" aria-label="Stretches the model judged, 4 seconds each">
          {stretches.map((s) => {
            const words = `${clock(s.start)} to ${clock(Math.min(duration, s.start + SPAN))}: ${percent(s.p)}`;
            const style = { '--at': Math.min(duration, s.start + SPAN / 2) / duration, '--p': s.p };
            return (
              <li key={s.start} style={style} className={s.p >= LEANING ? 'is-suspect' : undefined}>
                {url ? (
                  <button type="button" aria-label={`Play from ${words}`} title={words} onClick={() => play(s.start)}><i /></button>
                ) : (
                  <span title={words}><i /><span className="visually-hidden">{words}</span></span>
                )}
              </li>
            );
          })}
        </ol>
      )}
      {url && (
        // eslint-disable-next-line jsx-a11y/media-has-caption -- the recording is the evidence; there is no transcript
        <audio ref={audio} className="player" controls preload="metadata" src={url} onTimeUpdate={(e) => setAt(e.currentTarget.currentTime / duration)} />
      )}
      <div className="stage-bar">
        <p>
          {ready
            ? 'Move the lamp over the sound. It glows where the voice sounds synthesised; the bars show each stretch judged.'
            : voice?.done ? 'There is no speech here for the lamp to show.' : 'The lamp warms up while the voice is judged.'}
        </p>
        <button type="button" className="button" aria-pressed={flood} disabled={!ready} onClick={() => setFlood(!flood)}>
          {flood ? 'Use the lamp' : 'Light it all up'}
        </button>
      </div>
    </section>
  );
}
