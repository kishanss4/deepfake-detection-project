// The specimen under the lamp: the picture as it is, and above it a UV copy that
// shows which regions the models reacted to. The lamp follows the pointer.

import { useEffect, useRef, useState } from 'react';
import { probability, UNLIKELY } from '../lib/verdict.js';
import { lampHandlers } from './engraving.jsx';
import { percent } from './parts.jsx';

/** Draws the UV copy: the picture in lamp light, glowing where patches look generated. */
function paintUv(canvas, source, frame, models) {
  const scale = Math.min(1, 1400 / Math.max(frame.width, frame.height));
  canvas.width = Math.round(frame.width * scale);
  canvas.height = Math.round(frame.height * scale);
  const ctx = canvas.getContext('2d');
  ctx.filter = 'grayscale(1) contrast(1.15) brightness(0.62)';
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  ctx.filter = 'none';
  ctx.globalCompositeOperation = 'color';
  ctx.fillStyle = '#4a2bff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const glow = new OffscreenCanvas(canvas.width, canvas.height);
  const g = glow.getContext('2d');
  g.imageSmoothingQuality = 'high';
  for (const view of frame.views) {
    if (!view.map) continue;
    const side = Math.sqrt(view.map.length);
    const cells = new ImageData(side, side);
    view.map.forEach((logit, i) => {
      const p = probability([logit], models.synthetic.mapCalibration ?? models.synthetic.calibration);
      cells.data.set([214, 255, 92, Math.round(225 * Math.max(0, (p - UNLIKELY) / (1 - UNLIKELY)) ** 1.4)], i * 4);
    });
    const small = new OffscreenCanvas(side, side);
    small.getContext('2d').putImageData(cells, 0, 0);
    const [x, y, w, h] = view.box ?? centreBox(frame);
    g.clearRect(x * scale, y * scale, w * scale, h * scale);
    g.drawImage(small, x * scale, y * scale, w * scale, h * scale);
  }
  ctx.globalCompositeOperation = 'screen';
  ctx.drawImage(glow, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
}

/** The centre square the single-view path looks at (synthetic.js: centreView). */
function centreBox({ width, height }) {
  const side = (Math.min(width, height) * 384) / 440;
  return [(width - side) / 2, (height - side) / 2, side, side];
}

export function Stage({ url, video, frame, thumb, models, busy }) {
  const [flood, setFlood] = useState(false);
  const [ready, setReady] = useState(false);
  const canvas = useRef(null);

  useEffect(() => {
    if (!frame || !models) return undefined;
    let live = true;
    const image = new Image();
    image.onload = () => {
      if (!live || !canvas.current) return;
      paintUv(canvas.current, image, frame, models);
      setReady(true);
    };
    image.src = video ? thumb : url;
    return () => { live = false; };
  }, [url, video, frame, thumb, models]);

  const faces = frame?.faces ?? [];
  return (
    <section className="stage" aria-label="The file you dropped">
      <div
        className={`specimen ${flood ? 'is-flooded' : ''} ${ready ? 'has-uv' : ''} ${busy ? 'is-busy' : ''}`}
        style={frame ? { aspectRatio: `${frame.width} / ${frame.height}` } : undefined}
        {...lampHandlers()}
      >
        {video ? <img src={thumb} alt="Selected frame of the video" hidden={!thumb} /> : <img src={url} alt="The picture you dropped" />}
        <canvas ref={canvas} className="uv-copy" aria-hidden="true" />
        {frame && faces.map((face, i) => {
          const p = models && probability([face.logit], models.face.calibration);
          const [x, y, w, h] = face.box;
          return (
            <div
              key={i} className={`face-box ${p >= 0.65 ? 'is-suspect' : ''}`}
              style={{ left: `${(x / frame.width) * 100}%`, top: `${(y / frame.height) * 100}%`, width: `${(w / frame.width) * 100}%`, height: `${(h / frame.height) * 100}%` }}
            >
              <span>Face {percent(p)}</span>
            </div>
          );
        })}
        {busy && <div className="scan" aria-hidden="true" />}
      </div>
      <div className="stage-bar">
        <p>{ready ? 'Move the lamp over the picture. It glows where the pixels look generated.' : 'The lamp warms up while the checks run.'}</p>
        <button type="button" className="button" aria-pressed={flood} disabled={!ready} onClick={() => setFlood(!flood)}>
          {flood ? 'Use the lamp' : 'Light it all up'}
        </button>
      </div>
    </section>
  );
}
