// Watches a video call that the user shares with this page. Everything stays in
// the tab: the stream is read frame by frame and never recorded.

import { useEffect, useRef, useState } from 'react';
import { Camera, MonitorUp, Square } from 'lucide-react';
import { inspect, loadModels } from '../lib/engine.js';
import { toImageData } from '../lib/frames.js';
import { band, mean, probability } from '../lib/verdict.js';
import { LEVELS, percent, Progress } from './parts.jsx';

const WINDOW = 12; // readings in the rolling average
const ENOUGH = 5; // readings before saying anything

const STATES = {
  likely: ['likely', 'This face looks manipulated', 'End the call and ring the person back on a number you already have.'],
  leaning: ['leaning', 'Something is off with this face', 'Run the three tests below before you share or send anything.'],
  unclear: ['unclear', 'Hard to tell', 'Ask for better light, or for the person to come closer to the camera.'],
  unlikely: ['clear', 'No signs of manipulation so far', 'That is not proof of who it is. Confirm money or passwords another way.'],
};

const TESTS = [
  ['Turn your head all the way to the side', 'Face swaps are trained mostly on frontal faces and tend to slip in profile.'],
  ['Move a hand slowly across your face', 'The swapped face has to be rebuilt behind the hand, and often smears.'],
  ['Tell me something only we two know', 'No model helps with this one.'],
];

/** Rolling average over time; the pointer reads out single values. */
function Trace({ readings }) {
  const [hover, setHover] = useState(null);
  const [w, h] = [600, 120];
  const shown = readings.slice(-60);
  const x = (i) => (shown.length < 2 ? 0 : (i / (shown.length - 1)) * w);
  const y = (p) => h - p * h;
  const path = shown.map((r, i) => `${i ? 'L' : 'M'}${x(i)} ${y(r.smooth)}`).join('');
  const at = hover !== null ? shown[hover] : null;
  return (
    <figure className="trace">
      <svg
        viewBox={`0 -6 ${w} ${h + 12}`} role="img" aria-label="Probability that the face is manipulated, over the last minute"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setHover(Math.max(0, Math.min(shown.length - 1, Math.round(((e.clientX - box.left) / box.width) * (shown.length - 1)))));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {[0.35, 0.65, 0.9].map((p) => <line key={p} x1="0" x2={w} y1={y(p)} y2={y(p)} className="grid" />)}
        <path d={path} className="trace-line" />
        {at && <><line x1={x(hover)} x2={x(hover)} y1="0" y2={h} className="crosshair" /><circle cx={x(hover)} cy={y(at.smooth)} r="5" className="trace-dot" /></>}
      </svg>
      <figcaption>{at ? `${Math.round((at.time - shown.at(-1).time) / 1000)} s: ${percent(at.smooth)}` : 'Chance of manipulation over the last readings'}</figcaption>
    </figure>
  );
}

export function Live() {
  const [status, setStatus] = useState('idle'); // idle | loading | running
  const [loading, setLoading] = useState(0);
  const [readings, setReadings] = useState([]);
  const [face, setFace] = useState(null);
  const [missing, setMissing] = useState(false);
  const [error, setError] = useState(null);
  const video = useRef(null);
  const session = useRef(null);

  const stop = () => {
    session.current?.stream?.getTracks().forEach((t) => t.stop());
    session.current = null;
    setStatus('idle');
    setFace(null);
  };
  useEffect(() => stop, []);

  const start = async (source) => {
    setError(null);
    setReadings([]);
    const current = {};
    session.current = current;
    try {
      // Ask first: browsers only allow the prompt right after a click.
      current.stream = source === 'screen'
        ? await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 10 }, audio: false })
        : await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    } catch (e) {
      session.current = null;
      setError(e.name === 'NotAllowedError'
        ? 'The browser did not get permission. Press the button again and pick the window with the call.'
        : 'This browser cannot share that source. Try Chrome, Edge or Firefox on a computer.');
      return;
    }
    current.stream.getVideoTracks()[0].addEventListener('ended', stop);
    setStatus('loading');
    try {
      const models = await loadModels(setLoading);
      if (session.current !== current) return;
      setStatus('running');
      video.current.srcObject = current.stream;
      await video.current.play();
      const history = [];
      while (session.current === current) {
        const began = performance.now();
        const { videoWidth, videoHeight } = video.current;
        if (videoWidth) {
          const image = toImageData(video.current, videoWidth, videoHeight);
          const result = await inspect(image, { faceOnly: true });
          if (session.current !== current) return;
          const found = result.faces[0];
          setMissing(!found);
          setFace(found ? { box: found.box, width: videoWidth, height: videoHeight } : null);
          if (found) {
            history.push(found.logit);
            const recent = history.slice(-WINDOW);
            const reading = { time: Date.now(), smooth: probability([mean(recent)], models.face.calibration), count: history.length };
            setReadings((r) => [...r.slice(-240), reading]);
          }
        }
        await new Promise((r) => setTimeout(r, Math.max(60, 700 - (performance.now() - began))));
      }
    } catch (e) {
      if (session.current === current) {
        stop();
        setError(e.message);
      }
    }
  };

  const latest = readings.at(-1);
  const ready = latest && latest.count >= ENOUGH;
  const [level, title, advice] = ready ? STATES[band(latest.smooth)] : ['unclear', 'Watching', 'Collecting a few seconds of the face.'];
  const { tone, icon: Icon } = LEVELS[level];

  return (
    <div className="desk">
      <section className="stage" aria-label="Shared call">
        <div className={`specimen is-live ${status === 'idle' ? 'is-empty' : ''}`}>
          <video ref={video} muted playsInline hidden={status !== 'running'} />
          {face && (
            <div className="face-box" style={{ left: `${(face.box[0] / face.width) * 100}%`, top: `${(face.box[1] / face.height) * 100}%`, width: `${(face.box[2] / face.width) * 100}%`, height: `${(face.box[3] / face.height) * 100}%` }} />
          )}
          {status === 'idle' && (
            <div className="live-start">
              <h1>Is it really them on the call?</h1>
              <p>Share the window of your video call with this page. It watches the largest face and warns you when it looks swapped or animated. Nothing is recorded or sent.</p>
              <div className="actions">
                <button type="button" className="button button-main" onClick={() => start('screen')}><MonitorUp size={18} aria-hidden /> Share the call window</button>
                <button type="button" className="button" onClick={() => start('camera')}><Camera size={18} aria-hidden /> Try it on my camera</button>
              </div>
              {error && <p className="error" role="alert">{error}</p>}
            </div>
          )}
          {status === 'loading' && <div className="live-start"><Progress step="Loading the models…" value={loading} /></div>}
        </div>
      </section>

      <section className={`verdict tone-${status === 'running' && ready ? tone : 'idle'}`} aria-live="polite">
        {status === 'running' ? (
          <>
            <div className="verdict-head"><div>
              <h2 className="verdict-title">{ready && <Icon size={30} aria-hidden />} {missing && !ready ? 'Looking for a face' : title}</h2>
              <p>{missing ? 'No face is large enough right now. Enlarge the speaker in the call window.' : advice}</p>
            </div></div>
            {readings.length > 1 && <Trace readings={readings} />}
            <div className="actions"><button type="button" className="button" onClick={stop}><Square size={16} aria-hidden /> Stop watching</button></div>
          </>
        ) : (
          <div className="verdict-head"><div>
            <h2 className="verdict-title">If you are in a call right now</h2>
            <p>Do not send money, codes or documents until you have rung the person back on a number you already had.</p>
          </div></div>
        )}
      </section>

      <section className="panel" aria-labelledby="tests-title">
        <h2 id="tests-title">Three things to ask for</h2>
        <dl className="tests">{TESTS.map(([ask, why]) => <div key={ask}><dt>“{ask}”</dt><dd>{why}</dd></div>)}</dl>
      </section>
    </div>
  );
}
