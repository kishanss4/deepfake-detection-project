import { useEffect, useMemo, useRef, useState } from 'react';
import { ExternalLink, Printer, RotateCcw, Save } from 'lucide-react';
import { caseFile } from '../lib/casefile.js';
import { assess, examine, isAudio, isVideo, stressTest } from '../lib/examine.js';
import { readFrame, readImage } from '../lib/frames.js';
import { probability } from '../lib/verdict.js';
import { clock } from '../lib/voice.js';
import { lampHandlers, Microprint, Note, Rosette } from './engraving.jsx';
import { BASIS, download, DropZone, fileSize, LEVELS, percent, Progress, Ruler, StatusMark } from './parts.jsx';
import { Soundprint } from './Soundprint.jsx';
import { Stage } from './Stage.jsx';

// ---------------------------------------------------------------------------
// Before a file is dropped

function Landing({ onFile, error }) {
  return (
    <div className="landing" {...lampHandlers('.note')}>
      <div className="landing-copy">
        <h1>Hold it up to the light</h1>
        <p className="lead">
          Banknotes hide their proof where daylight cannot reach it. So do photos, videos and recordings. Drop one in to see
          who signed it, what is hidden in it, and whether its faces, pixels, motion and voices add up.
        </p>
        <DropZone onFiles={([file]) => onFile(file)}>
          <p>Drop a photo, a video or a voice recording here, or</p>
        </DropZone>
        {error && <p className="error" role="alert">{error}</p>}
        <p className="quiet">JPEG, PNG, WebP, AVIF, MP4, MOV, WebM, MP3, WAV, M4A, OGG or FLAC. Nothing is uploaded: the checks run on this device.</p>
      </div>
      <Note />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Panels of the dashboard

function Verdict({ record, verdict, evidence, file, onReset, onSave }) {
  const { tone, icon: Icon } = LEVELS[verdict.level];
  const frame = record.raw.frames[0];
  return (
    <section className={`verdict tone-${tone}`} aria-labelledby="verdict-title">
      <div className="verdict-head">
        <div>
          <h1 id="verdict-title"><Icon size={34} aria-hidden /> {verdict.headline.replace('-', '\u2060-\u2060')}</h1>
          <p>{verdict.reason}</p>
        </div>
        <Rosette hash={record.hash} title="Seal drawn from the fingerprint of this file" />
      </div>
      <Ruler readings={evidence.filter((e) => e.basis === 'statistical')} />
      <Microprint>{record.hash ?? file.name}</Microprint>
      <dl className="facts">
        <div><dt>File</dt><dd>{file.name}</dd></div>
        <div><dt>Size</dt><dd>{frame ? `${frame.width} × ${frame.height}, ` : ''}{record.raw.voice?.duration && !frame ? `${clock(record.raw.voice.duration)}, ` : ''}{fileSize(file.size)}</dd></div>
        <div className="wide"><dt>Fingerprint (SHA-256)</dt><dd className="hash">{record.hash ?? 'File too large to fingerprint'}</dd></div>
      </dl>
      <div className="actions">
        <button type="button" className="button button-main" onClick={onSave}><Save size={17} aria-hidden /> Save case file</button>
        <button type="button" className="button" onClick={() => window.print()}><Printer size={17} aria-hidden /> Print</button>
        <button type="button" className="button" onClick={onReset}><RotateCcw size={17} aria-hidden /> Examine another</button>
      </div>
    </section>
  );
}

function Filmstrip({ record, selected, onSelect }) {
  const { raw, thumbs, models } = record;
  const picture = models.synthetic.videoCalibration ?? models.synthetic.calibration;
  return (
    <section className="panel" aria-labelledby="strip-title">
      <h2 id="strip-title">Frame by frame</h2>
      <p>Two frames from each of eight moments. Taller bars look more generated or manipulated. Select one to put it under the lamp.</p>
      <ol className="strip">
        {thumbs.map((thumb, i) => {
          const frame = raw.frames[i];
          if (!frame) return null;
          const pixels = probability([frame.views[0].logit], picture);
          const face = frame.faces[0] ? probability([frame.faces[0].logit], models.face.calibration) : null;
          const label = `${frame.time.toFixed(1)} s: pixels ${percent(pixels)}${face === null ? ', no face' : `, face ${percent(face)}`}`;
          return (
            <li key={i}>
              <button type="button" aria-pressed={i === selected} aria-label={label} title={label} onClick={() => onSelect(i)}>
                <img src={thumb} alt="" />
                <span className="bars" aria-hidden="true">
                  <i className="series-a" style={{ '--p': pixels }} />
                  <i className="series-b" style={{ '--p': face ?? 0 }} />
                </span>
                <span className="time">{frame.time.toFixed(1)} s</span>
              </button>
            </li>
          );
        })}
      </ol>
      <ul className="legend">
        <li><i className="series-a" /> Pixels</li>
        <li><i className="series-b" /> Face</li>
      </ul>
    </section>
  );
}

function SynthIdCheck({ answer, onAnswer, sound }) {
  return (
    <div className="synthid">
      <p>
        {sound
          ? "Google hides SynthID in the sound its tools make, and its checker reads recordings too."
          : "Google and OpenAI both hide SynthID in their pictures, and each has its own checker. For a ChatGPT picture, use OpenAI's."}
      </p>
      <div className="synthid-links">
        <a className="button" href="https://synthid.com/" target="_blank" rel="noreferrer">
          Open Google's checker <ExternalLink size={15} aria-hidden />
        </a>
        {!sound && (
          <a className="button" href="https://openai.com/verify" target="_blank" rel="noreferrer">
            Open OpenAI's checker <ExternalLink size={15} aria-hidden />
          </a>
        )}
      </div>
      <fieldset>
        <legend>What did they say?</legend>
        {[['found', 'Watermark found'], ['none', 'None found'], [null, 'Not checked']].map(([value, label]) => (
          <label key={label}>
            <input type="radio" name="synthid" checked={answer === value} onChange={() => onAnswer(value)} /> {label}
          </label>
        ))}
      </fieldset>
      <p className="quiet">Those sites receive the file you give them. This page does not send it.</p>
    </div>
  );
}

function Ledger({ evidence, decidedBy, synthId, onSynthId, sound }) {
  return (
    <section className="panel" aria-labelledby="ledger-title">
      <h2 id="ledger-title">What each check found</h2>
      <div className="ledger">
        {evidence.map((e) => (
          <details key={e.id} className={decidedBy.includes(e.id) ? 'is-decisive' : undefined}>
            <summary>
              <StatusMark evidence={e} />
              <span className="ledger-title">{e.title}</span>
              <span className="ledger-finding">{e.finding}</span>
              <span className="ledger-basis">
                {decidedBy.includes(e.id) ? <b>Decided the result</b> : e.status === 'todo' ? 'Your turn' : e.status === 'skipped' ? '' : BASIS[e.basis] ?? ''}
              </span>
            </summary>
            <div className="ledger-more">
              {e.id === 'synthid' && <SynthIdCheck answer={synthId} onAnswer={onSynthId} sound={sound} />}
              {e.details?.length > 0 && (
                <dl>{e.details.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
              )}
              <p><b>Limits.</b> {e.limits}</p>
            </div>
          </details>
        ))}
      </div>
    </section>
  );
}

function StressTest({ getImage, results, onResults }) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  const start = async () => {
    setRunning(true);
    setError(null);
    const rows = [];
    try {
      for await (const row of stressTest(await getImage())) {
        if (!alive.current) return;
        rows.push(row);
        onResults([...rows]);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      if (alive.current) setRunning(false);
    }
  };

  const spread = useMemo(() => {
    if (!results || results.length < 5) return null;
    const ps = results.map((r) => Math.max(r.picture, r.face ?? 0));
    return Math.max(...ps) - Math.min(...ps);
  }, [results]);

  return (
    <section className="panel" aria-labelledby="stress-title">
      <h2 id="stress-title">Would the result survive sharing?</h2>
      <p>
        Every app a picture passes through recompresses it. This repeats the model checks on copies damaged the same way.
        {spread !== null && <b> {spread < 0.25 ? 'The scores barely move, so the result is stable.' : 'The scores move a lot, so treat the result with care.'}</b>}
      </p>
      {results && (
        <table className="stress">
          <thead><tr><th scope="col">Copy</th><th scope="col">Generated pixels</th><th scope="col">Manipulated face</th></tr></thead>
          <tbody>
            {results.map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}<small>{r.how}</small></th>
                {[['series-a', r.picture], ['series-b', r.face]].map(([series, p]) => (
                  <td key={series}>
                    {p === null ? <span className="quiet">no face</span> : (
                      <span className="meter"><i className={series} style={{ '--p': p }} /><b>{percent(p)}</b></span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <button type="button" className="button" onClick={start} disabled={running}>
        {running ? 'Testing copies…' : results ? 'Run it again' : 'Run the stress test'}
      </button>
    </section>
  );
}

// ---------------------------------------------------------------------------

const EMPTY = { raw: { frames: [] }, thumbs: [], step: null, progress: null, models: null, hash: null };

export function Examine({ file: handedOver, onFileTaken }) {
  const [file, setFile] = useState(null);
  const [record, setRecord] = useState(EMPTY);
  const [done, setDone] = useState(false);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(0);
  const [synthId, setSynthId] = useState(null);
  const [stress, setStress] = useState(null);
  const abort = useRef(null);

  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  useEffect(() => () => abort.current?.abort(), []);

  const reset = () => {
    abort.current?.abort();
    setFile(null);
    setRecord(EMPTY);
    setDone(false);
    setError(null);
    setSelected(0);
    setSynthId(null);
    setStress(null);
  };

  const start = async (next) => {
    reset();
    setFile(next);
    const controller = new AbortController();
    abort.current = controller;
    try {
      await examine(next, {
        signal: controller.signal,
        onUpdate: (patch) => !controller.signal.aborted && setRecord((r) => ({ ...r, ...patch })),
      });
      if (!controller.signal.aborted) setDone(true);
    } catch (e) {
      if (controller.signal.aborted) return;
      reset();
      setError(e.message);
    }
  };

  useEffect(() => {
    if (!handedOver) return;
    start(handedOver);
    onFileTaken();
    // Runs once for each file handed over from the batch page.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [handedOver]);

  const video = file ? isVideo(file) : false;
  const sound = file ? isAudio(file) : false;
  const { evidence, verdict } = useMemo(
    () => assess({ raw: record.raw, models: record.models, video, sound, synthId }),
    [record.raw, record.models, video, sound, synthId],
  );

  if (!file) return <Landing onFile={start} error={error} />;

  const frame = record.raw.frames[selected] ?? record.raw.frames[0];
  const thumb = record.thumbs[selected] ?? record.thumbs[0];
  const save = () => caseFile({ file, record, evidence, verdict, stress }).then((c) =>
    download(`case-${(record.hash ?? 'file').slice(0, 12)}.json`, JSON.stringify(c, null, 2)));

  return (
    <div className="desk">
      {sound ? (
        <Soundprint voice={record.raw.voice} calibration={record.models?.voice?.calibration} url={url} busy={!done} />
      ) : (
        <Stage url={url} video={video} frame={frame} thumb={thumb} models={record.models} busy={!done} />
      )}
      <div className="desk-side">
        {done ? (
          <Verdict record={record} verdict={verdict} evidence={evidence} file={file} onReset={reset} onSave={save} />
        ) : (
          <section className="verdict tone-idle" aria-labelledby="working-title">
            <div className="verdict-head">
              <div>
                <h1 id="working-title">Examining…</h1>
                <p>{file.name}</p>
              </div>
              <Rosette hash={record.hash} />
            </div>
            <Progress step={record.step ?? 'Reading the file…'} value={record.progress} />
            <div className="actions"><button type="button" className="button" onClick={reset}>Stop</button></div>
          </section>
        )}
        <Ledger evidence={evidence} decidedBy={done ? verdict.decidedBy : []} synthId={synthId} onSynthId={setSynthId} sound={sound} />
      </div>
      {video && record.thumbs.length > 0 && record.models && <Filmstrip record={record} selected={selected} onSelect={setSelected} />}
      {video && record.raw.voice?.drawing && (
        <section className="panel" aria-labelledby="voice-title">
          <h2 id="voice-title">The voice</h2>
          <p>The sound track, drawn over time with the low notes at the bottom. Each bar is a stretch of 4 seconds the voice model judged.</p>
          <Soundprint voice={record.raw.voice} calibration={record.models?.voice?.calibration} busy={!done} className="sound-panel" label="Sound track of the video" />
        </section>
      )}
      {done && !sound && (
        <StressTest
          key={selected} results={stress} onResults={setStress}
          getImage={() => (video ? readFrame(url, frame.time) : readImage(file))}
        />
      )}
    </div>
  );
}
