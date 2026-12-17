import { useEffect, useRef, useState } from 'react';
import { Download, RotateCcw, Undo2 } from 'lucide-react';
import { assess, examine, kindOf } from '../lib/examine.js';
import { download, DropZone, LEVELS, percent, Progress } from './parts.jsx';

const ORDER = ['proven', 'likely', 'leaning', 'unclear', 'clear', 'captured'];

/** A spreadsheet runs cells that start like a formula, and file names are not ours. */
const cell = (value) => {
  const text = String(value ?? '');
  return `"${(/^[=+\-@\t\r]/.test(text) ? `'${text}` : text).replaceAll('"', '""')}"`;
};

const toCsv = (rows) => [
  ['file', 'result', 'reason', 'highest probability', 'sha256', 'error'],
  ...rows.map((r) => [r.file.name, r.verdict?.headline, r.verdict?.reason, r.verdict?.p?.toFixed(3), r.hash, r.error]),
].map((row) => row.map(cell).join(',')).join('\r\n');

export function Batch({ openFile }) {
  const [rows, setRows] = useState([]);
  const [current, setCurrent] = useState(null);
  const [cleared, setCleared] = useState(null); // the last results, until the next run
  const run = useRef(null);
  useEffect(() => () => run.current?.abort(), []);

  const start = async (files) => {
    run.current?.abort();
    const controller = new AbortController();
    run.current = controller;
    setRows([]);
    setCleared(null);
    for (const [i, file] of files.entries()) {
      setCurrent({ name: file.name, index: i, total: files.length });
      let row;
      try {
        const { raw, models, hash, video, sound } = await examine(file, { quick: true, signal: controller.signal });
        row = { file, hash, verdict: assess({ raw, models, video, sound, synthId: null }).verdict };
      } catch (e) {
        if (controller.signal.aborted) return;
        row = { file, error: e.message };
      }
      setRows((all) => [...all, row]);
    }
    setCurrent(null);
  };

  const sorted = [...rows].sort((a, b) =>
    (a.error ? 99 : ORDER.indexOf(a.verdict.level)) - (b.error ? 99 : ORDER.indexOf(b.verdict.level)) || (b.verdict?.p ?? 1) - (a.verdict?.p ?? 1));

  return (
    <div className="page">
      <h1>Which of these need a closer look?</h1>
      <p className="lead">Drop a whole folder's worth. Each file gets a quick check (six stretches of speech for a recording), and the most suspicious ones rise to the top. Open any of them for the full examination.</p>
      <DropZone multiple onFiles={start} className="drop-wide"><p>Drop photos, videos and recordings here, or</p></DropZone>
      {current && <Progress step={`Checking ${current.index + 1} of ${current.total}: ${current.name}…`} value={current.index / current.total} />}
      {cleared && rows.length === 0 && !current && (
        <div className="actions" role="status">
          <p>Cleared {cleared.length} {cleared.length === 1 ? 'result' : 'results'}.</p>
          <button type="button" className="button" onClick={() => { setRows(cleared); setCleared(null); }}><Undo2 size={17} aria-hidden /> Undo</button>
        </div>
      )}
      {rows.length > 0 && (
        <>
          <div className="actions">
            <button type="button" className="button" onClick={() => download('results.csv', toCsv(sorted), 'text/csv')}><Download size={17} aria-hidden /> Save as CSV</button>
            {!current && <button type="button" className="button" onClick={() => { setCleared(rows); setRows([]); }}><RotateCcw size={17} aria-hidden /> Clear</button>}
          </div>
          <div className="table-scroll">
            <table className="results">
              <thead><tr><th scope="col">Result</th><th scope="col">File</th><th scope="col">Why</th><th scope="col" className="number">Highest score</th><th scope="col"><span className="visually-hidden">Open</span></th></tr></thead>
              <tbody>
                {sorted.map((r, i) => {
                  const { tone, icon: Icon } = r.error ? { tone: 'idle' } : LEVELS[r.verdict.level];
                  return (
                    <tr key={`${r.file.name}-${i}`} className={`tone-${tone}`}>
                      <td className="result">{Icon && <Icon size={18} aria-hidden />} {r.error ? 'Could not check' : r.verdict.headline}</td>
                      <th scope="row">{r.file.name}{!r.error && <small>{{ video: 'Video', sound: 'Recording', picture: 'Picture' }[kindOf(r.file)]}</small>}</th>
                      <td>{r.error ?? r.verdict.reason}</td>
                      <td className="number">{typeof r.verdict?.p === 'number' ? percent(r.verdict.p) : ''}</td>
                      <td>{!r.error && <button type="button" className="button" onClick={() => openFile(r.file)} aria-label={`Examine ${r.file.name}`}>Examine</button>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
