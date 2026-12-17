// Measured results, read from the same report files the training code writes.
// Nothing on this page is typed in by hand.

import { useEffect, useState } from 'react';

const TRAINED = [['test', 'Generators it trained on, new files', 'Trained on, AUC'], ['unseen', 'Generators it never saw', 'Never seen, AUC']];

/** [title, question, [report key, row name, caption of its generators]] */
const EXPERTS = {
  synthetic: ['Generated pictures', 'Is the whole picture made by an image generator?', TRAINED],
  face: ['Manipulated faces', 'Was the face swapped, reenacted or repainted?', TRAINED],
  motion: ['Generated video', 'Do the frames and their motion come from a video generator?', TRAINED],
  voice: ['Synthetic voices', 'Was the voice made by speech synthesis or voice cloning? It trained on none of these sets.', [
    ['test', 'Public figures in online videos (In-the-Wild)', 'In-the-Wild, AUC'],
    ['unseen', 'Fourteen speech services of 2026', 'Services of 2026, AUC'],
    ['mlaad', '79 open speech synthesisers (MLAAD)', 'Open synthesisers, AUC'],
    ['services', 'Six paid voice services', 'Paid services, AUC'],
  ]],
};

const DAMAGE = {
  jpeg_q50: 'Strong JPEG compression',
  jpeg_q30: 'Very strong JPEG compression',
  half_resolution: 'Shrunk to half size and back',
  blur: 'Blurred',
  noise: 'Added noise',
};

const readable = (name) => DAMAGE[name] ?? name.replaceAll('_', ' ');
const auc = (v) => v.toFixed(3);
const percent = (v) => `${(v * 100).toFixed(1)}%`; // measured shares, so exact

/** One dot per generator between a coin flip (0.5) and perfect (1). */
function Generators({ rows, series, caption }) {
  const [hover, setHover] = useState(null);
  if (!rows?.length) return null;
  const sorted = [...rows].sort((a, b) => b.auc - a.auc);
  return (
    <figure className="dots">
      <figcaption>{caption}</figcaption>
      <div className="dots-axis" aria-hidden="true"><span>0.5 coin flip</span><span>1 perfect</span></div>
      <ul>
        {sorted.map((r) => {
          const id = `${r.domain}/${r.generator}`;
          const tip = `tip-${caption}-${id}`.replace(/[^\w-]/g, '_');
          return (
            <li
              key={id} tabIndex={0} aria-describedby={tip}
              onPointerEnter={() => setHover(id)} onPointerLeave={() => setHover(null)}
              onFocus={() => setHover(id)} onBlur={() => setHover(null)}
            >
              <span className="dots-name">{readable(r.generator)}</span>
              <span className="dots-track"><i className={series} style={{ '--p': Math.max(0, (r.auc - 0.5) * 2) }} /></span>
              <b>{auc(r.auc)}</b>
              <span id={tip} role="tooltip" className={hover === id ? 'tip' : 'tip visually-hidden'}>
                Catches {percent(r.fake_recall)} of {r.n_fake} fakes
                {typeof r.real_recall === 'number' ? `, passes ${percent(r.real_recall)} of ${r.n_real} genuine files` : ''}
                {r.older_version_in_training ? '. An older version of it was in training.' : ''}
              </span>
            </li>
          );
        })}
      </ul>
    </figure>
  );
}

function Expert({ id, report }) {
  const [title, question, sets] = EXPERTS[id];
  const series = id === 'face' ? 'series-b' : 'series-a';
  const rows = report ? sets.map(([key, name]) => [name, report[key]]).filter(([, r]) => r) : [];
  // One dot per generator only says something where there are several.
  const dots = report ? sets.filter(([key]) => report.per_generator?.[key]?.length > 1) : [];
  return (
    <section className="panel" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>{title}</h2>
      <p>{question}</p>
      {!report && <p className="quiet">Not measured yet. The numbers appear here once the evaluation has run, and not before.</p>}
      {report && (
        <>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Tested on</th>
                  <th scope="col" className="number">Fakes caught</th>
                  <th scope="col" className="number">Genuine files passed</th>
                  <th scope="col" className="number">AUC</th>
                  <th scope="col" className="number">Files</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(([name, r]) => (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td className="number">{percent(r.fake_recall)}</td>
                    <td className="number">{percent(r.real_recall)}</td>
                    <td className="number">
                      {auc(r.auc)}
                      {(r.auc_ci95 ?? r.auc_interval) && <small>{auc((r.auc_ci95 ?? r.auc_interval)[0])} to {auc((r.auc_ci95 ?? r.auc_interval)[1])}</small>}
                    </td>
                    <td className="number">{(r.n_real + r.n_fake).toLocaleString('en')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {dots.length > 0 && (
            <div className="dots-pair">
              {dots.map(([key, , caption]) => <Generators key={key} rows={report.per_generator[key]} series={series} caption={caption} />)}
            </div>
          )}
          {report.corrupted && (
            <details className="more">
              <summary>After compression and other damage</summary>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Copy</th>
                      <th scope="col" className="number">Trained on, AUC</th>
                      <th scope="col" className="number">Never seen, AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(report.corrupted).map(([name, r]) => (
                      <tr key={name}>
                        <th scope="row">{readable(name)}</th>
                        <td className="number">{r.test ? auc(r.test.auc) : ''}</td>
                        <td className="number">{r.unseen ? auc(r.unseen.auc) : ''}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </>
      )}
    </section>
  );
}

export function Accuracy() {
  const [reports, setReports] = useState(null);
  useEffect(() => {
    // Vite's dev server answers a missing file with the start page.
    fetch('/models/reports.json')
      .then((r) => (r.headers.get('content-type')?.includes('json') ? r.json() : {}))
      .catch(() => ({}))
      .then(setReports);
  }, []);

  return (
    <div className="page">
      <h1>How often is it wrong?</h1>
      <p className="lead">
        Every detector has blind spots. These are the measurements for this one, on files it never trained on. Look at the row
        for generators it never saw: that is what tomorrow's fakes will be.
      </p>
      {reports && Object.keys(EXPERTS).map((id) => <Expert key={id} id={id} report={reports[id]} />)}
      <section className="panel" aria-labelledby="auc-title">
        <h2 id="auc-title">Reading the numbers</h2>
        <p>
          AUC is the chance that a random fake scores higher than a random genuine file: 0.5 is a coin flip, 1 is perfect. The
          small range below it is the 95% interval.
        </p>
      </section>
      <section className="panel" aria-labelledby="limits-title">
        <h2 id="limits-title">What it cannot do</h2>
        <dl className="tests">
          <div><dt>Prove that something is real</dt><dd>“No signs found” means just that. Only a valid camera signature speaks for a file.</dd></div>
          <div><dt>Read SynthID itself</dt><dd>Google has not published a decoder for pictures and videos. Underlight links to the checkers of Google and OpenAI and adds your answer to the case.</dd></div>
          <div><dt>Catch every small edit</dt><dd>A removed person or a retouched object changes few pixels. The lamp may show it while the overall score stays low.</dd></div>
          <div><dt>Judge the story</dt><dd>A genuine photo with a false caption passes every check here.</dd></div>
        </dl>
      </section>
    </div>
  );
}
