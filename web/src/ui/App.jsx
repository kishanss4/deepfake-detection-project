import { useCallback, useEffect, useRef, useState } from 'react';
import { Lightbulb, LightbulbOff } from 'lucide-react';
import { Accuracy } from './Accuracy.jsx';
import { Batch } from './Batch.jsx';
import { Fibres, Guilloche, Rosette } from './engraving.jsx';
import { Examine } from './Examine.jsx';
import { Live } from './Live.jsx';

const PAGES = {
  examine: ['Examine a file', Examine],
  live: ['Check a live call', Live],
  batch: ['Sort many files', Batch],
  accuracy: ['How accurate is it', Accuracy],
};

const pageFromUrl = () => {
  const name = window.location.hash.slice(1);
  return name in PAGES ? name : 'examine';
};

export function App() {
  const [page, setPage] = useState(pageFromUrl);
  const [light, setLight] = useState(() => document.documentElement.dataset.light ?? 'day');
  const [opened, setOpened] = useState(null); // a file handed over from the batch page
  const main = useRef(null);

  useEffect(() => {
    const change = () => {
      setPage(pageFromUrl());
      window.scrollTo(0, 0);
      main.current?.focus({ preventScroll: true });
    };
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);

  const switchLight = () => {
    const next = light === 'uv' ? 'day' : 'uv';
    document.documentElement.dataset.light = next;
    localStorage.setItem('light', next);
    setLight(next);
  };

  const openFile = useCallback((file) => {
    setOpened(file);
    window.location.hash = 'examine';
  }, []);

  const Page = PAGES[page][1];
  return (
    <>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); main.current?.focus(); }}>Skip to content</a>
      <Fibres />
      <header className="masthead">
        <a className="brand" href="#examine" aria-label="Underlight, start page">
          <Rosette />
          <span>Underlight</span>
        </a>
        <nav aria-label="Main">
          {Object.entries(PAGES).map(([id, [label]]) => (
            <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined}>{label}</a>
          ))}
        </nav>
        <button type="button" className="switch" onClick={switchLight} aria-pressed={light === 'uv'}>
          {light === 'uv' ? <LightbulbOff size={18} aria-hidden /> : <Lightbulb size={18} aria-hidden />}
          {light === 'uv' ? 'Back to daylight' : 'Switch on UV'}
        </button>
      </header>
      <Guilloche className="masthead-band" />
      <main ref={main} id="main" tabIndex={-1}>
        <Page key={page} openFile={openFile} file={page === 'examine' ? opened : null} onFileTaken={() => setOpened(null)} />
      </main>
      <footer>
        <p>Files never leave this device. The result is an estimate, not proof: do not accuse anyone on its basis alone.</p>
      </footer>
    </>
  );
}
