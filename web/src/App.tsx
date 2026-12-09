import { Suspense, useEffect, useMemo, useState } from 'react';
import { PaperChips } from './components/ui';
import { LESSONS, PARTS, type LessonDef } from './lessons';
import { hashParam } from './lib/url';

function currentId(): string {
  const id = window.location.hash.replace(/^#\/?/, '').split('?')[0];
  return LESSONS.some((l) => l.id === id) ? id : LESSONS[0].id;
}

function loadVisited(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem('tfs:visited') ?? '[]') as string[]);
  } catch {
    return new Set();
  }
}

function initialTheme(): 'light' | 'dark' {
  const fromUrl = hashParam('theme');
  if (fromUrl === 'light' || fromUrl === 'dark') return fromUrl;
  try {
    const saved = localStorage.getItem('tfs:theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    /* storage unavailable */
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function App() {
  const [id, setId] = useState(currentId);
  const [visited, setVisited] = useState(loadVisited);
  const [theme, setTheme] = useState(initialTheme);
  const [menu, setMenu] = useState(false);

  useEffect(() => {
    const onHash = () => {
      setId(currentId());
      setMenu(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('tfs:theme', theme);
    } catch {
      /* storage unavailable */
    }
    window.dispatchEvent(new Event('themechange'));
  }, [theme]);

  useEffect(() => {
    setVisited((prev) => {
      if (prev.has(id)) return prev;
      const next = new Set(prev).add(id);
      try {
        localStorage.setItem('tfs:visited', JSON.stringify([...next]));
      } catch {
        /* storage unavailable */
      }
      return next;
    });
    const lesson = LESSONS.find((l) => l.id === id)!;
    document.title = `${lesson.title} · Transformers from Scratch`;
  }, [id]);

  const index = LESSONS.findIndex((l) => l.id === id);
  const lesson = LESSONS[index];
  const prev = LESSONS[index - 1];
  const next = LESSONS[index + 1];
  const numbered = useMemo(() => LESSONS.filter((l) => l.n !== undefined), []);
  const Body = lesson.component;

  return (
    <div className="app">
      <aside className={`sidebar ${menu ? 'open' : ''}`}>
        <a className="brand" href="#/start">
          <span className="brand-mark" aria-hidden>
            <svg viewBox="0 0 32 32" width="22" height="22" fill="none" strokeWidth="2.6" strokeLinecap="round">
              <path d="M8 23 16 9l8 14" stroke="#5aa9ff" />
              <path d="M11 18h10" stroke="#ffb454" />
            </svg>
          </span>
          <span>
            <div className="brand-name">Transformers from Scratch</div>
            <div className="brand-sub">derive · implement · train</div>
          </span>
        </a>
        <nav aria-label="Lessons">
          {PARTS.map((part) => (
            <div className="nav-part" key={part}>
              <div className="nav-part-title">{part}</div>
              {LESSONS.filter((l) => l.part === part).map((l) => (
                <NavLink key={l.id} lesson={l} current={l.id === id} done={visited.has(l.id) && l.id !== id} />
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className="progress">
            {numbered.filter((l) => visited.has(l.id)).length} / {numbered.length} lessons opened
          </span>
          <button className="btn small" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="Toggle colour theme">
            {theme === 'dark' ? '☀ Light' : '☾ Dark'}
          </button>
        </div>
      </aside>
      {menu && <div className="scrim" onClick={() => setMenu(false)} />}
      <div className="main">
        <div className="topbar">
          <button className="btn small" onClick={() => setMenu(true)} aria-label="Open lesson menu">☰ Lessons</button>
          <strong style={{ fontSize: 14 }}>Transformers from Scratch</strong>
        </div>
        <article className={`lesson ${lesson.wide ? 'wide' : ''}`} key={lesson.id}>
          <header className="lesson-head">
            <div className="eyebrow">
              {lesson.part}
              {lesson.n !== undefined ? ` · Lesson ${lesson.n}` : ''}
            </div>
            <h1>{lesson.title}</h1>
            <p className="lede">{lesson.lede}</p>
            {lesson.paper && <PaperChips sections={lesson.paper} />}
          </header>
          <Suspense fallback={<p className="muted">Loading lesson…</p>}>
            <Body />
          </Suspense>
          <footer className="pager">
            {prev ? (
              <a href={`#/${prev.id}`}>
                <small>← Previous</small>
                {prev.title}
              </a>
            ) : <span />}
            {next ? (
              <a href={`#/${next.id}`} style={{ textAlign: 'right' }}>
                <small>Next →</small>
                {next.title}
              </a>
            ) : <span />}
          </footer>
        </article>
      </div>
    </div>
  );
}

function NavLink({ lesson, current, done }: { lesson: LessonDef; current: boolean; done: boolean }) {
  return (
    <a className="nav-link" href={`#/${lesson.id}`} aria-current={current ? 'page' : undefined}>
      <span className="nav-num">{lesson.n ?? '·'}</span>
      <span>{lesson.title}</span>
      <span>
        {lesson.tag && <span className="nav-tag">{lesson.tag}</span>}
        {done && !lesson.tag && <span className="nav-done" aria-label="opened">✓</span>}
      </span>
    </a>
  );
}
