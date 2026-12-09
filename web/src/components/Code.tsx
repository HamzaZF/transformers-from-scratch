import { useMemo, useState } from 'react';

type Lang = 'python' | 'bash' | 'text';

/** Extract the lines between `# region: name` and `# endregion: name`. */
export function extractRegion(source: string, region: string): string {
  const lines = source.split(/\r?\n/);
  const start = lines.findIndex((l) => l.trim() === `# region: ${region}`);
  const end = lines.findIndex((l) => l.trim() === `# endregion: ${region}`);
  if (start < 0 || end < 0) return `# region "${region}" not found`;
  // regions may nest: drop any other region markers inside the extract
  return dedent(lines.slice(start + 1, end).filter((l) => !/^\s*# (end)?region: /.test(l)));
}

function dedent(lines: string[]): string {
  const indents = lines.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length);
  const min = indents.length ? Math.min(...indents) : 0;
  return lines.map((l) => l.slice(min)).join('\n').replace(/^\n+|\n+$/g, '');
}

const KEYWORDS = new Set(
  ('def class return if elif else for while in not and or is None True False import from as with try except finally ' +
    'raise assert lambda yield pass break continue global nonlocal del').split(' '),
);

const PY_TOKEN =
  /(#.*$)|("""[\s\S]*?"""|'''[\s\S]*?'''|[rfb]{0,2}"(?:\\.|[^"\\\n])*"|[rfb]{0,2}'(?:\\.|[^'\\\n])*')|(\b\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?\b)|(@[\w.]+)|(\b[A-Za-z_]\w*\b)/gm;

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function highlightPython(code: string): string {
  let out = '';
  let last = 0;
  let prevWord = '';
  for (const m of code.matchAll(PY_TOKEN)) {
    out += esc(code.slice(last, m.index));
    const [text, comment, str, num, deco, word] = m;
    if (comment) out += `<span class="tok-c">${esc(text)}</span>`;
    else if (str) out += `<span class="tok-s">${esc(text)}</span>`;
    else if (num) out += `<span class="tok-n">${esc(text)}</span>`;
    else if (deco) out += `<span class="tok-f">${esc(text)}</span>`;
    else if (word) {
      if (KEYWORDS.has(word)) out += `<span class="tok-k">${word}</span>`;
      else if (prevWord === 'def' || prevWord === 'class') out += `<span class="tok-f">${word}</span>`;
      else out += word;
      prevWord = word;
    }
    last = m.index! + text.length;
  }
  return out + esc(code.slice(last));
}

function highlightBash(code: string): string {
  return code
    .split('\n')
    .map((line) => (line.trimStart().startsWith('#') ? `<span class="tok-c">${esc(line)}</span>` : esc(line)))
    .join('\n');
}

interface CodeProps {
  /** Source text. With `region`, only that region of the file is shown. */
  code: string;
  region?: string;
  lang?: Lang;
  /** Shown in the header, usually the file path. */
  title?: string;
}

export function Code({ code, region, lang = 'python', title }: CodeProps) {
  const [copied, setCopied] = useState(false);
  const text = useMemo(() => (region ? extractRegion(code, region) : code.replace(/^\n+|\s+$/g, '')), [code, region]);
  const html = useMemo(
    () => (lang === 'python' ? highlightPython(text) : lang === 'bash' ? highlightBash(text) : esc(text)),
    [text, lang],
  );
  const copy = () => {
    navigator.clipboard?.writeText(text).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1200);
      },
      () => undefined,
    );
  };
  return (
    <div className="code">
      <div className="code-head">
        <span>{title ?? (lang === 'bash' ? 'terminal' : lang)}</span>
        <button className="btn small ghost" onClick={copy} aria-label="Copy code">
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre>
        <code dangerouslySetInnerHTML={{ __html: html }} />
      </pre>
    </div>
  );
}
