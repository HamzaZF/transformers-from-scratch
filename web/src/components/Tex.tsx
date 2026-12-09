import katex from 'katex';
import { memo } from 'react';

/** Raw-string tag for LaTeX: r`\frac{a}{b}` keeps the backslashes. */
export const r = String.raw;

const MACROS = {
  '\\R': '\\mathbb{R}',
  '\\dm': 'd_{\\text{model}}',
  '\\dk': 'd_k',
  '\\dff': 'd_{\\text{ff}}',
  '\\softmax': '\\operatorname{softmax}',
  '\\LN': '\\operatorname{LayerNorm}',
  '\\Attn': '\\operatorname{Attention}',
  // colour identity used across the site: queries blue, keys orange, values aqua
  // (hex colours are written without "#", which would be read as a macro argument)
  '\\Qc': '\\textcolor{2a78d6}{#1}',
  '\\Kc': '\\textcolor{eb6834}{#1}',
  '\\Vc': '\\textcolor{1baf7a}{#1}',
};

function render(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex, { displayMode, throwOnError: false, macros: { ...MACROS }, strict: 'ignore' });
}

/** Inline math. */
export const M = memo(function M({ children }: { children: string }) {
  return <span dangerouslySetInnerHTML={{ __html: render(children, false) }} />;
});

/** Display math, horizontally scrollable on narrow screens. */
export const MB = memo(function MB({ children }: { children: string }) {
  return <div className="math-block" dangerouslySetInnerHTML={{ __html: render(children, true) }} />;
});
