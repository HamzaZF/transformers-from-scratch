import { useState } from 'react';
import { Code } from '../components/Code';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Solution, Table, Where } from '../components/ui';
import { fmt } from '../lib/format';
import { useRun, visible } from '../lib/runs';
import { SRC } from '../lib/sources';
import { SamplingLab, reshape } from '../labs/SamplingLab';

const P = [0.5, 0.3, 0.15, 0.05];
const NAMES = ['A', 'B', 'C', 'D'];

export default function L16() {
  const smoke = useRun('char_smoke').data;
  const bpe = useRun('bpe_fables').data;
  const ts = useRun('tinystories_small').data;
  const [pick, setPick] = useState<string | null>(null);
  const logits = P.map((p) => Math.log(p));
  const row = (T: number, k: number | null, p: number | null) => reshape(logits, T, k, p).map((v) => (v > 0 ? fmt(v, 3) : '—'));
  // the BPE fable model has the most evenly spread next-token distribution, so it is the default
  const runs = [bpe, smoke, ts].filter((x): x is NonNullable<typeof x> => x !== null);
  const lab = runs.find((x) => x.name === pick) ?? runs[0] ?? null;
  const final = lab?.snapshots[lab.snapshots.length - 1];
  return (
    <>
      <H2 n="16.1">Intuition</H2>
      <p>
        A trained language model does one thing: given a context, it outputs a probability for every possible next token. Text generation is a
        loop around that: pick a token from the distribution, append it, run the model again on the longer context. Because each choice becomes
        part of the input for all later ones, <em>how</em> you pick matters as much as the model itself.
      </p>
      <p>
        Always picking the most likely token is safe and repetitive. Sampling exactly from the model's distribution is varied, and now and then
        draws a token from the long tail of unlikely ones, after which the text can derail (the model has rarely seen its own mistakes as
        context). Temperature, top-k and top-p are three ways of trading variety against that risk.
      </p>

      <H2 n="16.2">The loop</H2>
      <Code code={SRC.gptModel} region="generate" title="tfs/gpt/model.py · GPT.generate" />
      <ul>
        <li><strong>Crop.</strong> The model has position embeddings for <code>block_size</code> positions only, so the context is the last <code>block_size</code> tokens.</li>
        <li><strong>Use the last position only.</strong> The forward pass returns logits for every position (that is what made training efficient), but only the final row predicts a token that does not exist yet.</li>
        <li><strong>Recompute.</strong> For clarity this loop re-runs the whole context at every step. Because the model is causal, earlier positions come out the same each time; production code caches them.</li>
      </ul>

      <H2 n="16.3">Four ways to choose</H2>
      <p>Let <M>{r`z \in \R^{V}`}</M> be the logits of the last position.</p>
      <MB>{r`\textbf{greedy:}\quad x_{next} = \arg\max_i z_i`}</MB>
      <MB>{r`\textbf{temperature } \tau:\quad p_i = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}`}</MB>
      <MB>{r`\textbf{top-}k:\quad \text{keep the } k \text{ largest } z_i,\ \text{set the rest to } -\infty,\ \text{then softmax}`}</MB>
      <MB>{r`\textbf{top-}p:\quad \text{sort by probability; keep the smallest prefix } S \text{ with } \sum_{i \in S} p_i \ge p;\ \text{renormalise}`}</MB>
      <Where>
        <li><M>{r`\tau > 0`}</M>: temperature. <M>{r`\tau < 1`}</M> sharpens the distribution, <M>{r`\tau > 1`}</M> flattens it, <M>{r`\tau \to 0`}</M> approaches greedy, <M>{r`\tau = 1`}</M> is the model's own distribution. Dividing logits by <M>{r`\tau`}</M> is the same as raising the model's probabilities to the power <M>{r`1/\tau`}</M> and renormalising.</li>
        <li><M>k</M>: a fixed number of candidates, whatever their probabilities.</li>
        <li><M>{r`p \in (0, 1]`}</M>: a probability mass. The number of candidates adapts: few when the model is sure, many when it is not. Also called nucleus sampling.</li>
        <li>They compose. This course applies temperature, then top-k, then top-p, then samples.</li>
      </Where>

      <H2 n="16.4">Worked example</H2>
      <p>Four tokens with model probabilities <M>{r`[${P.join(',\\ ')}]`}</M>. Each row is the distribution actually sampled from:</p>
      <Table
        numeric={[1, 2, 3, 4]}
        head={['Setting', ...NAMES, 'Why']}
        rows={[
          ['model (τ = 1)', ...row(1, null, null), 'unchanged'],
          ['τ = 0.5', ...row(0.5, null, null), <span>each <M>{r`p_i`}</M> squared, then renormalised: <M>{r`0.25 / 0.365`}</M> for A</span>],
          ['τ = 2', ...row(2, null, null), <span>square roots, renormalised: flatter</span>],
          ['top-k = 2', ...row(1, 2, null), <span>A and B kept: <M>{r`0.5/0.8`}</M>, <M>{r`0.3/0.8`}</M></span>],
          ['top-p = 0.9', ...row(1, null, 0.9), <span>A + B = 0.8 is not enough, A + B + C = 0.95 is</span>],
          ['top-p = 0.5', ...row(1, null, 0.5), 'A alone already reaches 0.5'],
          ['greedy', '1.000', '—', '—', '—', 'argmax'],
        ]}
      />
      <p>These exact cases are asserted in <code>tests/test_sampling.py</code>.</p>

      <H2 n="16.5">Try it on your model's real distribution</H2>
      {runs.length > 1 && (
        <div className="row" style={{ marginBottom: 10 }}>
          <span className="label">Model</span>
          <div className="seg">
            {runs.map((x) => <button key={x.name} aria-pressed={lab?.name === x.name} onClick={() => setPick(x.name)}>{x.title}</button>)}
          </div>
        </div>
      )}
      {lab ? <SamplingLab key={lab.name} run={lab} /> : (
        <Callout kind="warning"><p>No exported run found. Train and export the smoke model to enable this lab.</p></Callout>
      )}

      <H2 n="16.6">PyTorch</H2>
      <Code code={SRC.gptSampling} region="filters" title="tfs/gpt/sampling.py" />
      <Code code={SRC.gptSampling} region="sample_next" title="tfs/gpt/sampling.py" />
      <p>
        Filtering works on logits by writing <M>{r`-\infty`}</M>, exactly like the attention mask: the softmax then gives those tokens probability 0
        and renormalises the rest automatically.{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.multinomial.html" target="_blank" rel="noreferrer"><code>torch.multinomial</code></a>{' '}
        draws from the resulting distribution; passing a seeded <code>torch.Generator</code> makes generation reproducible.
      </p>
      <Code lang="bash" code={`python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --greedy
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 0.8 --top-k 40
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 1.0 --top-p 0.9 --seed 7 --samples 3`} />

      {lab && final && (
        <>
          <H2 n="16.7">The same model, four decoders</H2>
          <p>
            Final checkpoint of <code>{lab.name}</code>, prompt “{lab.prompt}”, same random seed for every sampled row:
          </p>
          {final.samples.map((s) => (
            <div key={s.label} style={{ marginBottom: 10 }}>
              <div className="label" style={{ marginBottom: 3 }}>{s.label}</div>
              <pre className="sample"><span className="prompt">{visible(lab.prompt)}</span>{visible(s.text)}</pre>
            </div>
          ))}
          <p className="small muted">
            Greedy output is the single most likely continuation at every step; note any loops. Pure sampling at temperature 1.0 shows what
            the model's raw distribution contains, including its mistakes.
          </p>
        </>
      )}

      <Exercise title="Decode by hand">
        <Prompt>
          <ol>
            <li>Next-token probabilities are <M>{r`[0.4, 0.3, 0.2, 0.1]`}</M>. Which tokens survive top-p = 0.75, and with what probabilities? Which survive top-k = 3?</li>
            <li>The same distribution at temperature 0.5: compute the new probabilities.</li>
            <li>Why can top-p be a better default than top-k? Describe one context where top-k = 40 keeps far too many tokens and one where it removes reasonable ones.</li>
            <li>Greedy decoding maximises the probability of each token. Does it produce the most probable <em>sequence</em>?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Top-p 0.75: 0.4 + 0.3 = 0.7 is short of 0.75, so a third token is needed: keep the first three, renormalised by 0.9 to{' '}
              <M>{r`[${[0.4, 0.3, 0.2].map((v) => fmt(v / 0.9, 3)).join(',\\ ')}]`}</M>. Top-k 3 keeps the same three tokens here.
            </li>
            <li>
              Square and renormalise: <M>{r`[0.16, 0.09, 0.04, 0.01] / 0.30 = [${[0.16, 0.09, 0.04, 0.01].map((v) => fmt(v / 0.3, 3)).join(',\\ ')}]`}</M>.
            </li>
            <li>
              The right number of candidates depends on the context. After “Once upon a” the model may put 99% on one token, and top-k = 40 still
              leaves 39 junk tokens in play. At the start of a sentence hundreds of words may be reasonable, and top-k = 40 cuts most of them off.
              Top-p adapts: one token in the first case, many in the second.
            </li>
            <li>
              No. The most probable sequence can start with a token that is not the most probable first token, if it leads to very likely
              continuations. Finding it exactly is intractable; beam search (used in the 2017 paper) approximates it by keeping several partial
              sequences. For open-ended text the most probable sequence is usually dull and repetitive anyway, which is why sampling is preferred.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
