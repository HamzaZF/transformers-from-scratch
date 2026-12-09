import { useMemo, useState } from 'react';
import { Code } from '../components/Code';
import { LineChart } from '../components/LineChart';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Solution, Table, Where } from '../components/ui';
import { fmt, fmtInt } from '../lib/format';
import { SRC } from '../lib/sources';

const noam = (step: number, d: number, warmup: number) => d ** -0.5 * Math.min(step ** -0.5, step * warmup ** -1.5);

function ScheduleExplorer() {
  const [d, setD] = useState(512);
  const [warmup, setWarmup] = useState(4000);
  const steps = warmup * 6;
  const points = useMemo(
    () => Array.from({ length: 241 }, (_, i) => Math.max(1, Math.round((i / 240) * steps))).map((s) => ({ x: s, y: noam(s, d, warmup) * 1000 })),
    [d, warmup, steps],
  );
  const peak = (d * warmup) ** -0.5;
  return (
    <div className="lab-panel">
      <div className="lab-controls" style={{ marginBottom: 10 }}>
        <div>
          <div className="label">d_model</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[16, 256, 512, 1024].map((v) => <button key={v} aria-pressed={d === v} onClick={() => setD(v)}>{v}</button>)}
          </div>
        </div>
        <div>
          <div className="label">warmup_steps</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[400, 2000, 4000, 8000].map((v) => <button key={v} aria-pressed={warmup === v} onClick={() => setWarmup(v)}>{fmtInt(v)}</button>)}
          </div>
        </div>
        <div className="small">
          Peak at step {fmtInt(warmup)}: <strong className="mono">{peak.toExponential(3)}</strong>
        </div>
      </div>
      <LineChart
        ariaLabel="Learning rate against training step for the paper's schedule"
        series={[{ id: 'lr', label: 'learning rate', color: 'var(--q)', points }]}
        xLabel="training step" yLabel="learning rate × 10⁻³" height={250}
        xFormat={(x) => fmtInt(x)} yFormat={(y) => fmt(y, 3)} yDomain={[0, peak * 1000 * 1.08]}
      />
    </div>
  );
}

export default function L08() {
  // label smoothing worked example
  const p = [0.7, 0.2, 0.05, 0.05];
  const eps = 0.1;
  const V = p.length;
  const q = p.map((_, i) => (i === 0 ? 1 - eps : 0) + eps / V);
  const plain = -Math.log(p[0]);
  const smooth = -q.reduce((s, qi, i) => s + qi * Math.log(p[i]), 0);
  return (
    <>
      <H2 n="8.1">The training objective</H2>
      <p>
        The model defines a probability for every possible translation, one token at a time:{' '}
        <M>{r`p(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)`}</M>. Training adjusts the weights to make the reference translations probable.
        Taking the negative logarithm turns the product into a sum, the <strong>cross-entropy loss</strong>:
      </p>
      <MB>{r`\mathcal{L} = -\frac{1}{N} \sum_{b,\,t} \log p_\theta\big(y_{b,t} \,\big|\, y_{b,<t},\; x_b\big)`}</MB>
      <Where>
        <li><M>{r`x_b`}</M>: source sentence <M>b</M>; <M>{r`y_{b,t}`}</M>: its <M>t</M>-th target token (the label); <M>{r`y_{b,<t}`}</M>: the target tokens before it (the shifted decoder input).</li>
        <li><M>{r`p_\theta(\cdot)`}</M>: the softmax of the logits at position <M>t</M>; <M>{r`\theta`}</M> stands for all the weights.</li>
        <li><M>N</M>: the number of non-padding target tokens in the batch. Padded positions are skipped.</li>
      </Where>
      <p>
        One forward pass with teacher forcing (lesson 7) evaluates every term of the sum for a whole batch.
      </p>

      <H2 n="8.2">Label smoothing</H2>
      <p>
        Plain cross-entropy pushes the probability of the correct token toward 1, which requires ever larger logits. The paper softens the
        target instead (<PaperRef s="5.4" />, <M>{r`\epsilon_{ls} = 0.1`}</M>): the target distribution puts <M>{r`1 - \epsilon`}</M> on the correct token
        and spreads <M>{r`\epsilon`}</M> uniformly over the vocabulary,
      </p>
      <MB>{r`q_i = (1 - \epsilon)\,[\,i = y\,] + \frac{\epsilon}{V}, \qquad \mathcal{L}_{ls} = -\sum_{i=1}^{V} q_i \log p_i`}</MB>
      <p>
        <strong>Worked example.</strong> <M>{r`V = 4`}</M>, predicted <M>{r`p = [${p.join(', ')}]`}</M>, correct token 0. Plain loss:{' '}
        <M>{r`-\ln 0.7 = ${fmt(plain, 3)}`}</M>. Smoothed target <M>{r`q = [${q.map((v) => fmt(v, 3)).join(', ')}]`}</M>, so{' '}
        <M>{r`\mathcal{L}_{ls} = ${q.map((qi, i) => `${fmt(qi, 3)} \\cdot ${fmt(-Math.log(p[i]), 3)}`).join(' + ')} = ${fmt(smooth, 3)}`}</M>.
      </p>
      <Callout kind="paper">
        <p>“This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.” You will see the first half of that sentence in your own numbers in lesson 9: the smoothed training loss cannot go below the entropy of <M>q</M>, even for a perfect model.</p>
      </Callout>
      <Code code={SRC.paperModel} region="loss" title="tfs/paper/model.py" />
      <p>
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html" target="_blank" rel="noreferrer"><code>F.cross_entropy</code></a>{' '}
        takes <strong>raw logits</strong>, not probabilities, and applies the log-softmax itself (lesson 12 explains why that matters).
      </p>

      <H2 n="8.3">Optimiser and learning-rate schedule</H2>
      <p>
        The paper uses Adam with <M>{r`\beta_1 = 0.9`}</M>, <M>{r`\beta_2 = 0.98`}</M>, <M>{r`\epsilon = 10^{-9}`}</M> (lesson 13 derives Adam) and varies the
        learning rate during training (<PaperRef s="5.3" />):
      </p>
      <MB>{r`lrate = \dm^{-0.5} \cdot \min\!\big(step^{-0.5},\; step \cdot warmup\_steps^{-1.5}\big)`}</MB>
      <Where>
        <li><M>step</M>: the number of the current update, starting at 1.</li>
        <li><M>{r`warmup\_steps = 4000`}</M> in the paper. While <M>{r`step < warmup\_steps`}</M> the second term is smaller: the rate grows linearly.</li>
        <li>Afterwards the first term is smaller: the rate decays like <M>{r`1/\sqrt{step}`}</M>. The two meet at the peak, <M>{r`(\dm \cdot warmup\_steps)^{-0.5}`}</M>.</li>
      </Where>
      <p>
        <strong>Why warm up?</strong> Adam divides each gradient by a running estimate of its typical size. In the first steps that estimate is
        built from very few samples, and the randomly initialised network produces large, erratic gradients; full-size steps then can throw the
        weights somewhere bad. Starting small gives the statistics time to settle.
      </p>
      <ScheduleExplorer />
      <Code code={SRC.schedule} region="noam" title="tfs/paper/schedule.py" />
      <Code code={SRC.paperTrain} region="optimizer" title="tfs/paper/train.py" />

      <H2 n="8.4">What the paper trained on</H2>
      <Table
        head={['', 'Paper', 'Section']}
        rows={[
          ['Data', 'WMT 2014 English–German, about 4.5 million sentence pairs; English–French, 36 million', <PaperRef s="5.1" short />],
          ['Tokens', 'byte-pair encoding, shared vocabulary of about 37,000 (En–De)', <PaperRef s="5.1" short />],
          ['Batch', 'about 25,000 source tokens and 25,000 target tokens', <PaperRef s="5.1" short />],
          ['Hardware', '8 NVIDIA P100 GPUs', <PaperRef s="5.2" short />],
          ['Schedule', 'base: 100,000 steps, 12 hours. big: 300,000 steps, 3.5 days', <PaperRef s="5.2" short />],
          ['Regularisation', 'residual dropout 0.1, label smoothing 0.1', <PaperRef s="5.4" short />],
          ['Decoding', 'beam search, beam 4, length penalty 0.6; average of the last 5 checkpoints (base)', <PaperRef s="6.1" short />],
          ['Result', '28.4 BLEU English–German (big), 41.8 BLEU English–French (big)', <PaperRef s="6.1" short />],
        ]}
      />

      <H2 n="8.5">Complexity: why self-attention</H2>
      <p>
        <PaperRef s="4" /> compares layer types that map a sequence of <M>n</M> vectors of width <M>d</M> to another such sequence, on three
        criteria: work per layer, how much of it must be done sequentially, and how many layers a signal must cross to get from any position
        to any other.
      </p>
      <Table
        head={['Layer type', 'Complexity per layer', 'Sequential operations', 'Maximum path length']}
        rows={[
          [<strong>Self-attention</strong>, <M>{r`O(n^2 \cdot d)`}</M>, <M>{r`O(1)`}</M>, <M>{r`O(1)`}</M>],
          ['Recurrent', <M>{r`O(n \cdot d^2)`}</M>, <M>{r`O(n)`}</M>, <M>{r`O(n)`}</M>],
          ['Convolutional', <M>{r`O(k \cdot n \cdot d^2)`}</M>, <M>{r`O(1)`}</M>, <M>{r`O(\log_k n)`}</M>],
          ['Self-attention (restricted)', <M>{r`O(r \cdot n \cdot d)`}</M>, <M>{r`O(1)`}</M>, <M>{r`O(n/r)`}</M>],
        ]}
      />
      <Where>
        <li><M>n</M>: sequence length; <M>d</M>: representation width; <M>k</M>: convolution kernel size; <M>r</M>: neighbourhood size for restricted attention.</li>
        <li><strong>Where <M>{r`n^2 d`}</M> comes from:</strong> the score matrix <M>{r`QK^{\top}`}</M> has <M>{r`n \times n`}</M> entries and each is a dot product of <M>d</M> numbers.</li>
        <li><strong>Sequential operations</strong>: a recurrent network must process token <M>t</M> before token <M>{r`t+1`}</M>; attention computes all positions at once, which is what GPUs are good at.</li>
        <li><strong>Path length</strong>: in self-attention any two positions are connected in one layer, which makes long-range dependencies easier to learn.</li>
      </Where>
      <p>
        <strong>Worked example.</strong> A sentence of <M>{r`n = 50`}</M> tokens with <M>{r`d = 512`}</M>: self-attention costs on the order of{' '}
        <M>{r`n^2 d = ${fmtInt(50 * 50 * 512)}`}</M> operations, a recurrent layer <M>{r`n d^2 = ${fmtInt(50 * 512 * 512)}`}</M>, ten times more. Self-attention
        is cheaper whenever <M>{r`n < d`}</M>, which holds for sentences. The quadratic term bites for long inputs: at <M>{r`n = 5000`}</M> it is{' '}
        <M>{r`${fmtInt(5000 * 5000 * 512)}`}</M> against <M>{r`${fmtInt(5000 * 512 * 512)}`}</M>. This trade-off is the reason context length is a budget you
        will spend deliberately in Part 2.
      </p>

      <Exercise title="Schedule and cost">
        <Prompt>
          <ol>
            <li>Compute the peak learning rate of the paper's base model (<M>{r`\dm = 512`}</M>, <M>{r`warmup\_steps = 4000`}</M>) and of this course's toy translator (<M>{r`\dm = 16`}</M>, 400 warm-up steps).</li>
            <li>What is the learning rate of the base model at step 1000 and at step 16,000?</li>
            <li>How many attention scores does one head compute for a sequence of 100 tokens? Of 1000 tokens? What does this say about doubling the context length?</li>
            <li>With label smoothing <M>{r`\epsilon = 0.1`}</M> and <M>{r`V = 4`}</M>, what is the lowest loss any model can reach on a single example?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li><M>{r`(512 \cdot 4000)^{-0.5} = ${((512 * 4000) ** -0.5).toExponential(2)}`}</M>; <M>{r`(16 \cdot 400)^{-0.5} = ${fmt((16 * 400) ** -0.5, 4)}`}</M>. Narrow models get larger steps.</li>
            <li>Step 1000 is a quarter of the way through warm-up: <M>{r`${noam(1000, 512, 4000).toExponential(2)}`}</M>, a quarter of the peak. Step 16,000 is four times the warm-up, so the rate has decayed by <M>{r`\sqrt 4`}</M>: <M>{r`${noam(16000, 512, 4000).toExponential(2)}`}</M>, half the peak.</li>
            <li><M>{r`100^2 = 10{,}000`}</M> and <M>{r`1000^2 = 1{,}000{,}000`}</M>. Doubling the context quadruples the score matrix (memory and time) in every head of every layer.</li>
            <li>
              The loss is minimised when <M>{r`p = q`}</M>, where it equals the entropy of <M>q</M>:{' '}
              <M>{r`-(0.925 \ln 0.925 + 3 \cdot 0.025 \ln 0.025) = ${fmt(-(0.925 * Math.log(0.925) + 3 * 0.025 * Math.log(0.025)), 3)}`}</M>. Not zero: a smoothed loss has a floor.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
