import { useMemo, useState } from 'react';
import { Code } from '../components/Code';
import { LineChart } from '../components/LineChart';
import { M, MB, r } from '../components/Tex';
import { Exercise, H2, Prompt, Solution, Table, Where } from '../components/ui';
import { fmt, fmtInt } from '../lib/format';
import { SRC } from '../lib/sources';

const cosine = (step: number, lr: number, minLr: number, warmup: number, maxSteps: number) => {
  if (step < warmup) return (lr * (step + 1)) / warmup;
  const progress = Math.min(1, (step - warmup) / Math.max(1, maxSteps - warmup));
  return minLr + 0.5 * (lr - minLr) * (1 + Math.cos(Math.PI * progress));
};

function ScheduleExplorer() {
  const [warmup, setWarmup] = useState(100);
  const [minRatio, setMinRatio] = useState(0.1);
  const maxSteps = 2000;
  const lr = 2e-3;
  const pts = useMemo(() => Array.from({ length: 201 }, (_, i) => i * 10), []);
  // the paper's schedule, rescaled to peak at the same step and height, for comparison
  const noam = (s: number) => lr * Math.min(Math.sqrt(warmup / Math.max(1, s)), Math.max(1, s) / warmup);
  return (
    <div className="lab-panel">
      <div className="lab-controls" style={{ marginBottom: 10 }}>
        <div>
          <div className="label">warmup_steps</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[0, 100, 400].map((v) => <button key={v} aria-pressed={warmup === v} onClick={() => setWarmup(v)}>{v}</button>)}
          </div>
        </div>
        <div>
          <div className="label">min_lr / lr</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[0, 0.1, 0.5].map((v) => <button key={v} aria-pressed={minRatio === v} onClick={() => setMinRatio(v)}>{v}</button>)}
          </div>
        </div>
      </div>
      <LineChart
        ariaLabel="Learning-rate schedules against training step"
        series={[
          { id: 'cos', label: 'warm-up + cosine (this course)', color: 'var(--q)', points: pts.map((s) => ({ x: s, y: cosine(s, lr, lr * minRatio, Math.max(1, warmup), maxSteps) * 1000 })) },
          { id: 'noam', label: '2017 paper schedule, same peak', color: 'var(--k)', dashed: true, points: pts.map((s) => ({ x: s, y: (warmup ? noam(s) : lr * Math.min(1, 1 / Math.sqrt(Math.max(1, s) / 1))) * 1000 })) },
        ]}
        xLabel="optimiser step" yLabel="learning rate × 10⁻³" height={250} yFormat={(y) => fmt(y, 3)} xFormat={(x) => fmtInt(x)} yDomain={[0, lr * 1000 * 1.08]}
      />
    </div>
  );
}

export default function L13() {
  // one AdamW step on a single scalar parameter
  const theta = 1.0, g = 0.5, eta = 0.001, b1 = 0.9, b2 = 0.99, eps = 1e-8, lambda = 0.1;
  const m1 = (1 - b1) * g;
  const v1 = (1 - b2) * g * g;
  const mHat = m1 / (1 - b1);
  const vHat = v1 / (1 - b2);
  const adamStep = (eta * mHat) / (Math.sqrt(vHat) + eps);
  const decayStep = eta * lambda * theta;
  const theta1 = theta - adamStep - decayStep;
  // clipping example
  const grads = [3, -4, 12];
  const norm = Math.sqrt(grads.reduce((s, x) => s + x * x, 0));
  const clipped = grads.map((x) => x / norm);
  const T = { lr: 2e-3, min: 2e-4, warm: 100, max: 2000 };
  return (
    <>
      <H2 n="13.1">Intuition</H2>
      <p>
        Backpropagation tells you, for every weight, which direction would lower the loss on the current batch. The optimiser decides how far to
        move. Plain gradient descent uses the same step size for every weight, which works poorly here: a Transformer's weights see gradients of
        very different sizes (embeddings of rare tokens, layer-norm gains, large matrices), and the loss surface is steep in some directions and
        flat in others.
      </p>
      <p>
        <strong>Adam</strong> keeps two running averages per weight, the gradient and its square, and divides one by the root of the other. The
        result is a step whose size is roughly the same for every weight regardless of the raw gradient scale. <strong>AdamW</strong> adds weight
        decay done correctly. Three more knobs make it reliable: a learning-rate <strong>schedule</strong>, gradient <strong>clipping</strong>, and
        choosing which parameters are decayed.
      </p>

      <H2 n="13.2">AdamW, equation by equation</H2>
      <p>For each parameter <M>{r`\theta`}</M>, at step <M>t</M> with gradient <M>{r`g_t = \partial \mathcal{L} / \partial \theta`}</M>:</p>
      <MB>{r`\begin{aligned}
        m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t && \text{running mean of gradients (momentum)} \\
        v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 && \text{running mean of squared gradients} \\
        \hat m_t &= \frac{m_t}{1 - \beta_1^t}, \quad \hat v_t = \frac{v_t}{1 - \beta_2^t} && \text{bias correction} \\
        \theta_t &= \theta_{t-1} - \eta_t \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1} \right) && \text{update with decoupled weight decay}
      \end{aligned}`}</MB>
      <Where>
        <li><M>{r`\eta_t`}</M>: learning rate at step <M>t</M> (set by the schedule below).</li>
        <li><M>{r`\beta_1, \beta_2`}</M>: decay rates of the two averages. This course uses 0.9 and 0.99; the 2017 paper used 0.9 and 0.98.</li>
        <li><M>{r`m_0 = v_0 = 0`}</M>. Because they start at zero the early averages are too small; dividing by <M>{r`1 - \beta^t`}</M> undoes that bias.</li>
        <li><M>{r`\epsilon`}</M>: a tiny constant (<M>{r`10^{-8}`}</M>) that prevents division by zero.</li>
        <li><M>{r`\lambda`}</M>: weight-decay coefficient. “Decoupled” means the decay term is added to the step directly rather than to the gradient, so it is not rescaled by <M>{r`\sqrt{\hat v_t}`}</M>. That is the difference between AdamW and Adam with L2 regularisation.</li>
      </Where>
      <p>
        <strong>Worked example:</strong> one scalar weight <M>{r`\theta_0 = ${theta}`}</M>, first gradient <M>{r`g_1 = ${g}`}</M>, <M>{r`\eta = ${eta}`}</M>,{' '}
        <M>{r`\beta_1 = ${b1}`}</M>, <M>{r`\beta_2 = ${b2}`}</M>, <M>{r`\lambda = ${lambda}`}</M>.
      </p>
      <div className="arith">
        m₁ = (1 − {b1})·{g} = {fmt(m1, 4)} &nbsp;→&nbsp; m̂₁ = {fmt(m1, 4)} / (1 − {b1}) = {fmt(mHat, 4)}<br />
        v₁ = (1 − {b2})·{g}² = {fmt(v1, 5)} &nbsp;→&nbsp; v̂₁ = {fmt(v1, 5)} / (1 − {b2}) = {fmt(vHat, 4)}<br />
        Adam part: η · m̂₁ / (√v̂₁ + ε) = {eta} · {fmt(mHat, 2)} / {fmt(Math.sqrt(vHat), 2)} = {fmt(adamStep, 6)}<br />
        decay part: η · λ · θ₀ = {fmt(decayStep, 6)}<br />
        θ₁ = {theta} − {fmt(adamStep, 6)} − {fmt(decayStep, 6)} = <strong>{fmt(theta1, 6)}</strong>
      </div>
      <p style={{ marginTop: 12 }}>
        Notice what happened to the gradient's size: after bias correction <M>{r`\hat m_1 / \sqrt{\hat v_1} = g / |g| = \pm 1`}</M>. Adam's first step
        has length <M>{r`\eta`}</M> for <em>every</em> weight, whether its gradient was 0.5 or 500. That is the sense in which the learning rate in Adam is
        a step size in parameter units, and it is why learning rates around <M>{r`10^{-3}`}</M> work across very different models.
      </p>
      <Code code={SRC.gptTrain} region="optimizer" title="tfs/gpt/train.py" />
      <p>
        Weight decay is applied to the weight <em>matrices</em> only. Biases and layer-norm gains are few and are not where overfitting happens;
        shrinking a layer-norm gain toward 0 would just fight the normalisation. See{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html" target="_blank" rel="noreferrer"><code>torch.optim.AdamW</code></a>.
      </p>

      <H2 n="13.3">Learning-rate schedule</H2>
      <MB>{r`\eta_t = \begin{cases} \eta_{max} \cdot \dfrac{t + 1}{t_{warm}} & t < t_{warm} \\[2ex] \eta_{min} + \tfrac{1}{2}\,(\eta_{max} - \eta_{min}) \left(1 + \cos\!\Big(\pi\, \dfrac{t - t_{warm}}{t_{max} - t_{warm}}\Big)\right) & t \ge t_{warm} \end{cases}`}</MB>
      <Where>
        <li><M>{r`\eta_{max}`}</M>: peak learning rate (<code>lr</code>); <M>{r`\eta_{min}`}</M>: final learning rate (<code>min_lr</code>).</li>
        <li><M>{r`t_{warm}`}</M>: warm-up steps; <M>{r`t_{max}`}</M>: total steps. The cosine goes from 1 to −1 as training runs from the end of warm-up to the end.</li>
      </Where>
      <p>
        <strong>Warm-up</strong> has the same purpose as in the 2017 paper (lesson 8): Adam's variance estimate <M>{r`v_t`}</M> is unreliable for the
        first steps and the fresh network's gradients are erratic. <strong>Decay</strong> exists because a large step is good for covering distance
        early and bad for settling late: near a minimum, large steps bounce around it. The cosine shape is a convention; the paper's
        inverse-square-root decay does the same job with a longer tail.
      </p>
      <ScheduleExplorer />
      <Code code={SRC.gptTrain} region="lr_schedule" title="tfs/gpt/train.py" />

      <H2 n="13.4">Gradient clipping</H2>
      <MB>{r`g \leftarrow g \cdot \min\!\left(1,\; \frac{c}{\lVert g \rVert_2}\right), \qquad \lVert g \rVert_2 = \sqrt{\sum_{\text{all parameters}} g_i^2}`}</MB>
      <Where>
        <li><M>g</M>: the gradients of <em>all</em> parameters, treated as one long vector; <M>{r`\lVert g \rVert_2`}</M> is its global norm.</li>
        <li><M>c</M>: the clipping threshold (<code>grad_clip = 1.0</code>). If the norm is below <M>c</M> nothing happens.</li>
      </Where>
      <p>
        Occasionally a batch produces a gradient many times larger than usual (an unlucky batch early in training, or a sharp region of the loss
        surface). One such step can undo thousands of good ones. Clipping rescales the whole gradient so its length is at most <M>c</M>; the{' '}
        <em>direction</em> is preserved.
      </p>
      <p>
        <strong>Worked example.</strong> Three parameters with gradients <M>{r`[${grads.join(',\\ ')}]`}</M>: the norm is{' '}
        <M>{r`\sqrt{9 + 16 + 144} = ${fmt(norm, 0)}`}</M>. With <M>{r`c = 1`}</M> every component is multiplied by <M>{r`1/${fmt(norm, 0)}`}</M>, giving{' '}
        <M>{r`[${clipped.map((x) => fmt(x, 3)).join(',\\ ')}]`}</M>, a vector of length 1 pointing the same way.
      </p>
      <p>
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html" target="_blank" rel="noreferrer"><code>clip_grad_norm_</code></a>{' '}
        returns the norm <em>before</em> clipping. The training script logs it at every evaluation; it is one of the most useful numbers to watch.
        A norm that sits far above the threshold for the whole run means clipping is acting as a second, hidden learning-rate reduction.
      </p>

      <H2 n="13.5">One training step, complete</H2>
      <Code code={SRC.gptTrain} region="train_step" title="tfs/gpt/train.py" />
      <Table
        head={['Line', 'What it does', 'Lesson']}
        rows={[
          [<code>lr_at(step, t)</code>, 'look up this step\'s learning rate and write it into the optimiser', '13.3'],
          [<code>get_batch(...)</code>, 'sample B windows; y is x shifted by one', '11'],
          [<code>model(x, y)</code>, 'forward pass, then cross-entropy on raw logits', '10, 12'],
          [<code>zero_grad</code>, 'gradients accumulate by default; clear the previous step\'s', '—'],
          [<code>loss.backward()</code>, 'backpropagation', '12'],
          [<code>clip_grad_norm_</code>, 'cap the global gradient norm', '13.4'],
          [<code>optimizer.step()</code>, 'the AdamW update', '13.2'],
        ]}
      />

      <Exercise title="Step sizes">
        <Prompt>
          <ol>
            <li>With the smoke-test settings (<code>lr = 0.002</code>, <code>min_lr = 0.0002</code>, 100 warm-up steps, 2000 steps), what is the learning rate at steps 0, 49, 99, 1050 and 2000?</li>
            <li>A gradient has global norm 0.4 and <code>grad_clip = 1.0</code>. What does clipping do? What if the norm is 25?</li>
            <li>You resume a run from a checkpoint that stored the model weights but not the optimiser state. What goes wrong in the first steps, in terms of <M>{r`m_t`}</M> and <M>{r`v_t`}</M>?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Warm-up is linear in <M>{r`t + 1`}</M>: step 0 → <M>{r`${cosine(0, T.lr, T.min, T.warm, T.max).toExponential(1)}`}</M>, step 49 → <M>{r`${fmt(cosine(49, T.lr, T.min, T.warm, T.max), 4)}`}</M>,
              step 99 → <M>{r`${fmt(cosine(99, T.lr, T.min, T.warm, T.max), 4)}`}</M> (the peak). Step 1050 is halfway through the cosine:{' '}
              <M>{r`(0.002 + 0.0002)/2 = ${fmt(cosine(1050, T.lr, T.min, T.warm, T.max), 4)}`}</M>. Step 2000 → <M>{r`${fmt(cosine(2000, T.lr, T.min, T.warm, T.max), 4)}`}</M>, the floor.
            </li>
            <li>Norm 0.4: nothing, the factor is <M>{r`\min(1, 1/0.4) = 1`}</M>. Norm 25: every gradient is multiplied by <M>{r`1/25 = 0.04`}</M>.</li>
            <li>
              <M>{r`m`}</M> and <M>{r`v`}</M> restart at zero while the step counter <M>t</M> also restarts, so the bias correction makes the very next update a
              full-size <M>{r`\pm\eta`}</M> step for every weight (as in the worked example), based on a single noisy gradient and at whatever learning rate
              the schedule has reached. The loss typically jumps and takes a while to recover. This is why the checkpoint stores{' '}
              <code>optimizer.state_dict()</code>.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
