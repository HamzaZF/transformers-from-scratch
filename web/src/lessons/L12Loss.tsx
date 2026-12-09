import { Code } from '../components/Code';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { softmaxRow } from '../lib/attention';
import { fmt } from '../lib/format';
import { useRun } from '../lib/runs';
import { SRC } from '../lib/sources';

const LOGITS = [2.0, 1.0, 0.1, -1.0];
const TOKENS = ['a', 'b', 'c', 'd'];
const TARGET = 1;

export default function L12() {
  const smoke = useRun('char_smoke').data;
  const ts = useRun('tinystories_small').data;
  const p = softmaxRow(LOGITS);
  const loss = -Math.log(p[TARGET]);
  const grad = p.map((pi, i) => pi - (i === TARGET ? 1 : 0));
  const lr = 1.0;
  const stepped = LOGITS.map((z, i) => z - lr * grad[i]);
  const p2 = softmaxRow(stepped);
  const loss2 = -Math.log(p2[TARGET]);
  const lse = Math.log(LOGITS.reduce((s, z) => s + Math.exp(z), 0));
  // the "softmax twice" bug
  const wrong = -Math.log(softmaxRow(p)[TARGET]);
  const first = (run: typeof smoke) => run?.metrics[0];
  return (
    <>
      <H2 n="12.1">Intuition</H2>
      <p>
        At every position the model outputs one number per vocabulary entry, the <strong>logits</strong>. Bigger means “more likely next”. Training
        needs a single number that says how wrong those scores were, given the token that actually came next. The standard choice is to turn the
        logits into probabilities and take the negative logarithm of the probability assigned to the correct token:
      </p>
      <ul>
        <li>probability 1 on the correct token → loss 0;</li>
        <li>probability 0.5 → loss <M>{r`\ln 2 = 0.69`}</M>;</li>
        <li>probability 0.01 → loss 4.6. Being confidently wrong is punished hard.</li>
      </ul>

      <H2 n="12.2">The equations</H2>
      <MB>{r`p_i = \softmax(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}, \qquad \ell(z, y) = -\log p_y = -z_y + \log \sum_{j=1}^{V} e^{z_j}`}</MB>
      <MB>{r`\mathcal{L} = \frac{1}{B\,T} \sum_{b=1}^{B} \sum_{t=1}^{T} \ell\big(z_{b,t},\; y_{b,t}\big)`}</MB>
      <Where>
        <li><M>{r`z \in \R^{V}`}</M>: the logits at one position; <M>V</M>: vocabulary size.</li>
        <li><M>{r`y \in \{1, \dots, V\}`}</M>: the index of the correct next token (the label).</li>
        <li><M>{r`p_y`}</M>: the probability the model gave to the correct token.</li>
        <li><M>{r`\mathcal{L}`}</M>: the mean over all <M>{r`B \cdot T`}</M> positions of the batch, in <em>nats per token</em> (natural logarithm).</li>
      </Where>
      <p>
        This is the <strong>cross-entropy</strong> between the one-hot label distribution and the model's distribution. Minimising it is the same as
        maximising the probability the model assigns to the training text (lesson 11's product, after taking logs).
      </p>

      <H2 n="12.3">Why the loss takes raw logits</H2>
      <p>
        The right-hand form above, <M>{r`-z_y + \log\sum_j e^{z_j}`}</M>, never computes a probability. That matters numerically: if a logit is 100,{' '}
        <M>{r`e^{100}`}</M> overflows 32-bit floats; if the correct token's probability underflows to 0, <M>{r`\log 0 = -\infty`}</M> and the gradient is
        garbage. The log-sum-exp is computed stably by factoring out the largest logit:{' '}
        <M>{r`\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}`}</M> with <M>{r`m = \max_j z_j`}</M>.
      </p>
      <p>
        PyTorch's <a href="https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html" target="_blank" rel="noreferrer"><code>cross_entropy</code></a>{' '}
        does exactly this: it expects <strong>unnormalised logits</strong> and applies log-softmax internally. Passing probabilities to it is a
        classic bug. It runs without error and even trains a little, but it applies softmax twice.
      </p>

      <H2 n="12.4">Worked example</H2>
      <p>A vocabulary of four tokens, logits <M>{r`z = [${LOGITS.join(',\\ ')}]`}</M>, and the correct next token is “{TOKENS[TARGET]}”.</p>
      <Table
        numeric={[1, 2, 3, 4]}
        head={['token', <M>{r`z_i`}</M>, <M>{r`e^{z_i}`}</M>, <M>{r`p_i`}</M>, <>gradient <M>{r`p_i - [i = y]`}</M></>]}
        rows={TOKENS.map((t, i) => [
          <span>{t}{i === TARGET ? ' ← correct' : ''}</span>, fmt(LOGITS[i], 1), fmt(Math.exp(LOGITS[i]), 3), fmt(p[i], 4), fmt(grad[i], 4),
        ])}
      />
      <div className="arith">
        Σ exp = {fmt(LOGITS.reduce((s, z) => s + Math.exp(z), 0), 3)}, &nbsp; log Σ exp = {fmt(lse, 4)}<br />
        loss = −z<sub>y</sub> + log Σ exp = −{fmt(LOGITS[TARGET], 1)} + {fmt(lse, 4)} = <strong>{fmt(loss, 4)}</strong> &nbsp; (check: −ln {fmt(p[TARGET], 4)} = {fmt(loss, 4)})<br />
        perplexity = e<sup>{fmt(loss, 4)}</sup> = {fmt(Math.exp(loss), 3)}
      </div>
      <p style={{ marginTop: 12 }}>
        The softmax-twice bug on the same numbers: feeding <M>p</M> instead of <M>z</M> gives a “loss” of {fmt(wrong, 4)} instead of {fmt(loss, 4)}. Probabilities
        lie in [0, 1], so a second softmax flattens them toward uniform; the loss can then never get far below <M>{r`\ln V`}</M>, and gradients are tiny.
      </p>

      <H2 n="12.5">The gradient, derived</H2>
      <p>Differentiate <M>{r`\ell = -z_y + \log\sum_j e^{z_j}`}</M> with respect to one logit <M>{r`z_i`}</M>:</p>
      <MB>{r`\frac{\partial \ell}{\partial z_i} = -[\,i = y\,] + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - [\,i = y\,]`}</MB>
      <p>
        In words: <em>predicted probability minus target probability</em>. For the correct token the gradient is <M>{r`p_y - 1 < 0`}</M>, so gradient
        descent raises its logit; for every other token it is <M>{r`p_i > 0`}</M>, so their logits are lowered, each in proportion to how much
        probability it wrongly received. The gradients sum to zero. In the table above, one gradient-descent step on the logits with learning rate
        1 gives <M>{r`z' = [${stepped.map((v) => fmt(v, 3)).join(',\\ ')}]`}</M> and the loss falls from {fmt(loss, 3)} to {fmt(loss2, 3)}.
      </p>

      <H2 n="12.6">Backpropagation in one page</H2>
      <p>
        The logits are not free parameters; they are the end of a long computation. Backpropagation is the chain rule applied backward through
        that computation, reusing intermediate results so that <em>all</em> parameter gradients cost about as much as one extra forward pass.
        Each operation only needs to know its local rule:
      </p>
      <Table
        head={['Operation (forward)', 'Given ∂L/∂output, the backward step computes']}
        rows={[
          [<M>{r`y = xW + b`}</M>, <span><M>{r`\partial L/\partial W = x^{\top}\,\partial L/\partial y`}</M>, <M>{r`\partial L/\partial b = \sum \partial L/\partial y`}</M>, <M>{r`\partial L/\partial x = \partial L/\partial y\; W^{\top}`}</M></span>],
          [<span>residual <M>{r`y = x + f(x)`}</M></span>, <span><M>{r`\partial L/\partial x = \partial L/\partial y + (\text{gradient through } f)`}</M>: the incoming gradient passes straight through, plus a correction</span>],
          [<span>embedding lookup <M>{r`y = E[\text{id}]`}</M></span>, <span>adds <M>{r`\partial L/\partial y`}</M> to row <M>{r`\text{id}`}</M> of <M>{r`\partial L/\partial E`}</M>; rows of unused tokens get zero</span>],
          [<span>softmax + cross-entropy</span>, <M>{r`\partial L/\partial z = (p - \text{onehot}(y)) / (B\,T)`}</M>],
        ]}
      />
      <p>
        <code>loss.backward()</code> walks the recorded graph from the loss to every parameter and stores the result in each parameter's{' '}
        <code>.grad</code>. Two facts from earlier lessons now pay off. The residual rule is why deep stacks train: every block receives the
        gradient of the block above <em>unchanged</em> plus its own contribution. And the causal mask shows up in the backward pass too: no
        gradient flows from the loss at position <M>t</M> to anything computed from later positions
        (<code>tests/test_gpt_causality.py::test_no_gradient_flows_from_a_logit_to_later_positions</code>).
      </p>

      <H2 n="12.7">Perplexity</H2>
      <MB>{r`\text{PPL} = e^{\mathcal{L}}`}</MB>
      <p>
        Perplexity is the loss on a more intuitive scale: the model is as uncertain as if it were choosing uniformly among <M>{r`\text{PPL}`}</M>{' '}
        tokens. A model that knows nothing has perplexity <M>V</M> (loss <M>{r`\ln V`}</M>); a perfect model of a deterministic text has perplexity 1.
        Perplexities are only comparable between models that use the <em>same tokenizer</em>, because a “token” means something different in each;
        dividing the loss by the average number of characters per token (bits per character) gives a fairer cross-tokenizer comparison.
      </p>
      <Callout kind="result" title="A sanity check you can run before training anything">
        <p>
          An untrained model should be about as good as uniform guessing, so its first loss should be close to <M>{r`\ln V`}</M>.
          {first(smoke) && <> Measured: the character model (<M>{r`V = ${smoke!.summary.data.vocab_size}`}</M>, <M>{r`\ln V = ${fmt(Math.log(smoke!.summary.data.vocab_size), 3)}`}</M>) started at validation loss <strong>{fmt(first(smoke)!.val_loss, 3)}</strong>.</>}
          {first(ts) && <> The TinyStories model (<M>{r`V = ${ts!.summary.data.vocab_size}`}</M>, <M>{r`\ln V = ${fmt(Math.log(ts!.summary.data.vocab_size), 3)}`}</M>) started at <strong>{fmt(first(ts)!.val_loss, 3)}</strong>.</>}
          {' '}A first loss far above <M>{r`\ln V`}</M> means badly scaled logits (an initialisation or normalisation bug); far below means the model can
          see its labels (a masking or data bug).
        </p>
      </Callout>

      <H2 n="12.8">PyTorch</H2>
      <Code code={SRC.gptModel} region="gpt" title="tfs/gpt/model.py · the loss is the last four lines of forward()" />
      <Shapes rows={[
        [<code>logits</code>, '(B, T, V)', 'raw scores'],
        [<code>logits.view(B * T, V)</code>, '(B·T, V)', 'cross_entropy wants one row per prediction'],
        [<code>targets.view(B * T)</code>, '(B·T,)', 'one class index per prediction'],
        [<code>loss</code>, '()', 'a scalar: the mean over all B·T positions'],
      ]} />

      <Exercise title="Loss by hand">
        <Prompt>
          <ol>
            <li>Logits <M>{r`[0, 0, 0]`}</M> and <M>{r`[3, 0, 0]`}</M>, correct token is index 0 in both cases. Compute both losses and perplexities.</li>
            <li>You build a character model with <M>{r`V = 65`}</M>. What loss do you expect at step 0? Your run prints 6.2. Name two possible causes.</li>
            <li>Why is the gradient of the loss with respect to the logits bounded, whatever the logits are? Why is that helpful?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Uniform: <M>{r`p_0 = 1/3`}</M>, loss <M>{r`\ln 3 = ${fmt(Math.log(3), 4)}`}</M>, perplexity 3. Second: <M>{r`p_0 = e^3/(e^3 + 2) = ${fmt(Math.exp(3) / (Math.exp(3) + 2), 4)}`}</M>,
              loss <M>{r`${fmt(-Math.log(Math.exp(3) / (Math.exp(3) + 2)), 4)}`}</M>, perplexity <M>{r`${fmt((Math.exp(3) + 2) / Math.exp(3), 3)}`}</M>.
            </li>
            <li>
              <M>{r`\ln 65 = ${fmt(Math.log(65), 3)}`}</M>. A loss of 6.2 means the model is confidently wrong at initialisation: logits far too large. Typical
              causes: weights initialised with too large a standard deviation; a missing final layer norm in a pre-norm model; an embedding multiplied
              by a large constant; or labels that do not line up with the inputs (though that alone gives about <M>{r`\ln V`}</M>, not more).
            </li>
            <li>
              Each component is <M>{r`p_i - [i = y]`}</M>, which lies in <M>{r`[-1, 1]`}</M>. However wrong the model is, the error signal entering the network
              from one position has bounded size, which keeps a single bad example from producing an arbitrarily large update. (The gradient with
              respect to <em>weights</em> can still be large, which is what clipping handles in the next lesson.)
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
