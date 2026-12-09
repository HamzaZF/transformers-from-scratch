import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';
import { GPT_TRACE_URL, type GptBlockTrace, TRANSLATION_TRACE_URL, type TranslationTrace, useJson } from '../lib/trace';
import { DecoderBlockScene } from '../scenes/DecoderBlockScene';

const LN_IN = [1, 2, 3, 6];
// A hand-sized feed-forward network: d_model = 2, d_ff = 3.
const W1 = [[1, -1, 0.5], [0.5, 1, -1]];
const B1 = [0, -0.5, 0.5];
const W2 = [[1, 0], [0, 1], [1, 1]];
const B2 = [0.1, -0.1];
const FF_IN = [2, 1];

export default function L06() {
  const { data: tr } = useJson<TranslationTrace>(TRANSLATION_TRACE_URL);
  const { data: gpt } = useJson<GptBlockTrace>(GPT_TRACE_URL);
  const mean = LN_IN.reduce((a, b) => a + b, 0) / LN_IN.length;
  const variance = LN_IN.reduce((a, b) => a + (b - mean) ** 2, 0) / LN_IN.length;
  const lnOut = LN_IN.map((v) => (v - mean) / Math.sqrt(variance));
  const pre = B1.map((b, j) => FF_IN[0] * W1[0][j] + FF_IN[1] * W1[1][j] + b);
  const hidden = pre.map((v) => Math.max(0, v));
  const ffOut = B2.map((b, j) => hidden.reduce((s, h, k) => s + h * W2[k][j], 0) + b);
  return (
    <>
      <H2 n="6.1">Intuition</H2>
      <p>
        Attention moves information between positions. Two more ingredients turn it into a layer that can be stacked many times.
        A <strong>feed-forward network</strong> lets each position process what it has just gathered, on its own. And every sub-layer is wrapped
        in a <strong>residual connection</strong> followed by <strong>layer normalisation</strong>, which is what makes a deep stack trainable.
      </p>
      <p>
        A useful picture: each position owns a vector, the <em>residual stream</em>, that flows upward through the layers. A sub-layer reads the
        stream, computes a correction, and <em>adds</em> it back. Nothing is ever overwritten; layers accumulate edits.
      </p>

      <H2 n="6.2">The wrapper: residual connection and layer norm</H2>
      <MB>{r`\text{output} = \LN\big(x + \text{Sublayer}(x)\big)`}</MB>
      <p>
        This is the paper's arrangement, now called <strong>post-norm</strong> because the normalisation comes after the addition. In training,
        dropout is applied to <M>{r`\text{Sublayer}(x)`}</M> before it is added (<PaperRef s="5.4" short />).
      </p>
      <p>
        <strong>Why the residual?</strong> By the chain rule, <M>{r`\partial(x + f(x))/\partial x = I + \partial f / \partial x`}</M>. The identity
        term gives the gradient a direct path from the loss to every layer below, however deep the stack; without it the signal would have to
        survive a long product of Jacobians. It also means a freshly initialised sub-layer, whose output is small, starts as a small
        perturbation of the identity rather than as noise.
      </p>
      <p><strong>Layer normalisation</strong> rescales each position's vector separately, using statistics over its <M>{r`\dm`}</M> features:</p>
      <MB>{r`\LN(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \mu = \frac{1}{\dm}\sum_{c} x_c, \quad \sigma^2 = \frac{1}{\dm}\sum_{c} (x_c - \mu)^2`}</MB>
      <Where>
        <li><M>{r`x \in \R^{\dm}`}</M>: the vector at <em>one</em> position. Nothing is shared across positions or across the batch.</li>
        <li><M>{r`\mu, \sigma^2`}</M>: mean and (population) variance of that vector's own entries.</li>
        <li><M>{r`\gamma, \beta \in \R^{\dm}`}</M>: learned gain and bias, initialised to 1 and 0. <M>{r`\odot`}</M> is the element-wise product.</li>
        <li><M>{r`\epsilon`}</M>: a small constant (<M>{r`10^{-5}`}</M> in PyTorch) that prevents division by zero.</li>
      </Where>
      <p>
        <strong>Worked example.</strong> <M>{r`x = [${LN_IN.join(', ')}]`}</M>: <M>{r`\mu = ${fmt(mean, 0)}`}</M>, <M>{r`\sigma^2 = ${fmt(variance, 1)}`}</M>,{' '}
        <M>{r`\sigma = ${fmt(Math.sqrt(variance), 4)}`}</M>, so with <M>{r`\gamma = 1, \beta = 0`}</M> the output is{' '}
        <M>{r`[${lnOut.map((v) => fmt(v, 3)).join(',\\ ')}]`}</M>: mean 0, variance 1. Whatever the scale of the incoming vector, the next layer
        sees inputs of a predictable size.
      </p>

      <H2 n="6.3">The position-wise feed-forward network</H2>
      <MB>{r`\text{FFN}(x) = \max(0,\; xW_1 + b_1)\, W_2 + b_2`}</MB>
      <Where>
        <li><M>{r`W_1 \in \R^{\dm \times \dff}`}</M>, <M>{r`b_1 \in \R^{\dff}`}</M>: expand to the inner width <M>{r`\dff`}</M> (2048 in the paper, four times <M>{r`\dm`}</M>).</li>
        <li><M>{r`\max(0, \cdot)`}</M>: the ReLU non-linearity, applied element-wise.</li>
        <li><M>{r`W_2 \in \R^{\dff \times \dm}`}</M>, <M>{r`b_2 \in \R^{\dm}`}</M>: project back.</li>
        <li>The same <M>{r`W_1, W_2`}</M> are applied to every position independently (“two convolutions with kernel size 1”, <PaperRef s="3.3" short />), and each layer has its own.</li>
      </Where>
      <p>
        <strong>Worked example</strong> with <M>{r`\dm = 2`}</M>, <M>{r`\dff = 3`}</M> and input <M>{r`x = [${FF_IN.join(', ')}]`}</M>:
      </p>
      <div className="stage-body" style={{ margin: '10px 0' }}>
        <Matrix values={W1} digits={1} name="W₁" shape="(2, 3)" />
        <Matrix values={[B1]} digits={1} name="b₁" shape="(3,)" />
        <Matrix values={W2} digits={1} name="W₂" shape="(3, 2)" />
        <Matrix values={[B2]} digits={1} name="b₂" shape="(2,)" />
      </div>
      <div className="arith">
        x W₁ + b₁ = [{pre.map((v) => fmt(v, 1)).join(', ')}]<br />
        ReLU → [{hidden.map((v) => fmt(v, 1)).join(', ')}] &nbsp; (the negative entry is cut to 0)<br />
        · W₂ + b₂ = <strong>[{ffOut.map((v) => fmt(v, 1)).join(', ')}]</strong>
      </div>
      <p style={{ marginTop: 12 }}>
        Without the ReLU the two matrices would collapse into one linear map, and the whole Transformer would be attention-weighted
        averaging followed by linear maps. The non-linearity is where a position <em>computes</em> with what it gathered.
      </p>

      <H2 n="6.4">Assembling the layers</H2>
      <Table
        head={['', 'Sub-layer 1', 'Sub-layer 2', 'Sub-layer 3']}
        rows={[
          [<strong>Encoder layer</strong>, 'self-attention over the source', 'feed-forward', '—'],
          [<strong>Decoder layer</strong>, 'masked self-attention over the target so far', 'cross-attention over the encoder output', 'feed-forward'],
        ]}
      />
      <p>
        The encoder is <M>{r`N = 6`}</M> identical encoder layers stacked; the decoder is <M>{r`N = 6`}</M> decoder layers (<PaperRef s="3.1" short />).
        “Identical” means same structure: every layer has its own weights.
      </p>
      <Code code={SRC.paperModel} region="ffn" title="tfs/paper/model.py" />
      <Code code={SRC.paperModel} region="encoder_layer" title="tfs/paper/model.py" />
      <Code code={SRC.paperModel} region="decoder_layer" title="tfs/paper/model.py" />
      <p>
        Official docs: <a href="https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html" target="_blank" rel="noreferrer">nn.LayerNorm</a>,{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html" target="_blank" rel="noreferrer">nn.Dropout</a>,{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.Linear.html" target="_blank" rel="noreferrer">nn.Linear</a>.
      </p>

      <H2 n="6.5">Tensor shapes through a decoder layer</H2>
      <Shapes rows={[
        [<code>y</code>, '(B, T, d_model)', 'target-side residual stream'],
        [<code>memory</code>, '(B, S, d_model)', 'encoder output, the same for every decoder layer'],
        [<code>self_attn(y, y, y, tgt_mask)</code>, '(B, T, d_model)', 'weights (B, h, T, T)'],
        [<code>cross_attn(y, memory, memory, src_mask)</code>, '(B, T, d_model)', 'weights (B, h, T, S): T queries, S keys'],
        [<code>ffn(y)</code>, '(B, T, d_model)', 'through (B, T, d_ff) inside'],
        [<code>norm(y + ...)</code>, '(B, T, d_model)', 'every sub-layer preserves the shape, so layers stack'],
      ]} />

      <H2 n="6.6">Trace real activations through a decoder layer</H2>
      <p>
        The scene below follows the target-side residual stream of the trained toy translator through one decoder layer. The left column is
        the stream; branches leave to the right and are added back. Every sheet is a real <M>{r`T \times \dm`}</M> tensor from the model; the panel
        shows its exact values.
      </p>
      {tr ? <DecoderBlockScene translation={tr} gpt={gpt} /> : <p className="muted">Loading the trace…</p>}

      <H2 n="6.7">The paper's base model in numbers</H2>
      <Table
        numeric={[1]}
        head={['Hyperparameter', 'Base model', 'Where']}
        rows={[
          ['Layers N (encoder and decoder each)', '6', <PaperRef s="3.1" short />],
          [<>Model width <M>{r`\dm`}</M></>, '512', <PaperRef s="3.1" short />],
          [<>Heads <M>h</M>, with <M>{r`\dk = d_v = 64`}</M></>, '8', <PaperRef s="3.2.2" short />],
          [<>Feed-forward width <M>{r`\dff`}</M></>, '2048', <PaperRef s="3.3" short />],
          [<>Dropout <M>{r`P_{drop}`}</M></>, '0.1', <PaperRef s="5.4" short />],
          ['Shared BPE vocabulary (English-German)', '≈ 37,000', <PaperRef s="5.1" short />],
          ['Parameters', '65 × 10⁶', <PaperRef s="6.2" short />],
        ]}
      />
      <Callout kind="note">
        <p>
          Lesson 10 returns to this scene with a second mode: the block of a GPT-style model, where the cross-attention sub-layer is gone and
          the layer norm has moved to the start of each branch.
        </p>
      </Callout>

      <Exercise title="Count the base model's parameters">
        <Prompt>
          <p>
            Using <M>{r`\dm = 512`}</M>, <M>{r`\dff = 2048`}</M>, <M>{r`N = 6`}</M>, <M>{r`V = 37{,}000`}</M>, attention projections without bias (as in this
            course's code), and one shared embedding matrix, count the parameters of (a) one multi-head attention, (b) one feed-forward network,
            (c) one encoder layer, (d) one decoder layer, (e) the whole model. Compare with the paper's 65 million.
          </p>
        </Prompt>
        <Solution>
          <ol type="a">
            <li><M>{r`4 \times 512^2 = 1{,}048{,}576`}</M>.</li>
            <li><M>{r`(512 \cdot 2048 + 2048) + (2048 \cdot 512 + 512) = 2{,}099{,}712`}</M>.</li>
            <li>Attention + FFN + two layer norms (<M>{r`2 \times 512`}</M> each): <M>{r`1{,}048{,}576 + 2{,}099{,}712 + 2{,}048 = 3{,}150{,}336`}</M>.</li>
            <li>Two attentions + FFN + three layer norms: <M>{r`2{,}097{,}152 + 2{,}099{,}712 + 3{,}072 = 4{,}199{,}936`}</M>.</li>
            <li>
              <M>{r`6 \times 3{,}150{,}336 + 6 \times 4{,}199{,}936 + 37{,}000 \times 512 = 63{,}045{,}632`}</M>. The paper reports{' '}
              <M>{r`65 \times 10^6`}</M>; the exact figure depends on the precise vocabulary size and on bias terms that the paper does not spell out.{' '}
              <code>tests/test_paper_model.py</code> builds this model and checks the count.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
