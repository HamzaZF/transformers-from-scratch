import { Code } from '../components/Code';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { fmtInt } from '../lib/format';
import { SRC } from '../lib/sources';
import { GPT_TRACE_URL, type GptBlockTrace, TRANSLATION_TRACE_URL, type TranslationTrace, useJson } from '../lib/trace';
import { DecoderBlockScene } from '../scenes/DecoderBlockScene';

function gptParams(V: number, T: number, d: number, L: number) {
  const attn = 4 * (d * d + d);
  const mlp = d * 4 * d + 4 * d + (4 * d * d + d);
  const norms = 2 * 2 * d;
  const block = attn + mlp + norms;
  return { tok: V * d, pos: T * d, attn, mlp, norms, block, final: 2 * d, total: V * d + T * d + L * block + 2 * d };
}

export default function L10() {
  const { data: tr } = useJson<TranslationTrace>(TRANSLATION_TRACE_URL);
  const { data: gpt, error: gptError } = useJson<GptBlockTrace>(GPT_TRACE_URL);
  const smoke = gptParams(49, 64, 64, 2);
  const ts = gptParams(2048, 128, 128, 4);
  return (
    <>
      <H2 n="10.1">Intuition</H2>
      <p>
        The 2017 model answers “given a source sentence, what is its translation?”. A language model answers a more basic question:
        “given some text, what comes next?”. There is no source sentence, so there is nothing for an encoder to encode.
      </p>
      <p>
        Take the 2017 decoder and delete everything that touched the encoder. The cross-attention sub-layer has no memory to read, so it goes.
        What remains in each layer is masked self-attention and a feed-forward network. Stack those, train the stack to predict each token
        of ordinary text from the tokens before it, and you have the architecture of GPT. Every concept from Part 1 carries over; the model
        just gets simpler.
      </p>

      <H2 n="10.2">Exactly what changes</H2>
      <Table
        head={['', '2017 translation model (Part 1)', 'This course\'s language model (Part 2)', 'Origin of the change']}
        rows={[
          [<strong>Encoder</strong>, 'N encoder layers read the source', <strong>removed</strong>, 'no source sequence exists'],
          [<strong>Cross-attention</strong>, 'second sub-layer of every decoder layer', <strong>removed</strong>, 'nothing to attend to'],
          [<strong>Masked self-attention</strong>, 'first sub-layer of every decoder layer', 'kept, unchanged', '—'],
          [<strong>Feed-forward network</strong>, <>ReLU, <M>{r`\dff = 4\,\dm`}</M></>, <>GELU, <M>{r`4\,\dm`}</M></>, 'GPT-1 and GPT-2 use GELU'],
          [<strong>Position information</strong>, 'fixed sinusoids', 'learned embedding per position', 'GPT-1; the 2017 paper found both work'],
          [<strong>Layer norm placement</strong>, <>after the residual add: <M>{r`\LN(x + f(x))`}</M></>, <>before the sub-layer: <M>{r`x + f(\LN(x))`}</M>, plus one final norm</>, 'GPT-2'],
          [<strong>Token streams</strong>, 'source, shifted target, labels', 'one stream; labels are the same text shifted by one', 'next-token prediction'],
          [<strong>Objective</strong>, <M>{r`p(y_t \mid y_{<t},\, x)`}</M>, <M>{r`p(x_t \mid x_{<t})`}</M>, 'no conditioning input'],
          [<strong>Weight sharing</strong>, 'source emb. = target emb. = output layer', 'token emb. = output layer', 'only one embedding left'],
          [<strong>Embedding scale</strong>, <>× <M>{r`\sqrt{\dm}`}</M></>, 'none', 'GPT-2 convention'],
          [<strong>Initialisation</strong>, 'not specified in the paper', <>N(0, 0.02); residual projections ÷ <M>{r`\sqrt{2L}`}</M></>, 'GPT-2'],
        ]}
      />
      <Callout kind="note" title="Lineage">
        <p>
          GPT-1 (Radford et al., 2018) was this deletion applied literally: a 12-layer decoder-only Transformer with learned positions and
          post-norm. The GPT-2 report (Radford et al., 2019, section 2.3) then moved layer normalisation to the input of each sub-block, added a
          final layer normalisation after the last block, and scaled the weights of residual layers at initialisation by <M>{r`1/\sqrt{N}`}</M> where{' '}
          <M>N</M> is the number of residual layers. This course's model follows GPT-2's arrangement.
        </p>
      </Callout>

      <H2 n="10.3">The equations</H2>
      <MB>{r`h^{(0)} = W_e[\text{ids}] + W_p[0{:}T]`}</MB>
      <MB>{r`\begin{aligned} a^{(\ell)} &= h^{(\ell-1)} + \text{CausalSelfAttn}\big(\LN_1(h^{(\ell-1)})\big) \\ h^{(\ell)} &= a^{(\ell)} + \text{MLP}\big(\LN_2(a^{(\ell)})\big) \end{aligned} \qquad \ell = 1, \dots, L`}</MB>
      <MB>{r`\text{logits} = \LN_f\big(h^{(L)}\big)\, W_e^{\top}, \qquad p(x_{t+1} \mid x_{\le t}) = \softmax(\text{logits}_t)`}</MB>
      <Where>
        <li><M>{r`W_e \in \R^{V \times \dm}`}</M>: token embedding matrix, also used (transposed) as the output layer.</li>
        <li><M>{r`W_p \in \R^{T_{max} \times \dm}`}</M>: learned position embeddings; <M>{r`T_{max}`}</M> is the context length, <code>block_size</code> in the code.</li>
        <li><M>T</M>: length of the current input, at most <M>{r`T_{max}`}</M>; <M>L</M>: number of blocks.</li>
        <li><M>{r`\text{CausalSelfAttn}`}</M>: multi-head attention with <M>{r`Q = K = V`}</M>-source and the causal mask (lessons 3, 5 and 7).</li>
        <li><M>{r`\text{MLP}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2`}</M>; <M>{r`\LN_1, \LN_2, \LN_f`}</M>: layer norms, each with its own gain and bias.</li>
      </Where>
      <p>
        <strong>Why pre-norm needs <M>{r`\LN_f`}</M>.</strong> In post-norm every layer ends with a normalisation, so the stack's output is already
        normalised. In pre-norm the residual stream is never normalised in place (look at the equations: <M>{r`h^{(\ell)}`}</M> is a plain sum), so its
        scale is uncontrolled when it reaches the output layer. One final layer norm fixes that. The benefit of pre-norm is a clean identity
        path from the loss to every block, which makes deep stacks easier to optimise.
      </p>
      <p>
        <strong>A consequence of learned positions.</strong> <M>{r`W_p`}</M> has exactly <M>{r`T_{max}`}</M> rows. The model cannot be run on a longer input:
        there is no row for position <M>{r`T_{max}`}</M>. Generation therefore crops the context to the last <code>block_size</code> tokens.
      </p>

      <H2 n="10.4">The code, side by side with Part 1</H2>
      <Code code={SRC.gptModel} region="block" title="tfs/gpt/model.py · the whole block" />
      <p>Compare with the paper's decoder layer: one sub-layer fewer, and the norm has moved from outside the addition to inside the branch.</p>
      <Code code={SRC.paperModel} region="decoder_layer" title="tfs/paper/model.py · for comparison" />
      <Code code={SRC.gptModel} region="causal_attention" title="tfs/gpt/model.py · attention written out with basic tensor operations" />
      <Code code={SRC.gptModel} region="mlp" title="tfs/gpt/model.py" />
      <Code code={SRC.gptModel} region="gpt" title="tfs/gpt/model.py · the model" />

      <H2 n="10.5">Tensor shapes</H2>
      <Shapes rows={[
        [<code>idx</code>, '(B, T)', 'token ids, T ≤ block_size'],
        [<code>tok_emb(idx)</code>, '(B, T, d_model)', 'one row of W_e per token'],
        [<code>pos_emb(arange(T))</code>, '(T, d_model)', 'rows 0..T-1 of W_p; broadcasts over the batch'],
        [<code>x</code>, '(B, T, d_model)', 'residual stream, same shape after every block'],
        [<span><code>scores</code> inside attention</span>, '(B, h, T, T)', 'the only tensor that grows with T²'],
        [<code>logits</code>, '(B, T, V)', 'row t scores every candidate for token t+1'],
        [<code>targets</code>, '(B, T)', 'idx shifted left by one (lesson 11)'],
      ]} />

      <H2 n="10.6">See the difference: one block, two designs</H2>
      <p>
        The same scene as in lesson 6, now opened on the GPT block. The activations come from the character model you will train in lesson 14
        {gpt && <> (prompt “{gpt.prompt}”, <M>{r`\dm = ${gpt.config.d_model}`}</M>, {gpt.config.n_head} heads)</>}. Switch between the two modes and count the sheets:
        the 2017 layer has three branches and normalises the stream after each; the GPT block has two branches and never touches the stream except to add.
      </p>
      {gptError && (
        <Callout kind="warning" title="GPT trace not found">
          <p>Train the smoke model and export its trace to enable the GPT mode: <code>python -m tfs.gpt.train --config configs/char_smoke.json</code>, then <code>python -m tfs.gpt.trace</code>.</p>
        </Callout>
      )}
      {tr ? <DecoderBlockScene key={gpt ? 'gpt' : 'paper'} translation={tr} gpt={gpt} initialMode="gpt" /> : <p className="muted">Loading the traces…</p>}

      <H2 n="10.7">Worked example: count the parameters</H2>
      <p>
        The smoke-test model of lesson 14: <M>{r`V = 49`}</M> characters, context <M>{r`T_{max} = 64`}</M>, <M>{r`\dm = 64`}</M>, <M>{r`L = 2`}</M>, biases everywhere.
      </p>
      <Table
        numeric={[2]}
        head={['Part', 'Formula', 'Parameters']}
        rows={[
          ['Token embedding (shared with the output layer)', <M>{r`V \cdot \dm = 49 \cdot 64`}</M>, fmtInt(smoke.tok)],
          ['Position embedding', <M>{r`T_{max} \cdot \dm = 64 \cdot 64`}</M>, fmtInt(smoke.pos)],
          ['Attention, per block', <M>{r`4(\dm^2 + \dm)`}</M>, fmtInt(smoke.attn)],
          ['MLP, per block', <M>{r`(4\dm^2 + 4\dm) + (4\dm^2 + \dm)`}</M>, fmtInt(smoke.mlp)],
          ['Two layer norms, per block', <M>{r`2 \cdot 2\dm`}</M>, fmtInt(smoke.norms)],
          [<strong>One block</strong>, '', <strong>{fmtInt(smoke.block)}</strong>],
          ['Final layer norm', <M>{r`2\dm`}</M>, fmtInt(smoke.final)],
          [<strong>Total</strong>, <M>{r`V\dm + T_{max}\dm + 2 \cdot \text{block} + 2\dm`}</M>, <strong>{fmtInt(smoke.total)}</strong>],
        ]}
      />
      <p>
        The training script prints the same number, and <code>tests/test_gpt_training.py::test_weight_tying_and_parameter_count</code> asserts it.
        93% of the parameters are in the blocks; a character vocabulary makes the embedding table tiny.
      </p>

      <Exercise title="Reason about the architecture">
        <Prompt>
          <ol>
            <li>Count the parameters of the TinyStories configuration: <M>{r`V = 2048`}</M>, <M>{r`T_{max} = 128`}</M>, <M>{r`\dm = 128`}</M>, <M>{r`L = 4`}</M>. What fraction is the embedding table now?</li>
            <li>If you removed <M>{r`\LN_f`}</M> from a pre-norm model, what would go wrong, and where would you first see it?</li>
            <li>A decoder-only model has no encoder. How can such a model still translate German to English?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Embedding <M>{r`2048 \cdot 128 = ${fmtInt(ts.tok)}`}</M>; positions <M>{r`${fmtInt(ts.pos)}`}</M>; one block{' '}
              <M>{r`${fmtInt(ts.attn)} + ${fmtInt(ts.mlp)} + ${fmtInt(ts.norms)} = ${fmtInt(ts.block)}`}</M>; final norm {ts.final}. Total{' '}
              <M>{r`${fmtInt(ts.total)}`}</M>, of which the embedding table is {Math.round((ts.tok / ts.total) * 100)}%. With subword vocabularies the table is a large
              share of a small model, which is one reason weight tying matters.
            </li>
            <li>
              The output layer would receive the raw sum of the embedding and all branch outputs, whose scale grows with depth and drifts during
              training. Logits would be badly scaled: you would see an initial loss well above <M>{r`\ln V`}</M> and unstable early training.
            </li>
            <li>
              Put both sentences in the <em>same</em> stream: “German: jetzt hat er suppe gegessen English:” and let the model continue. Causal
              self-attention over the prefix does the job cross-attention did: the positions generating English can attend back to the German
              tokens. Everything is “just text to continue”, which is why one architecture can be trained on any task that can be written down.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
