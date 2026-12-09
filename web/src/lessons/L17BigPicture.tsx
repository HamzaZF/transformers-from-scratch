import { Code } from '../components/Code';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Solution, Table, Where } from '../components/ui';
import { compact } from '../lib/format';
import { useRun } from '../lib/runs';

const MASK_EXAMPLE = [
  ['<|user|>', 'prompt', '−100'],
  ['Tell', 'prompt', '−100'],
  ['a', 'prompt', '−100'],
  ['fable', 'prompt', '−100'],
  ['<|assistant|>', 'prompt', 'A'],
  ['A', 'response', 'fox'],
  ['fox', 'response', 'met'],
  ['met', 'response', '…'],
  ['…', 'response', '<|end|>'],
];

const LOSS_SKETCH = `# Instruction tuning uses the SAME model and the SAME loss as pretraining.
# The only change: positions that belong to the prompt do not count.
import torch.nn.functional as F

def instruction_loss(model, input_ids, labels):
    """input_ids: (B, T) a rendered conversation: prompt tokens then response tokens.
    labels:    (B, T) input_ids shifted left by one, with -100 wherever the
               token to be predicted is part of the prompt (or padding)."""
    logits, _ = model(input_ids)                      # (B, T, V), exactly as in pretraining
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)`;

export default function L17() {
  const ts = useRun('tinystories_small').data;
  const smoke = useRun('char_smoke').data;
  return (
    <>
      <H2 n="17.1">What you have built</H2>
      <p>
        The models you trained in this course are <strong>base models</strong>: they were trained from random initialisation on raw text with one
        objective, predict the next token. A base model continues text. Give it “A clever fox” and it writes what plausibly follows. It does
        not answer questions or follow instructions, because nothing in its training distinguished an instruction from any other text.
      </p>
      <p>
        The systems people talk to are built in stages, and next-token pretraining is the first and by far the largest. This lesson places what
        you built in that sequence.
      </p>

      <H2 n="17.2">The stages</H2>
      <Table
        head={['Stage', 'Data', 'Objective', 'Result', 'In this course']}
        rows={[
          [<strong>0 · Tokenizer</strong>, 'a sample of the pretraining text', 'compress frequent strings (BPE)', 'a fixed vocabulary', 'lesson 11'],
          [<strong>1 · Pretraining</strong>, 'very large amounts of unlabelled text', <span>next-token cross-entropy on every position (lesson 12)</span>, 'a base model: a general model of text', <strong>lessons 10 to 16: you did this</strong>],
          [<strong>2 · Instruction tuning</strong>, 'thousands to millions of (instruction, response) examples, written or curated by people', 'the same cross-entropy, usually on the response tokens only', 'a model that responds instead of merely continuing', 'this lesson (concept and loss)'],
          [<strong>3 · Further alignment</strong>, 'human preferences between responses, policies, evaluations', 'objectives built on comparisons or rewards', 'a deployable assistant', 'outside the scope of this course'],
        ]}
      />
      <p>
        Stage 2 is <em>fine-tuning</em>: training continues from the pretrained weights instead of from random ones, on a much smaller dataset,
        typically with a smaller learning rate. The architecture does not change at all. What changes is the data and which positions contribute
        to the loss.
      </p>

      <H2 n="17.3">Why pretrain first</H2>
      <ul>
        <li>
          <strong>Scale of supervision.</strong> Raw text labels itself: every token is a training example (lesson 11). Instruction data has to be
          written by someone. The GPT-2 report trained on about 40 GB of web text; instruction datasets are orders of magnitude smaller.
        </li>
        <li>
          <strong>What each stage can teach.</strong> Predicting the next token well requires spelling, grammar, facts, and the structure of
          arguments and stories; the TinyStories paper shows that even models of a few million parameters learn fluent, consistent English
          from suitable text. Instruction tuning then has an easy job: teach a format and a behaviour to a model that already knows the language.
        </li>
        <li>
          <strong>Evidence from the base model alone.</strong> The GPT-2 report evaluated its base model on tasks it was never trained for by
          writing the task as text to be continued, for example appending <code>TL;DR:</code> to an article to elicit a summary. Behaviour that
          instruction tuning makes reliable is already latent in a good base model.
        </li>
      </ul>
      <Callout kind="note" title="Scale, for orientation">
        <p>
          {smoke && <>Your smoke-test model has {compact(smoke.summary.parameters)} parameters and saw {compact(smoke.summary.tokens_processed)} tokens. </>}
          {ts && <>The TinyStories run here: {compact(ts.summary.parameters)} parameters, {compact(ts.summary.tokens_processed)} tokens. </>}
          The four GPT-2 models have 117 million to 1.5 billion parameters, a vocabulary of 50,257 tokens and a context of 1,024. The method is
          the one you implemented; the difference is several orders of magnitude of data, parameters and compute.
        </p>
      </Callout>

      <H2 n="17.4">Instruction tuning, concretely</H2>
      <p>
        A conversation is rendered into one token stream using a fixed template with a few new special tokens (their embedding rows are
        added to <M>{r`W_e`}</M> and learned during tuning). The model is then trained to predict the response:
      </p>
      <MB>{r`\mathcal{L}_{\text{instr}} = -\frac{1}{|R|} \sum_{t \in R} \log p_\theta\big(x_{t+1} \mid x_{\le t}\big), \qquad R = \{\, t : x_{t+1} \text{ is a response token} \,\}`}</MB>
      <Where>
        <li><M>{r`x`}</M>: the rendered conversation (prompt, then response, then an end token).</li>
        <li><M>R</M>: the positions whose <em>label</em> is part of the response. Positions whose label is a prompt token are skipped.</li>
        <li><M>{r`\theta`}</M>: initialised from the pretrained base model, not randomly.</li>
      </Where>
      <p>Compare with lesson 12: the same formula with the sum restricted to <M>R</M>. One example:</p>
      <Table
        head={['Input token at position t', 'Segment', 'Label (the next token)', 'Counts in the loss?']}
        rows={MASK_EXAMPLE.map(([tok, seg, label]) => [<code>{tok}</code>, seg, <code>{label}</code>, label === '−100' ? 'no (ignored)' : <strong>yes</strong>])}
      />
      <p>
        The label <code>−100</code> is PyTorch's default <code>ignore_index</code>: positions carrying it contribute neither loss nor gradient. The
        model still <em>reads</em> the prompt (attention is unchanged); it is just not graded on predicting it, because at inference the prompt
        is given, and its wording is the user's choice rather than something to imitate.
      </p>
      <Code code={LOSS_SKETCH} title="illustration (not part of the repository): the instruction-tuning loss" />
      <p>
        At inference the template is filled up to and including <code>&lt;|assistant|&gt;</code> and the model generates with the loop of lesson 16
        until it emits <code>&lt;|end|&gt;</code>. Generation, sampling, causality, checkpoints: all unchanged.
      </p>

      <H2 n="17.5">What changes and what does not</H2>
      <Table
        head={['', 'Pretraining (base model)', 'Instruction tuning']}
        rows={[
          ['Architecture', 'decoder-only Transformer', 'identical'],
          ['Initial weights', 'random', 'the pretrained base model'],
          ['Data', 'raw text', 'templated (instruction, response) pairs'],
          ['Loss', 'cross-entropy at every position', 'cross-entropy at response positions'],
          ['Vocabulary', 'learned by BPE on the training split', 'the same, plus a few special tokens'],
          ['Learning rate, duration', 'large, long', 'small, short; overfitting is the main risk'],
          ['Evaluation', 'validation loss / perplexity', 'task behaviour on held-out instructions, plus loss'],
        ]}
      />

      <Exercise title="Design an instruction-tuning set for your fable model">
        <Prompt>
          <ol>
            <li>Sketch a template and three training examples that would teach your character-level fable model to write a fable about a requested animal. Mark which characters would be graded.</li>
            <li>What would go wrong if you fine-tuned on these examples without masking the prompt, on a tiny dataset?</li>
            <li>You fine-tune and the model follows the format but its fables are worse than the base model's samples. Name two likely causes and the check for each.</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              For a character model, special “tokens” can be marker strings that never occur in the corpus, for example{' '}
              <code>{'@ask: a fable about an owl\\n@fable: An old owl found a silver bell ... Moral: ...\\n@end'}</code>. Everything after{' '}
              <code>@fable: </code> up to and including <code>@end</code> is graded; the request line is not. (A real setup would add dedicated
              token ids instead of marker strings.) The three examples should vary the animal and reuse fables in the base model's style.
            </li>
            <li>
              The model would also be trained to <em>generate</em> request lines. With few examples it memorises those exact requests, and at
              inference may continue a fable by inventing a new request. It also spends capacity on text you will always supply yourself.
            </li>
            <li>
              (a) Overfitting to a small tuning set: validation loss on held-out instructions rises while tuning loss falls; use fewer steps or a
              smaller learning rate and keep the best checkpoint. (b) Forgetting: the learning rate was large enough to wipe out what pretraining
              learned; check the base-model validation loss on the original corpus before and after tuning.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
