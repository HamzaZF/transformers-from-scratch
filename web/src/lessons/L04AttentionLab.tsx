import { Code } from '../components/Code';
import { M, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Solution } from '../components/ui';
import { AttentionLab } from '../labs/AttentionLab';
import fixtureSrc from '@py/tfs/lab/attention_fixture.py?raw';

export default function L04AttentionLab() {
  return (
    <>
      <Callout kind="note" title="How to use this lab">
        <p>
          Everything below is computed live in your browser by <code>web/src/lib/attention.ts</code>, a line-for-line port of the
          PyTorch function from the previous lesson. Change an input and all downstream tensors change with it. The
          “PyTorch parity” badge is a real check: on load, the page recomputes the eight cases of a fixture exported
          by <code>python -m tfs.lab.attention_fixture</code> and compares all 13 intermediate tensors element by element.
        </p>
      </Callout>

      <AttentionLab />

      <H2>How the parity check works</H2>
      <p>
        The fixture is generated in float64, the same number format JavaScript uses, so the only source of disagreement is the
        order in which floating-point additions happen. That error is around <M>{r`10^{-15}`}</M>. The documented tolerance
        is <M>{r`10^{-9}`}</M> absolute per element: tight enough that a wrong axis, a missing scale factor or a mask off by one
        position fails immediately, and loose enough never to fail from rounding. The exporter also cross-checks its own
        long-hand computation against three independent PyTorch implementations before writing the file.
      </p>
      <Code code={fixtureSrc} region="cross_check" title="tfs/lab/attention_fixture.py (cross-checks)" />

      <Exercise title="Predict, then verify">
        <Prompt>
          <ol>
            <li>With the default inputs and the mask off, which token does “cat” attend to most in head 1? Turn the causal mask on. Why can the answer change even though no score changed?</li>
            <li>Set every entry of row “sat” in X to 0. What happens to the “sat” column of the attention weights in both heads, and why is it not zero?</li>
            <li>With the causal mask on, the first row of the weights is always <M>{r`[1, 0, 0, 0]`}</M>. Explain why, then say what the first output row equals.</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Unmasked, “cat” puts about 61% of head 1's weight on “down”, a <em>future</em> token. With the mask on, “down” and “sat” get
              −∞, and the softmax renormalises over what is left (“The” and “cat”), so the largest surviving score wins: “The” at about 69%.
              The scores did not change; the set being normalised over did.
            </li>
            <li>
              A zero input row gives a zero key (there are no biases), so every query's dot product with that key is 0. A score of 0 is
              not a weight of 0: after the softmax the key gets weight <M>{r`e^0 / \sum_j e^{s_j}`}</M>, which is small only if the other scores
              are large and positive. Its value vector is also zero, so the weight it receives is simply wasted.
            </li>
            <li>
              Position 0 may only attend to itself, and a softmax over one finite number is 1. So head output row 0 equals <M>{r`v_0`}</M> exactly
              in every head, and output row 0 is <M>{r`v_0 W^O`}</M>, that is <M>{r`x_0 W^V W^O`}</M>: a fixed linear map of the first token.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
