// The real Python sources, imported as text. Lessons show regions of these
// files (marked `# region: name` ... `# endregion: name`), so the code on the
// site is always the code that the tests exercise.
import attention from '@py/tfs/attention.py?raw';
import masks from '@py/tfs/masks.py?raw';
import paperModel from '@py/tfs/paper/model.py?raw';
import schedule from '@py/tfs/paper/schedule.py?raw';
import toy from '@py/tfs/paper/toy_translation.py?raw';
import paperTrain from '@py/tfs/paper/train.py?raw';
import gptModel from '@py/tfs/gpt/model.py?raw';
import gptSampling from '@py/tfs/gpt/sampling.py?raw';
import gptTokenizers from '@py/tfs/gpt/tokenizers.py?raw';
import gptData from '@py/tfs/gpt/data.py?raw';
import gptTrain from '@py/tfs/gpt/train.py?raw';
import gptEvaluate from '@py/tfs/gpt/evaluate.py?raw';
import gptRuns from '@py/tfs/gpt/runs.py?raw';
import capstoneSolution from '@py/capstone/solutions/causal_attention.py?raw';

export const SRC = {
  attention, masks, paperModel, schedule, toy, paperTrain,
  gptModel, gptSampling, gptTokenizers, gptData, gptTrain, gptEvaluate, gptRuns,
  capstoneSolution,
};
