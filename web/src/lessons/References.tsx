import { H2, PAPER_SECTIONS, Table, paperUrl } from '../components/ui';

const A = ({ href, children }: { href: string; children: React.ReactNode }) => (
  <a href={href} target="_blank" rel="noreferrer">{children}</a>
);

const DOCS: [string, string, string][] = [
  ['torch.nn.functional.scaled_dot_product_attention', 'https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html', 'reference the course implementation is tested against (lessons 3, 4)'],
  ['torch.nn.MultiheadAttention', 'https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html', 'cross-check for the attention-lab fixture; note its mask convention is inverted (lesson 5)'],
  ['torch.nn.Embedding', 'https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html', 'token and position embeddings (lessons 1, 10)'],
  ['torch.nn.LayerNorm', 'https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html', 'normalisation over the feature axis (lesson 6)'],
  ['torch.nn.Linear', 'https://pytorch.org/docs/stable/generated/torch.nn.Linear.html', 'every projection in both models'],
  ['torch.nn.Dropout', 'https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html', 'active in train mode only (lessons 6, 14)'],
  ['torch.nn.CrossEntropyLoss / F.cross_entropy', 'https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html', 'takes raw logits; label_smoothing and ignore_index (lessons 8, 12, 17)'],
  ['torch.optim.Adam', 'https://pytorch.org/docs/stable/generated/torch.optim.Adam.html', "the 2017 paper's optimiser (lesson 8)"],
  ['torch.optim.AdamW', 'https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html', 'decoupled weight decay (lesson 13)'],
  ['torch.optim.lr_scheduler.LambdaLR', 'https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html', "implements the paper's schedule (lesson 8)"],
  ['torch.nn.utils.clip_grad_norm_', 'https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html', 'global-norm clipping; returns the norm before clipping (lesson 13)'],
  ['torch.multinomial', 'https://pytorch.org/docs/stable/generated/torch.multinomial.html', 'sampling the next token (lesson 16)'],
  ['Saving and Loading Models (tutorial)', 'https://pytorch.org/tutorials/beginner/saving_loading_models.html', 'checkpoints, state_dict, eval mode (lesson 14)'],
  ['Reproducibility (notes)', 'https://pytorch.org/docs/stable/notes/randomness.html', 'seeds and generators, used for exact resume (lesson 14)'],
];

export default function References() {
  return (
    <>
      <H2>Primary sources</H2>
      <ol>
        <li>
          <strong>Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin (2017). Attention Is All You Need.</strong>{' '}
          <A href="https://arxiv.org/abs/1706.03762">arXiv:1706.03762</A>. The primary source for Part 1. Section links throughout the course point
          into the <A href="https://arxiv.org/html/1706.03762v7">arXiv HTML edition</A>.
        </li>
        <li>
          <strong>Radford, Wu, Child, Luan, Amodei, Sutskever (2019). Language Models are Unsupervised Multitask Learners</strong> (the GPT-2
          report). <A href="https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf">OpenAI, PDF</A>.
          Source for the pre-norm block, the final layer norm, the scaled initialisation of residual layers, and zero-shot use of a base model
          (lessons 10 and 17).
        </li>
        <li>
          <strong>Eldan, Li (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</strong>{' '}
          <A href="https://arxiv.org/abs/2305.07759">arXiv:2305.07759</A>. Dataset:{' '}
          <A href="https://huggingface.co/datasets/roneneldan/TinyStories">roneneldan/TinyStories</A> on the Hugging Face Hub (licence CDLA-Sharing-1.0).
          Used for the configurable experiment in lesson 14.
        </li>
        <li>
          <strong>PyTorch documentation.</strong> <A href="https://pytorch.org/docs/stable/index.html">pytorch.org/docs</A>. The specific pages used are listed below.
        </li>
      </ol>

      <H2>Where each section of the 2017 paper is taught</H2>
      <Table
        head={['Paper section', 'Title', 'Lesson']}
        rows={[
          ['3.1', '3, 6, 7'], ['3.2.1', '3, 4'], ['3.2.2', '4, 5'], ['3.2.3', '7'], ['3.3', '6'], ['3.4', '1'], ['3.5', '2'], ['4', '8'],
          ['5.1', '8, 9'], ['5.2', '8'], ['5.3', '8'], ['5.4', '6, 8, 9'], ['6.1', '7, 8'], ['6.2', '2, 6'],
        ].map(([s, lessons]) => [<A href={paperUrl(s)}>§{s}</A>, PAPER_SECTIONS[s]?.title, lessons])}
      />

      <H2>PyTorch pages used</H2>
      <Table head={['Page', 'Used for']} rows={DOCS.map(([name, url, use]) => [<A href={url}><code>{name}</code></A>, use])} />

      <H2>Background for specific techniques</H2>
      <p className="small muted">Not required reading; these are the original descriptions of techniques the primary sources rely on.</p>
      <ul>
        <li>Radford, Narasimhan, Salimans, Sutskever (2018). <em>Improving Language Understanding by Generative Pre-Training</em> (GPT-1): the decoder-only architecture with learned positions.</li>
        <li>Ba, Kiros, Hinton (2016). <em>Layer Normalization.</em> <A href="https://arxiv.org/abs/1607.06450">arXiv:1607.06450</A>.</li>
        <li>Kingma, Ba (2015). <em>Adam: A Method for Stochastic Optimization.</em> <A href="https://arxiv.org/abs/1412.6980">arXiv:1412.6980</A>.</li>
        <li>Loshchilov, Hutter (2019). <em>Decoupled Weight Decay Regularization</em> (AdamW). <A href="https://arxiv.org/abs/1711.05101">arXiv:1711.05101</A>.</li>
        <li>Sennrich, Haddow, Birch (2016). <em>Neural Machine Translation of Rare Words with Subword Units</em> (BPE). <A href="https://arxiv.org/abs/1508.07909">arXiv:1508.07909</A>.</li>
        <li>Szegedy et al. (2016). <em>Rethinking the Inception Architecture for Computer Vision</em> (label smoothing). <A href="https://arxiv.org/abs/1512.00567">arXiv:1512.00567</A>.</li>
        <li>Holtzman, Buys, Du, Forbes, Choi (2020). <em>The Curious Case of Neural Text Degeneration</em> (nucleus / top-p sampling). <A href="https://arxiv.org/abs/1904.09751">arXiv:1904.09751</A>.</li>
      </ul>

      <H2>What in this course is not from the papers</H2>
      <ul>
        <li>The toy German–English grammar and the tiny fables corpus are synthetic and were written for this course.</li>
        <li>Initialisation of the 2017 model, the √d_model rationale and the toy model sizes are implementation choices, labelled where they appear.</li>
        <li>All measured numbers (losses, runtimes, tokens per second) come from runs on the machine named next to them, not from the literature.</li>
      </ul>
    </>
  );
}
