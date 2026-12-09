import { type ComponentType, type LazyExoticComponent, lazy } from 'react';

export interface LessonDef {
  id: string;
  /** Lesson number shown in the sidebar; unnumbered pages omit it. */
  n?: number;
  title: string;
  part: string;
  lede: string;
  /** Sections of "Attention Is All You Need" this lesson covers. */
  paper?: string[];
  tag?: 'Lab' | '3D' | 'Capstone';
  wide?: boolean;
  component: LazyExoticComponent<ComponentType> | ComponentType;
}

export const PARTS = ['Orientation', 'Part 1 · The 2017 Transformer', 'Part 2 · Your own language model', 'Part 3 · Mastery'];
const [P0, P1, P2, P3] = PARTS;

export const LESSONS: LessonDef[] = [
  {
    id: 'start', title: 'Start here', part: P0,
    lede: 'What you will build, how each lesson is organised, and how to run every piece of it on your own machine.',
    component: lazy(() => import('./Start')),
  },

  // ---------------------------------------------------------------- Part 1 ---
  {
    id: 'tokens-embeddings', n: 1, title: 'Tokens and embeddings', part: P1, paper: ['3.4', '5.1'],
    lede: 'How text becomes the matrix a Transformer reads, why the embeddings are scaled by √d_model, and how one matrix serves as input embedding and output layer.',
    component: lazy(() => import('./L01Tokens')),
  },
  {
    id: 'positional-encoding', n: 2, title: 'Positional encoding', part: P1, paper: ['3.5'],
    lede: 'Attention alone cannot tell word order. The sinusoidal encoding writes each position into the vectors in a way that makes relative offsets linear.',
    component: lazy(() => import('./L02Positional')),
  },
  {
    id: 'attention', n: 3, title: 'Scaled dot-product attention', part: P1, paper: ['3.2', '3.2.1'],
    lede: 'The one operation that moves information between positions, derived step by step: queries, keys, values, the 1/√d_k scale, the softmax axis, the weighted sum.',
    component: lazy(() => import('./L03Attention')),
  },
  {
    id: 'attention-lab', n: 4, title: 'Attention lab', part: P1, tag: 'Lab', wide: true, paper: ['3.2.1', '3.2.2'],
    lede: 'Four tokens, d_model = 8, two heads. Pick a query, edit the inputs, toggle the causal mask, and watch every intermediate tensor update. The arithmetic is checked against PyTorch.',
    component: lazy(() => import('./L04AttentionLab')),
  },
  {
    id: 'multi-head', n: 5, title: 'Multi-head attention', part: P1, tag: '3D', wide: true, paper: ['3.2.2'],
    lede: 'Several attention operations in parallel, each in its own subspace, implemented as one matrix product and a reshape. Watch the heads split and recombine.',
    component: lazy(() => import('./L05MultiHead')),
  },
  {
    id: 'layers', n: 6, title: 'Encoder and decoder layers', part: P1, tag: '3D', wide: true, paper: ['3.1', '3.3', '5.4'],
    lede: 'Residual connections, post-norm layer normalisation and the feed-forward network: the wrapper that turns attention into a stackable layer. Trace real activations through a decoder layer.',
    component: lazy(() => import('./L06Layers')),
  },
  {
    id: 'translation-trace', n: 7, title: 'Masks and a full translation trace', part: P1, tag: '3D', wide: true, paper: ['3.1', '3.2.3'],
    lede: 'Source tokens, shifted target tokens, padding and causal masks, the three uses of attention, and the output logits: one German sentence followed through the whole encoder–decoder.',
    component: lazy(() => import('./L07TranslationTrace')),
  },
  {
    id: 'training-2017', n: 8, title: 'Objective, schedule and complexity', part: P1, paper: ['4', '5.1', '5.2', '5.3', '5.4'],
    lede: "What the paper optimised and how: cross-entropy with label smoothing, Adam with a warm-up schedule, and the argument for self-attention's cost.",
    component: lazy(() => import('./L08Training2017')),
  },
  {
    id: 'seq2seq-exercise', n: 9, title: 'Exercise: train a toy translator', part: P1, paper: ['5', '6.1'],
    lede: 'The complete 2017 architecture, trained end to end in about a minute on a synthetic German-to-English task, with every simplification labelled.',
    component: lazy(() => import('./L09Seq2Seq')),
  },

  // ---------------------------------------------------------------- Part 2 ---
  {
    id: 'gpt-architecture', n: 10, title: 'From translator to GPT', part: P2, tag: '3D', wide: true,
    lede: 'Delete the encoder and the cross-attention, keep masked self-attention, learn the positions, move the layer norm: the decoder-only language model, and exactly how it differs from Part 1.',
    component: lazy(() => import('./L10GptArchitecture')),
  },
  {
    id: 'data', n: 11, title: 'Data, tokenizers and shifted labels', part: P2,
    lede: 'Split by document, fit the tokenizer on the training split only, and turn one stream of tokens into inputs and next-token labels. Character and byte-pair tokenizers from scratch.',
    component: lazy(() => import('./L11Data')),
  },
  {
    id: 'loss', n: 12, title: 'Cross-entropy, backpropagation, perplexity', part: P2,
    lede: 'The loss on raw logits, its gradient derived by hand, how backpropagation carries it to every weight, and what a perplexity means.',
    component: lazy(() => import('./L12Loss')),
  },
  {
    id: 'optimization', n: 13, title: 'AdamW, schedules and clipping', part: P2,
    lede: 'How the weights move: AdamW equation by equation, warm-up and cosine decay, and gradient clipping, assembled into one training step.',
    component: lazy(() => import('./L13Optimization')),
  },
  {
    id: 'training', n: 14, title: 'Training runs: overfitting and checkpoints', part: P2,
    lede: 'The commands to prepare, train, evaluate, resume and generate; the measured results of the CPU smoke test; overfitting seen in real curves; exact resume; the TinyStories experiment.',
    component: lazy(() => import('./L14Training')),
  },
  {
    id: 'training-lab', n: 15, title: 'Training lab', part: P2, tag: 'Lab', wide: true,
    lede: 'Real training and validation curves from runs on this machine, with the text each saved checkpoint produces.',
    component: lazy(() => import('./L15TrainingLab')),
  },
  {
    id: 'generation', n: 16, title: 'Generating text', part: P2,
    lede: 'The autoregressive loop and four ways to choose the next token: greedy, temperature, top-k and top-p, tried on your model’s real output distribution.',
    component: lazy(() => import('./L16Generation')),
  },
  {
    id: 'big-picture', n: 17, title: 'Pretraining and instruction tuning', part: P2,
    lede: 'What you trained is a base model. Where pretraining sits in the larger pipeline, and what instruction tuning changes (the data and the loss mask) and does not change (everything else).',
    component: lazy(() => import('./L17BigPicture')),
  },
  {
    id: 'experiment', n: 18, title: 'A controlled experiment', part: P2, wide: true,
    lede: 'Does a longer context give a better model when the number of training tokens is fixed? Predict, run three configurations, and explain what you measure.',
    component: lazy(() => import('./L18Experiment')),
  },

  // ---------------------------------------------------------------- Part 3 ---
  {
    id: 'capstone', n: 19, title: 'Capstone', part: P3, tag: 'Capstone',
    lede: 'Implement causal attention from a blank file, explain every tensor shape, diagnose a training script with four planted bugs, then train and evaluate a model of your own design.',
    component: lazy(() => import('./L19Capstone')),
  },
  {
    id: 'references', title: 'References', part: P3,
    lede: 'The sources this course is built on, and where each section of the 2017 paper is taught.',
    component: lazy(() => import('./References')),
  },
];
