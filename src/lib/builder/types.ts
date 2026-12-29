export type InputMode = 'image' | 'vector' | 'sequence_tokens' | 'sequence_float'

export interface InputSpec {
  mode: InputMode
  batch: number
  // image
  channels: number
  height: number
  width: number
  // vector
  features: number
  // sequence
  seqLen: number
  vocabSize: number
  seqFeatures: number
}

export type LayerKind =
  | 'Linear'
  | 'Conv2d'
  | 'Embedding'
  | 'LSTM'
  | 'GRU'
  | 'MaxPool2d'
  | 'AvgPool2d'
  | 'AdaptiveAvgPool2d'
  | 'Flatten'
  | 'BatchNorm1d'
  | 'BatchNorm2d'
  | 'Dropout'
  | 'ReLU'
  | 'LeakyReLU'
  | 'GELU'
  | 'Sigmoid'
  | 'Tanh'
  | 'Softmax'

export type LayerCategory = 'Core' | 'Pooling' | 'Shape' | 'Norm & Reg' | 'Activations'

export interface LayerParams {
  outFeatures?: number
  bias?: boolean
  outChannels?: number
  kernelSize?: number
  stride?: number
  padding?: number
  outH?: number
  outW?: number
  p?: number
  negativeSlope?: number
  numEmbeddings?: number
  embeddingDim?: number
  hiddenSize?: number
  numLayers?: number
  returnLastOnly?: boolean
  dim?: number
}

export interface LayerNode {
  id: string
  kind: LayerKind
  params: LayerParams
}

export interface LayerMeta {
  kind: LayerKind
  label: string
  category: LayerCategory
  tone: 'core' | 'pool' | 'shape' | 'norm' | 'act'
  defaultParams: LayerParams
  summary: string
  formula?: string
}

export const LAYER_CATEGORIES: LayerCategory[] = ['Core', 'Pooling', 'Shape', 'Norm & Reg', 'Activations']

export const LAYER_META: Record<LayerKind, LayerMeta> = {
  Linear: {
    kind: 'Linear',
    label: 'Linear',
    category: 'Core',
    tone: 'core',
    defaultParams: { outFeatures: 128, bias: true },
    summary: 'Fully-connected layer: multiplies the last dimension by a learnable weight matrix and adds an optional bias.',
    formula: 'y = xW^\\top + b',
  },
  Conv2d: {
    kind: 'Conv2d',
    label: 'Conv2d',
    category: 'Core',
    tone: 'core',
    defaultParams: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1, bias: true },
    summary: 'Slides learned 2-D filters across height and width to detect local patterns like edges, corners, and textures.',
    formula: 'H_{\\text{out}} = \\left\\lfloor \\frac{H + 2p - k}{s} \\right\\rfloor + 1',
  },
  Embedding: {
    kind: 'Embedding',
    label: 'Embedding',
    category: 'Core',
    tone: 'core',
    defaultParams: { numEmbeddings: 5000, embeddingDim: 64 },
    summary: 'Lookup table turning integer token IDs into dense trainable vectors.',
    formula: '\\text{params} = V \\times d',
  },
  LSTM: {
    kind: 'LSTM',
    label: 'LSTM',
    category: 'Core',
    tone: 'core',
    defaultParams: { hiddenSize: 64, numLayers: 1, returnLastOnly: true },
    summary: 'Long Short-Term Memory recurrent layer with input, forget, and output gates to carry context over sequences.',
    formula: '\\text{params}_1 = 4\\big((d + h)h + 2h\\big)',
  },
  GRU: {
    kind: 'GRU',
    label: 'GRU',
    category: 'Core',
    tone: 'core',
    defaultParams: { hiddenSize: 64, numLayers: 1, returnLastOnly: true },
    summary: 'Gated Recurrent Unit — a lighter alternative to LSTM using update and reset gates.',
    formula: '\\text{params}_1 = 3\\big((d + h)h + 2h\\big)',
  },
  MaxPool2d: {
    kind: 'MaxPool2d',
    label: 'MaxPool2d',
    category: 'Pooling',
    tone: 'pool',
    defaultParams: { kernelSize: 2, stride: 2, padding: 0 },
    summary: 'Downsamples feature maps by keeping the maximum value in each window — zero learnable parameters.',
    formula: 'H_{\\text{out}} = \\left\\lfloor \\frac{H + 2p - k}{s} \\right\\rfloor + 1',
  },
  AvgPool2d: {
    kind: 'AvgPool2d',
    label: 'AvgPool2d',
    category: 'Pooling',
    tone: 'pool',
    defaultParams: { kernelSize: 2, stride: 2, padding: 0 },
    summary: 'Downsamples feature maps by averaging values in each window.',
    formula: 'H_{\\text{out}} = \\left\\lfloor \\frac{H + 2p - k}{s} \\right\\rfloor + 1',
  },
  AdaptiveAvgPool2d: {
    kind: 'AdaptiveAvgPool2d',
    label: 'AdaptiveAvgPool2d',
    category: 'Pooling',
    tone: 'pool',
    defaultParams: { outH: 1, outW: 1 },
    summary: 'Pools any spatial size directly to a fixed output (H, W) — often used as Global Average Pooling before a Linear head.',
  },
  Flatten: {
    kind: 'Flatten',
    label: 'Flatten',
    category: 'Shape',
    tone: 'shape',
    defaultParams: {},
    summary: 'Collapses all dimensions after batch into one vector so convolutional feature maps can feed a Linear layer.',
  },
  BatchNorm1d: {
    kind: 'BatchNorm1d',
    label: 'BatchNorm1d',
    category: 'Norm & Reg',
    tone: 'norm',
    defaultParams: {},
    summary: 'Normalizes each feature across the batch and applies learnable scale (γ) and shift (β) parameters.',
    formula: '\\hat{x} = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}},\\; y = \\gamma\\hat{x} + \\beta',
  },
  BatchNorm2d: {
    kind: 'BatchNorm2d',
    label: 'BatchNorm2d',
    category: 'Norm & Reg',
    tone: 'norm',
    defaultParams: {},
    summary: 'Channel-wise batch normalization for 4-D image tensors [N, C, H, W]; 2C trainable parameters.',
    formula: '\\hat{x}_c = \\frac{x_c - \\mu_c}{\\sqrt{\\sigma_c^2 + \\varepsilon}},\\; y_c = \\gamma_c\\hat{x}_c + \\beta_c',
  },
  Dropout: {
    kind: 'Dropout',
    label: 'Dropout',
    category: 'Norm & Reg',
    tone: 'norm',
    defaultParams: { p: 0.25 },
    summary: 'Randomly zeroes activations with probability p during training to prevent neurons from co-adapting.',
  },
  ReLU: {
    kind: 'ReLU',
    label: 'ReLU',
    category: 'Activations',
    tone: 'act',
    defaultParams: {},
    summary: 'Rectified Linear Unit: keeps positive values and zeroes negative ones.',
    formula: '\\text{ReLU}(x) = \\max(0, x)',
  },
  LeakyReLU: {
    kind: 'LeakyReLU',
    label: 'LeakyReLU',
    category: 'Activations',
    tone: 'act',
    defaultParams: { negativeSlope: 0.01 },
    summary: 'Like ReLU, but allows a small negative slope so gradients never completely die.',
    formula: 'f(x) = \\max(\\alpha x, x)',
  },
  GELU: {
    kind: 'GELU',
    label: 'GELU',
    category: 'Activations',
    tone: 'act',
    defaultParams: {},
    summary: 'Gaussian Error Linear Unit — smooth activation popular in modern Transformers and ConvNeXt.',
    formula: '\\text{GELU}(x) = x\\,\\Phi(x)',
  },
  Sigmoid: {
    kind: 'Sigmoid',
    label: 'Sigmoid',
    category: 'Activations',
    tone: 'act',
    defaultParams: {},
    summary: 'Squashes any real number into (0, 1); commonly used for binary probabilities.',
    formula: '\\sigma(x) = \\frac{1}{1 + e^{-x}}',
  },
  Tanh: {
    kind: 'Tanh',
    label: 'Tanh',
    category: 'Activations',
    tone: 'act',
    defaultParams: {},
    summary: 'Zero-centered S-curve squashing values into (−1, 1).',
    formula: '\\tanh(x) = \\frac{e^x - e^{-x}}{e^x + e^{-x}}',
  },
  Softmax: {
    kind: 'Softmax',
    label: 'Softmax',
    category: 'Activations',
    tone: 'act',
    defaultParams: { dim: -1 },
    summary: 'Turns a vector of logits into probabilities that sum to 1.',
    formula: 'p_i = \\frac{e^{z_i}}{\\sum_j e^{z_j}}',
  },
}

export const PALETTE_BY_CATEGORY: Record<LayerCategory, LayerKind[]> = {
  Core: ['Linear', 'Conv2d', 'Embedding', 'LSTM', 'GRU'],
  Pooling: ['MaxPool2d', 'AvgPool2d', 'AdaptiveAvgPool2d'],
  Shape: ['Flatten'],
  'Norm & Reg': ['BatchNorm1d', 'BatchNorm2d', 'Dropout'],
  Activations: ['ReLU', 'LeakyReLU', 'GELU', 'Sigmoid', 'Tanh', 'Softmax'],
}

export interface PresetDef {
  id: string
  name: string
  input: InputSpec
  layers: { kind: LayerKind; params?: LayerParams }[]
}

export const PRESETS: PresetDef[] = [
  {
    id: 'lenet',
    name: 'LeNet-5 (1×32×32)',
    input: { mode: 'image', batch: 1, channels: 1, height: 32, width: 32, features: 784, seqLen: 32, vocabSize: 5000, seqFeatures: 16 },
    layers: [
      { kind: 'Conv2d', params: { outChannels: 6, kernelSize: 5, stride: 1, padding: 0, bias: true } },
      { kind: 'Tanh' },
      { kind: 'AvgPool2d', params: { kernelSize: 2, stride: 2, padding: 0 } },
      { kind: 'Conv2d', params: { outChannels: 16, kernelSize: 5, stride: 1, padding: 0, bias: true } },
      { kind: 'Tanh' },
      { kind: 'AvgPool2d', params: { kernelSize: 2, stride: 2, padding: 0 } },
      { kind: 'Flatten' },
      { kind: 'Linear', params: { outFeatures: 120, bias: true } },
      { kind: 'Tanh' },
      { kind: 'Linear', params: { outFeatures: 84, bias: true } },
      { kind: 'Tanh' },
      { kind: 'Linear', params: { outFeatures: 10, bias: true } },
    ],
  },
  {
    id: 'mnist-mlp',
    name: 'MLP for MNIST (784)',
    input: { mode: 'vector', batch: 1, channels: 1, height: 28, width: 28, features: 784, seqLen: 32, vocabSize: 5000, seqFeatures: 16 },
    layers: [
      { kind: 'Linear', params: { outFeatures: 256, bias: true } },
      { kind: 'BatchNorm1d' },
      { kind: 'ReLU' },
      { kind: 'Dropout', params: { p: 0.2 } },
      { kind: 'Linear', params: { outFeatures: 64, bias: true } },
      { kind: 'ReLU' },
      { kind: 'Linear', params: { outFeatures: 10, bias: true } },
    ],
  },
  {
    id: 'cifar-cnn',
    name: 'Small CNN for CIFAR-10',
    input: { mode: 'image', batch: 1, channels: 3, height: 32, width: 32, features: 784, seqLen: 32, vocabSize: 5000, seqFeatures: 16 },
    layers: [
      { kind: 'Conv2d', params: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'BatchNorm2d' },
      { kind: 'ReLU' },
      { kind: 'MaxPool2d', params: { kernelSize: 2, stride: 2, padding: 0 } },
      { kind: 'Conv2d', params: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'BatchNorm2d' },
      { kind: 'ReLU' },
      { kind: 'MaxPool2d', params: { kernelSize: 2, stride: 2, padding: 0 } },
      { kind: 'Flatten' },
      { kind: 'Dropout', params: { p: 0.3 } },
      { kind: 'Linear', params: { outFeatures: 128, bias: true } },
      { kind: 'ReLU' },
      { kind: 'Linear', params: { outFeatures: 10, bias: true } },
    ],
  },
  {
    id: 'tiny-vgg',
    name: 'Tiny VGG-style (3×32×32)',
    input: { mode: 'image', batch: 1, channels: 3, height: 32, width: 32, features: 784, seqLen: 32, vocabSize: 5000, seqFeatures: 16 },
    layers: [
      { kind: 'Conv2d', params: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'ReLU' },
      { kind: 'Conv2d', params: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'ReLU' },
      { kind: 'MaxPool2d', params: { kernelSize: 2, stride: 2, padding: 0 } },
      { kind: 'Conv2d', params: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'ReLU' },
      { kind: 'Conv2d', params: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1, bias: true } },
      { kind: 'ReLU' },
      { kind: 'AdaptiveAvgPool2d', params: { outH: 1, outW: 1 } },
      { kind: 'Flatten' },
      { kind: 'Linear', params: { outFeatures: 10, bias: true } },
    ],
  },
  {
    id: 'lstm-text',
    name: 'LSTM Text Classifier',
    input: { mode: 'sequence_tokens', batch: 1, channels: 1, height: 28, width: 28, features: 784, seqLen: 32, vocabSize: 5000, seqFeatures: 16 },
    layers: [
      { kind: 'Embedding', params: { numEmbeddings: 5000, embeddingDim: 64 } },
      { kind: 'LSTM', params: { hiddenSize: 64, numLayers: 2, returnLastOnly: true } },
      { kind: 'Dropout', params: { p: 0.25 } },
      { kind: 'Linear', params: { outFeatures: 2, bias: true } },
    ],
  },
]

let uid = 1
export function makeLayerNode(kind: LayerKind, override?: LayerParams): LayerNode {
  return {
    id: `l-${Date.now().toString(36)}-${uid++}`,
    kind,
    params: { ...LAYER_META[kind].defaultParams, ...override },
  }
}

export function loadPreset(preset: PresetDef): { input: InputSpec; layers: LayerNode[] } {
  return {
    input: { ...preset.input },
    layers: preset.layers.map((l) => makeLayerNode(l.kind, l.params)),
  }
}
