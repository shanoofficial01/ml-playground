import type { InputSpec, LayerNode } from './types'

export interface TensorShape {
  dims: number[]
  dtype: 'float' | 'long'
}

export interface LayerInference {
  id: string
  inputShape: TensorShape | null
  outputShape: TensorShape | null
  params: number
  error?: string
}

export interface ArchitectureReport {
  inputShape: TensorShape
  steps: LayerInference[]
  finalShape: TensorShape | null
  totalParams: number
  hasErrors: boolean
}

export function formatShape(shape: TensorShape | null): string {
  if (!shape) return '—'
  const dims = shape.dims.map((d, i) => (i === 0 ? 'N' : String(d)))
  return `[${dims.join(', ')}]${shape.dtype === 'long' ? ' (int)' : ''}`
}

export function formatParams(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

export function inputToShape(input: InputSpec): TensorShape {
  switch (input.mode) {
    case 'image':
      return { dims: [input.batch, input.channels, input.height, input.width], dtype: 'float' }
    case 'vector':
      return { dims: [input.batch, input.features], dtype: 'float' }
    case 'sequence_tokens':
      return { dims: [input.batch, input.seqLen], dtype: 'long' }
    case 'sequence_float':
      return { dims: [input.batch, input.seqLen, input.seqFeatures], dtype: 'float' }
  }
}

export function inferArchitecture(input: InputSpec, layers: LayerNode[]): ArchitectureReport {
  const start = inputToShape(input)
  let cur: TensorShape | null = start
  let totalParams = 0
  let hasErrors = false
  const steps: LayerInference[] = []

  for (const layer of layers) {
    const inp: TensorShape | null = cur
    if (!inp) {
      steps.push({ id: layer.id, inputShape: null, outputShape: null, params: 0, error: 'Upstream shape error' })
      continue
    }
    const p = layer.params
    const dims: number[] = inp.dims
    let out: TensorShape | null = null
    let params = 0
    let error: string | undefined

    switch (layer.kind) {
      case 'Conv2d': {
        if (inp.dtype !== 'float' || dims.length !== 4) {
          error = `Conv2d expects a 4-D tensor [N, C, H, W], got ${formatShape(inp)}.`
          break
        }
        const [, cIn, h, w] = dims
        const cOut = Math.max(1, p.outChannels ?? 16)
        const k = Math.max(1, p.kernelSize ?? 3)
        const s = Math.max(1, p.stride ?? 1)
        const pad = Math.max(0, p.padding ?? 0)
        const hOut = Math.floor((h + 2 * pad - k) / s) + 1
        const wOut = Math.floor((w + 2 * pad - k) / s) + 1
        if (hOut <= 0 || wOut <= 0) {
          error = `Output spatial size became [${hOut}, ${wOut}]. Reduce kernel/stride or add padding.`
          break
        }
        out = { dims: [dims[0], cOut, hOut, wOut], dtype: 'float' }
        params = cOut * cIn * k * k + (p.bias !== false ? cOut : 0)
        break
      }
      case 'MaxPool2d':
      case 'AvgPool2d': {
        if (inp.dtype !== 'float' || dims.length !== 4) {
          error = `${layer.kind} expects a 4-D tensor [N, C, H, W], got ${formatShape(inp)}.`
          break
        }
        const [, c, h, w] = dims
        const k = Math.max(1, p.kernelSize ?? 2)
        const s = Math.max(1, p.stride ?? k)
        const pad = Math.max(0, p.padding ?? 0)
        const hOut = Math.floor((h + 2 * pad - k) / s) + 1
        const wOut = Math.floor((w + 2 * pad - k) / s) + 1
        if (hOut <= 0 || wOut <= 0) {
          error = `Spatial size became [${hOut}, ${wOut}] after pooling.`
          break
        }
        out = { dims: [dims[0], c, hOut, wOut], dtype: 'float' }
        break
      }
      case 'AdaptiveAvgPool2d': {
        if (inp.dtype !== 'float' || dims.length !== 4) {
          error = `AdaptiveAvgPool2d expects a 4-D tensor [N, C, H, W], got ${formatShape(inp)}.`
          break
        }
        out = { dims: [dims[0], dims[1], Math.max(1, p.outH ?? 1), Math.max(1, p.outW ?? 1)], dtype: 'float' }
        break
      }
      case 'Flatten': {
        if (dims.length < 2) {
          error = `Cannot flatten ${formatShape(inp)}.`
          break
        }
        const prod = dims.slice(1).reduce((a, b) => a * b, 1)
        out = { dims: [dims[0], prod], dtype: inp.dtype }
        break
      }
      case 'Linear': {
        if (inp.dtype === 'long') {
          error = 'Linear expects floating-point input. Insert an Embedding layer after token IDs.'
          break
        }
        if (dims.length === 4) {
          error = `Linear got 4-D image tensor ${formatShape(inp)}. Insert a Flatten layer first.`
          break
        }
        const fIn = dims[dims.length - 1]
        const fOut = Math.max(1, p.outFeatures ?? 64)
        out = { dims: [...dims.slice(0, -1), fOut], dtype: 'float' }
        params = fIn * fOut + (p.bias !== false ? fOut : 0)
        break
      }
      case 'Embedding': {
        if (inp.dtype !== 'long' || dims.length !== 2) {
          error = `Embedding expects integer token IDs [N, L], got ${formatShape(inp)}.`
          break
        }
        const v = Math.max(1, p.numEmbeddings ?? 5000)
        const d = Math.max(1, p.embeddingDim ?? 64)
        out = { dims: [dims[0], dims[1], d], dtype: 'float' }
        params = v * d
        break
      }
      case 'LSTM':
      case 'GRU': {
        if (inp.dtype !== 'float' || dims.length !== 3) {
          error = `${layer.kind} expects 3-D sequence tensor [N, L, D], got ${formatShape(inp)}.`
          break
        }
        const dIn = dims[2]
        const h = Math.max(1, p.hiddenSize ?? 64)
        const nL = Math.max(1, p.numLayers ?? 1)
        const gates = layer.kind === 'LSTM' ? 4 : 3
        for (let l = 0; l < nL; l++) {
          const li = l === 0 ? dIn : h
          params += gates * (li * h + h * h + 2 * h)
        }
        out = p.returnLastOnly !== false
          ? { dims: [dims[0], h], dtype: 'float' }
          : { dims: [dims[0], dims[1], h], dtype: 'float' }
        break
      }
      case 'BatchNorm1d': {
        if (inp.dtype !== 'float' || (dims.length !== 2 && dims.length !== 3)) {
          error = `BatchNorm1d expects 2-D [N, F] or 3-D [N, C, L], got ${formatShape(inp)}.`
          break
        }
        params = 2 * dims[1]
        out = { dims: [...dims], dtype: 'float' }
        break
      }
      case 'BatchNorm2d': {
        if (inp.dtype !== 'float' || dims.length !== 4) {
          error = `BatchNorm2d expects a 4-D tensor [N, C, H, W], got ${formatShape(inp)}.`
          break
        }
        params = 2 * dims[1]
        out = { dims: [...dims], dtype: 'float' }
        break
      }
      case 'Dropout':
      case 'ReLU':
      case 'LeakyReLU':
      case 'GELU':
      case 'Sigmoid':
      case 'Tanh':
      case 'Softmax': {
        if (inp.dtype !== 'float') {
          error = `${layer.kind} expects floating-point input, got token IDs.`
          break
        }
        out = { dims: [...inp.dims], dtype: 'float' }
        break
      }
    }

    if (error) hasErrors = true
    totalParams += params
    steps.push({ id: layer.id, inputShape: inp, outputShape: out, params, error })
    cur = out
  }

  return {
    inputShape: start,
    steps,
    finalShape: cur,
    totalParams,
    hasErrors,
  }
}
