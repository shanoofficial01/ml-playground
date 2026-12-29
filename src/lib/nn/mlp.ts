/**
 * A small, dependency-free multilayer perceptron with mini-batch backprop.
 *
 * Used by the Neural Network Playground (2-D toy data) and the Digit
 * Recognizer (MNIST, 784 inputs). Everything lives in Float32Arrays so it
 * stays fast enough to train interactively in the browser (or in a worker).
 *
 * Shapes (row-major):
 *   W[l] : out_l × in_l      b[l] : out_l
 *   batch activations A[l] : batch × size_l
 */

import { gaussian, makeRng, type Rng } from '../rng'

export type Activation = 'relu' | 'leakyrelu' | 'tanh' | 'sigmoid' | 'linear'
/** Output head + matching loss. sigmoid→binary cross-entropy, softmax→cross-entropy, linear→MSE. */
export type OutputKind = 'sigmoid' | 'softmax' | 'linear'
export type OptimizerKind = 'sgd' | 'momentum' | 'adam'

export interface MLPConfig {
  /** Layer sizes including input and output, e.g. [2, 8, 8, 1]. */
  sizes: number[]
  activation: Activation
  output: OutputKind
  seed?: number
}

export interface TrainOptions {
  lr: number
  optimizer?: OptimizerKind
  /** L2 weight decay strength (applied to weights, not biases). */
  l2?: number
  /** L1 regularization strength. */
  l1?: number
  momentum?: number
  beta1?: number
  beta2?: number
}

const EPS = 1e-7

export function activate(kind: Activation, z: number): number {
  switch (kind) {
    case 'relu':
      return z > 0 ? z : 0
    case 'leakyrelu':
      return z > 0 ? z : 0.01 * z
    case 'tanh':
      return Math.tanh(z)
    case 'sigmoid':
      return 1 / (1 + Math.exp(-z))
    default:
      return z
  }
}

/** Derivative expressed in terms of pre-activation z and activation a. */
function dActivate(kind: Activation, z: number, a: number): number {
  switch (kind) {
    case 'relu':
      return z > 0 ? 1 : 0
    case 'leakyrelu':
      return z > 0 ? 1 : 0.01
    case 'tanh':
      return 1 - a * a
    case 'sigmoid':
      return a * (1 - a)
    default:
      return 1
  }
}

export class MLP {
  readonly sizes: number[]
  readonly activation: Activation
  readonly output: OutputKind
  W: Float32Array[] = []
  b: Float32Array[] = []
  /** Number of optimizer steps taken. */
  steps = 0

  // optimizer state
  private mW: Float32Array[] = []
  private mb: Float32Array[] = []
  private vW: Float32Array[] = []
  private vb: Float32Array[] = []
  // scratch buffers (resized lazily per batch size)
  private Z: Float32Array[] = []
  private A: Float32Array[] = []
  private dZ: Float32Array[] = []
  private gW: Float32Array[] = []
  private gb: Float32Array[] = []
  private batchCap = 0

  constructor(cfg: MLPConfig) {
    this.sizes = [...cfg.sizes]
    this.activation = cfg.activation
    this.output = cfg.output
    this.init(makeRng(cfg.seed ?? 1))
  }

  get numLayers() {
    return this.sizes.length - 1
  }

  get numParams() {
    let n = 0
    for (let l = 0; l < this.numLayers; l++) n += this.W[l].length + this.b[l].length
    return n
  }

  private init(rng: Rng) {
    const L = this.numLayers
    for (let l = 0; l < L; l++) {
      const fanIn = this.sizes[l]
      const fanOut = this.sizes[l + 1]
      // He init for ReLU-family, Xavier/Glorot otherwise.
      const std =
        this.activation === 'relu' || this.activation === 'leakyrelu' ? Math.sqrt(2 / fanIn) : Math.sqrt(2 / (fanIn + fanOut))
      const W = new Float32Array(fanOut * fanIn)
      for (let i = 0; i < W.length; i++) W[i] = gaussian(rng, 0, std)
      const b = new Float32Array(fanOut)
      if (this.activation === 'relu') b.fill(0.01)
      this.W.push(W)
      this.b.push(b)
      this.mW.push(new Float32Array(W.length))
      this.mb.push(new Float32Array(fanOut))
      this.vW.push(new Float32Array(W.length))
      this.vb.push(new Float32Array(fanOut))
      this.gW.push(new Float32Array(W.length))
      this.gb.push(new Float32Array(fanOut))
    }
  }

  private ensureBatch(n: number) {
    if (n <= this.batchCap) return
    this.batchCap = n
    this.Z = []
    this.A = []
    this.dZ = []
    this.A.push(new Float32Array(0)) // A[0] is the input view, set per call
    for (let l = 0; l < this.numLayers; l++) {
      const s = this.sizes[l + 1] * n
      this.Z.push(new Float32Array(s))
      this.A.push(new Float32Array(s))
      this.dZ.push(new Float32Array(s))
    }
  }

  /**
   * Batch forward pass. X is n × inputSize (row-major).
   * Returns per-layer activations (index 0 = input, last = output). The arrays
   * are internal scratch buffers: copy them if you need them later.
   */
  forwardBatch(X: Float32Array, n: number): Float32Array[] {
    this.ensureBatch(n)
    this.A[0] = X
    const L = this.numLayers
    for (let l = 0; l < L; l++) {
      const nin = this.sizes[l]
      const nout = this.sizes[l + 1]
      const W = this.W[l]
      const b = this.b[l]
      const Ain = this.A[l]
      const Z = this.Z[l]
      const Aout = this.A[l + 1]
      const last = l === L - 1
      for (let s = 0; s < n; s++) {
        const xo = s * nin
        const zo = s * nout
        for (let j = 0; j < nout; j++) {
          let acc = b[j]
          const wo = j * nin
          for (let i = 0; i < nin; i++) acc += W[wo + i] * Ain[xo + i]
          Z[zo + j] = acc
          if (!last) Aout[zo + j] = activate(this.activation, acc)
        }
        if (last) {
          if (this.output === 'sigmoid') {
            for (let j = 0; j < nout; j++) Aout[zo + j] = 1 / (1 + Math.exp(-Z[zo + j]))
          } else if (this.output === 'softmax') {
            let mx = -Infinity
            for (let j = 0; j < nout; j++) mx = Math.max(mx, Z[zo + j])
            let sum = 0
            for (let j = 0; j < nout; j++) {
              const e = Math.exp(Z[zo + j] - mx)
              Aout[zo + j] = e
              sum += e
            }
            for (let j = 0; j < nout; j++) Aout[zo + j] /= sum
          } else {
            for (let j = 0; j < nout; j++) Aout[zo + j] = Z[zo + j]
          }
        }
      }
    }
    return this.A.slice(0, L + 1)
  }

  /** Forward a single sample; returns a fresh copy of the output vector. */
  predict(x: ArrayLike<number>): Float32Array {
    const X = x instanceof Float32Array ? x : Float32Array.from(x)
    const out = this.forwardBatch(X, 1)
    return out[out.length - 1].slice(0, this.sizes[this.sizes.length - 1])
  }

  /** Forward a single sample and return copies of every layer's activations. */
  activations(x: ArrayLike<number>): Float32Array[] {
    const X = x instanceof Float32Array ? x : Float32Array.from(x)
    const A = this.forwardBatch(X, 1)
    return A.map((a, l) => a.slice(0, this.sizes[l]))
  }

  /**
   * Loss on a batch. For sigmoid/softmax `Y` holds class indices (binary: 0/1);
   * for linear output it holds n × outSize regression targets.
   */
  loss(X: Float32Array, Y: ArrayLike<number>, n: number): number {
    const A = this.forwardBatch(X, n)
    return this.lossFromOutput(A[A.length - 1], Y, n)
  }

  private lossFromOutput(out: Float32Array, Y: ArrayLike<number>, n: number): number {
    const k = this.sizes[this.sizes.length - 1]
    let total = 0
    for (let s = 0; s < n; s++) {
      if (this.output === 'sigmoid') {
        const p = Math.min(1 - EPS, Math.max(EPS, out[s * k]))
        total += Y[s] ? -Math.log(p) : -Math.log(1 - p)
      } else if (this.output === 'softmax') {
        total += -Math.log(Math.max(EPS, out[s * k + Y[s]]))
      } else {
        for (let j = 0; j < k; j++) {
          const d = out[s * k + j] - Y[s * k + j]
          total += 0.5 * d * d
        }
      }
    }
    return total / n
  }

  /** One optimizer step on a mini-batch. Returns the batch loss (before the update). */
  trainBatch(X: Float32Array, Y: ArrayLike<number>, n: number, opts: TrainOptions): number {
    const A = this.forwardBatch(X, n)
    const L = this.numLayers
    const k = this.sizes[L]
    const out = A[L]
    const loss = this.lossFromOutput(out, Y, n)

    // Output gradient: for each matched head/loss pair dL/dZ = (ŷ − y) / n
    const dZL = this.dZ[L - 1]
    for (let s = 0; s < n; s++) {
      for (let j = 0; j < k; j++) {
        const idx = s * k + j
        let target: number
        if (this.output === 'sigmoid') target = Y[s] ? 1 : 0
        else if (this.output === 'softmax') target = Y[s] === j ? 1 : 0
        else target = Y[idx]
        dZL[idx] = (out[idx] - target) / n
      }
    }

    for (let l = L - 1; l >= 0; l--) {
      const nin = this.sizes[l]
      const nout = this.sizes[l + 1]
      const dZ = this.dZ[l]
      const Ain = A[l]
      const gW = this.gW[l]
      const gb = this.gb[l]
      const W = this.W[l]
      gW.fill(0)
      gb.fill(0)
      for (let s = 0; s < n; s++) {
        const zo = s * nout
        const xo = s * nin
        for (let j = 0; j < nout; j++) {
          const d = dZ[zo + j]
          if (d === 0) continue
          gb[j] += d
          const wo = j * nin
          for (let i = 0; i < nin; i++) gW[wo + i] += d * Ain[xo + i]
        }
      }
      // Propagate to previous layer (pre-activation).
      if (l > 0) {
        const dPrev = this.dZ[l - 1]
        const Zp = this.Z[l - 1]
        for (let s = 0; s < n; s++) {
          const zo = s * nout
          const po = s * nin
          for (let i = 0; i < nin; i++) {
            let acc = 0
            for (let j = 0; j < nout; j++) acc += dZ[zo + j] * W[j * nin + i]
            dPrev[po + i] = acc * dActivate(this.activation, Zp[po + i], Ain[po + i])
          }
        }
      }
    }

    this.applyGradients(opts)
    return loss
  }

  private applyGradients(o: TrainOptions) {
    const lr = o.lr
    const opt = o.optimizer ?? 'sgd'
    const l2 = o.l2 ?? 0
    const l1 = o.l1 ?? 0
    const mu = o.momentum ?? 0.9
    const b1 = o.beta1 ?? 0.9
    const b2 = o.beta2 ?? 0.999
    this.steps++
    const t = this.steps
    const bc1 = 1 - Math.pow(b1, t)
    const bc2 = 1 - Math.pow(b2, t)

    for (let l = 0; l < this.numLayers; l++) {
      const pairs: [Float32Array, Float32Array, Float32Array, Float32Array, boolean][] = [
        [this.W[l], this.gW[l], this.mW[l], this.vW[l], true],
        [this.b[l], this.gb[l], this.mb[l], this.vb[l], false],
      ]
      for (const [P, G, M, V, isW] of pairs) {
        for (let i = 0; i < P.length; i++) {
          let g = G[i]
          if (isW) {
            if (l2) g += l2 * P[i]
            if (l1) g += l1 * Math.sign(P[i])
          }
          if (opt === 'sgd') {
            P[i] -= lr * g
          } else if (opt === 'momentum') {
            M[i] = mu * M[i] + g
            P[i] -= lr * M[i]
          } else {
            M[i] = b1 * M[i] + (1 - b1) * g
            V[i] = b2 * V[i] + (1 - b2) * g * g
            P[i] -= (lr * (M[i] / bc1)) / (Math.sqrt(V[i] / bc2) + 1e-8)
          }
        }
      }
    }
  }

  /** Serializable snapshot (e.g. to send to/from a Web Worker). */
  toJSON() {
    return {
      sizes: this.sizes,
      activation: this.activation,
      output: this.output,
      W: this.W.map((w) => Array.from(w)),
      b: this.b.map((b) => Array.from(b)),
    }
  }

  /** Copy weights from raw typed arrays (same architecture). */
  setWeights(W: Float32Array[], b: Float32Array[]) {
    for (let l = 0; l < this.numLayers; l++) {
      this.W[l].set(W[l])
      this.b[l].set(b[l])
    }
  }
}

/** Shuffle helper for index arrays used in mini-batch training. */
export function shuffledIndices(n: number, rng: Rng = Math.random): Uint32Array {
  const idx = new Uint32Array(n)
  for (let i = 0; i < n; i++) idx[i] = i
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    const t = idx[i]
    idx[i] = idx[j]
    idx[j] = t
  }
  return idx
}
