import type { Point } from '../datasets'

export type KernelKind = 'linear' | 'rbf'

export interface SVMOptions {
  kernel: KernelKind
  C: number
  gamma: number
  tol?: number
}

const SCALE = 0.25 // Maps [-6, 6] to [-1.5, 1.5] so default C/gamma feel natural.

/**
 * Platt's Simplified SMO solver for binary soft-margin SVM (labels 0/1 mapped to -1/+1).
 * Works cleanly in-browser for up to ~250 points with linear or RBF kernels.
 */
export class SVM {
  readonly xs: Float64Array
  readonly ys: Float64Array
  readonly labels: Int8Array // -1 or +1
  readonly n: number
  readonly alphas: Float64Array
  b = 0
  passesDone = 0
  private readonly K: Float64Array
  readonly kernel: KernelKind
  readonly C: number
  readonly gamma: number
  private readonly tol: number

  constructor(points: Point[], opts: SVMOptions) {
    this.n = points.length
    this.xs = new Float64Array(this.n)
    this.ys = new Float64Array(this.n)
    this.labels = new Int8Array(this.n)
    this.alphas = new Float64Array(this.n)
    this.kernel = opts.kernel
    this.C = opts.C
    this.gamma = opts.gamma
    this.tol = opts.tol ?? 1e-3

    for (let i = 0; i < this.n; i++) {
      this.xs[i] = points[i].x * SCALE
      this.ys[i] = points[i].y * SCALE
      this.labels[i] = points[i].label === 1 ? 1 : -1
    }

    this.K = new Float64Array(this.n * this.n)
    for (let i = 0; i < this.n; i++) {
      for (let j = i; j < this.n; j++) {
        const kv = this.kernelVal(this.xs[i], this.ys[i], this.xs[j], this.ys[j])
        this.K[i * this.n + j] = kv
        this.K[j * this.n + i] = kv
      }
    }
  }

  private kernelVal(ax: number, ay: number, bx: number, by: number): number {
    if (this.kernel === 'linear') {
      return ax * bx + ay * by
    }
    const dx = ax - bx
    const dy = ay - by
    return Math.exp(-this.gamma * (dx * dx + dy * dy))
  }

  private rawAtIndex(i: number): number {
    let sum = this.b
    const row = i * this.n
    for (let j = 0; j < this.n; j++) {
      const a = this.alphas[j]
      if (a > 0) sum += a * this.labels[j] * this.K[row + j]
    }
    return sum
  }

  /** Run up to `maxPasses` SMO sweeps. Returns number of alpha pairs updated. */
  step(maxPasses = 4): number {
    if (this.n < 2) return 0
    let totalChanged = 0
    let seed = this.passesDone * 131 + 17
    const randInt = (m: number) => {
      seed = (seed * 1664525 + 1013904223) >>> 0
      return seed % m
    }

    for (let pass = 0; pass < maxPasses; pass++) {
      let changed = 0
      for (let i = 0; i < this.n; i++) {
        const yi = this.labels[i]
        const aiOld = this.alphas[i]
        const Ei = this.rawAtIndex(i) - yi
        const r = yi * Ei
        if ((r < -this.tol && aiOld < this.C) || (r > this.tol && aiOld > 0)) {
          let j = randInt(this.n - 1)
          if (j >= i) j++
          const yj = this.labels[j]
          const ajOld = this.alphas[j]
          const Ej = this.rawAtIndex(j) - yj

          let L: number
          let H: number
          if (yi !== yj) {
            L = Math.max(0, ajOld - aiOld)
            H = Math.min(this.C, this.C + ajOld - aiOld)
          } else {
            L = Math.max(0, aiOld + ajOld - this.C)
            H = Math.min(this.C, aiOld + ajOld)
          }
          if (L >= H - 1e-12) continue

          const kii = this.K[i * this.n + i]
          const kjj = this.K[j * this.n + j]
          const kij = this.K[i * this.n + j]
          const eta = 2 * kij - kii - kjj
          if (eta >= -1e-12) continue

          let ajNew = ajOld - (yj * (Ei - Ej)) / eta
          if (ajNew > H) ajNew = H
          else if (ajNew < L) ajNew = L
          if (Math.abs(ajNew - ajOld) < 1e-5) continue

          const aiNew = aiOld + yi * yj * (ajOld - ajNew)
          const b1 = this.b - Ei - yi * (aiNew - aiOld) * kii - yj * (ajNew - ajOld) * kij
          const b2 = this.b - Ej - yi * (aiNew - aiOld) * kij - yj * (ajNew - ajOld) * kjj

          this.alphas[i] = aiNew
          this.alphas[j] = ajNew
          if (aiNew > 0 && aiNew < this.C) this.b = b1
          else if (ajNew > 0 && ajNew < this.C) this.b = b2
          else this.b = 0.5 * (b1 + b2)

          changed++
        }
      }
      this.passesDone++
      totalChanged += changed
      if (changed === 0) break
    }
    return totalChanged
  }

  /** Run until convergence (capped). */
  solve(maxSweeps = 180) {
    let unchangedStreak = 0
    for (let s = 0; s < maxSweeps; s++) {
      const c = this.step(1)
      if (c === 0) {
        unchangedStreak++
        if (unchangedStreak >= 6) break
      } else {
        unchangedStreak = 0
      }
    }
  }

  /** Signed margin score at world coordinates (x, y). Boundary is 0; margins are ±1. */
  decision(x: number, y: number): number {
    const sx = x * SCALE
    const sy = y * SCALE
    let sum = this.b
    for (let i = 0; i < this.n; i++) {
      const a = this.alphas[i]
      if (a > 1e-6) {
        sum += a * this.labels[i] * this.kernelVal(this.xs[i], this.ys[i], sx, sy)
      }
    }
    return sum
  }

  /** Linear weight vector in world coordinates (only meaningful for linear kernel). */
  linearWeights(): { wx: number; wy: number; b: number } | null {
    if (this.kernel !== 'linear') return null
    let wx = 0
    let wy = 0
    for (let i = 0; i < this.n; i++) {
      const a = this.alphas[i]
      if (a > 1e-6) {
        wx += a * this.labels[i] * this.xs[i]
        wy += a * this.labels[i] * this.ys[i]
      }
    }
    return { wx: wx * SCALE, wy: wy * SCALE, b: this.b }
  }

  /** Total margin width (2 / ||w||) in world units for linear kernel, else null. */
  marginWidth(): number | null {
    const w = this.linearWeights()
    if (!w) return null
    const norm = Math.hypot(w.wx, w.wy)
    return norm > 1e-6 ? 2 / norm : null
  }

  supportVectorIndices(): number[] {
    const out: number[] = []
    for (let i = 0; i < this.n; i++) {
      if (this.alphas[i] > 1e-3) out.push(i)
    }
    return out
  }

  accuracy(points: Point[]): number {
    if (!points.length) return 0
    let ok = 0
    for (const p of points) {
      const pred = this.decision(p.x, p.y) >= 0 ? 1 : 0
      if (pred === p.label) ok++
    }
    return ok / points.length
  }
}
