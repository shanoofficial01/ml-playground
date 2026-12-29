import { gaussian, makeRng, shuffleInPlace } from './rng'

/** A 2-D labelled point. Coordinates live in roughly [-6, 6]². */
export interface Point {
  x: number
  y: number
  /** Class label (0, 1, 2, …). For regression data this is unused (0). */
  label: number
}

export type ClassificationDataset = 'blobs' | 'circles' | 'xor' | 'spiral' | 'moons' | 'gaussian3'

export const DATASET_LABELS: Record<ClassificationDataset, string> = {
  blobs: 'Two blobs',
  circles: 'Circles',
  xor: 'XOR',
  spiral: 'Spiral',
  moons: 'Moons',
  gaussian3: 'Three clusters',
}

export interface DatasetOptions {
  n?: number
  noise?: number // 0..1
  seed?: number
}

/** Generate a 2-D classification dataset. Labels are 0/1 (or 0/1/2 for gaussian3). */
export function makeClassification(kind: ClassificationDataset, opts: DatasetOptions = {}): Point[] {
  const n = opts.n ?? 200
  const noise = opts.noise ?? 0.2
  const rng = makeRng(opts.seed ?? 7)
  const pts: Point[] = []

  switch (kind) {
    case 'blobs': {
      const s = 0.6 + noise * 2.2
      for (let i = 0; i < n; i++) {
        const label = i % 2
        const c = label === 0 ? [-2, -1.6] : [2, 1.6]
        pts.push({ x: gaussian(rng, c[0], s), y: gaussian(rng, c[1], s), label })
      }
      break
    }
    case 'gaussian3': {
      const s = 0.6 + noise * 1.8
      const centers = [
        [-2.6, -1.6],
        [2.6, -1.6],
        [0, 2.8],
      ]
      for (let i = 0; i < n; i++) {
        const label = i % 3
        pts.push({ x: gaussian(rng, centers[label][0], s), y: gaussian(rng, centers[label][1], s), label })
      }
      break
    }
    case 'circles': {
      for (let i = 0; i < n; i++) {
        const label = i % 2
        const r = label === 0 ? rng() * 2 : 3 + rng() * 1.8
        const a = rng() * Math.PI * 2
        const j = noise * 1.4
        pts.push({ x: r * Math.cos(a) + gaussian(rng, 0, j), y: r * Math.sin(a) + gaussian(rng, 0, j), label })
      }
      break
    }
    case 'xor': {
      for (let i = 0; i < n; i++) {
        const pad = 0.3
        let x = rng() * 10 - 5
        let y = rng() * 10 - 5
        x += x > 0 ? pad : -pad
        y += y > 0 ? pad : -pad
        const label = x * y >= 0 ? 0 : 1
        const j = noise * 1.2
        pts.push({ x: x + gaussian(rng, 0, j), y: y + gaussian(rng, 0, j), label })
      }
      break
    }
    case 'spiral': {
      const half = Math.floor(n / 2)
      for (let c = 0; c < 2; c++) {
        for (let i = 0; i < half; i++) {
          const r = (i / half) * 5
          const t = (1.75 * i) / half * 2 * Math.PI + c * Math.PI
          const j = noise * 0.9
          pts.push({ x: r * Math.sin(t) + gaussian(rng, 0, j), y: r * Math.cos(t) + gaussian(rng, 0, j), label: c })
        }
      }
      break
    }
    case 'moons': {
      for (let i = 0; i < n; i++) {
        const label = i % 2
        const t = rng() * Math.PI
        const j = noise * 0.9
        let x: number, y: number
        if (label === 0) {
          x = Math.cos(t) * 2.6 - 1.3
          y = Math.sin(t) * 2.6 - 0.8
        } else {
          x = 1.3 - Math.cos(t) * 2.6
          y = 0.8 - Math.sin(t) * 2.6
        }
        pts.push({ x: x + gaussian(rng, 0, j), y: y + gaussian(rng, 0, j), label })
      }
      break
    }
  }
  return shuffleInPlace(pts, rng)
}

export type RegressionShape = 'linear' | 'quadratic' | 'sine'

/** 1-D regression data: x in [-5, 5], label unused. */
export function makeRegression(shape: RegressionShape, opts: DatasetOptions = {}): Point[] {
  const n = opts.n ?? 60
  const noise = opts.noise ?? 0.3
  const rng = makeRng(opts.seed ?? 11)
  const pts: Point[] = []
  for (let i = 0; i < n; i++) {
    const x = rng() * 10 - 5
    let y: number
    if (shape === 'linear') y = 0.7 * x + 0.5
    else if (shape === 'quadratic') y = 0.22 * x * x - 2
    else y = 2.4 * Math.sin(x * 0.9)
    pts.push({ x, y: y + gaussian(rng, 0, noise * 2.2), label: 0 })
  }
  return pts
}

/** Unlabelled clusters for k-means / PCA style demos. */
export function makeClusters(k: number, opts: DatasetOptions = {}): Point[] {
  const n = opts.n ?? 240
  const noise = opts.noise ?? 0.3
  const rng = makeRng(opts.seed ?? 3)
  const centers: [number, number][] = []
  for (let c = 0; c < k; c++) {
    const a = (c / k) * Math.PI * 2 + rng() * 0.6
    const r = 2.4 + rng() * 1.6
    centers.push([Math.cos(a) * r, Math.sin(a) * r])
  }
  const pts: Point[] = []
  for (let i = 0; i < n; i++) {
    const c = i % k
    const s = 0.45 + noise * 1.6
    pts.push({ x: gaussian(rng, centers[c][0], s), y: gaussian(rng, centers[c][1], s), label: c })
  }
  return shuffleInPlace(pts, rng)
}

/** Split into train/test by ratio (data assumed already shuffled). */
export function trainTestSplit<T>(data: T[], testRatio = 0.3): { train: T[]; test: T[] } {
  const nTest = Math.round(data.length * testRatio)
  return { test: data.slice(0, nTest), train: data.slice(nTest) }
}
