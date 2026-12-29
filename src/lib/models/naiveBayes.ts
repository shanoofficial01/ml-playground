import type { Point } from '../datasets'

export interface GaussianParams {
  classLabel: number
  count: number
  prior: number
  meanX: number
  meanY: number
  varX: number
  varY: number
  covXY: number // 0 for Naive Bayes, full covariance for QDA
  det: number
  invXX: number
  invXY: number
  invYY: number
}

export interface BayesBreakdown {
  classLabel: number
  prior: number
  likX: number | null // null in QDA mode
  likY: number | null
  jointLik: number
  unnorm: number
  posterior: number
}

export interface BayesModel {
  mode: 'nb' | 'qda'
  nClasses: number
  classes: GaussianParams[]
}

const MIN_VAR = 0.08
const SQRT_2PI = Math.sqrt(2 * Math.PI)

function gauss1D(x: number, mean: number, variance: number): number {
  const z = (x - mean) * (x - mean)
  return Math.exp(-0.5 * z / variance) / (SQRT_2PI * Math.sqrt(variance))
}

export function fitGaussianBayes(points: Point[], nClasses: number, mode: 'nb' | 'qda'): BayesModel {
  const total = Math.max(1, points.length)
  const classes: GaussianParams[] = []

  for (let c = 0; c < nClasses; c++) {
    const pts = points.filter((p) => p.label === c)
    const count = pts.length
    if (count === 0) {
      classes.push({
        classLabel: c,
        count: 0,
        prior: 1 / nClasses,
        meanX: 0,
        meanY: 0,
        varX: 1,
        varY: 1,
        covXY: 0,
        det: 1,
        invXX: 1,
        invXY: 0,
        invYY: 1,
      })
      continue
    }
    let mx = 0
    let my = 0
    for (const p of pts) {
      mx += p.x
      my += p.y
    }
    mx /= count
    my /= count

    let vx = 0
    let vy = 0
    let cxy = 0
    for (const p of pts) {
      const dx = p.x - mx
      const dy = p.y - my
      vx += dx * dx
      vy += dy * dy
      cxy += dx * dy
    }
    const denom = Math.max(1, count)
    vx = vx / denom + MIN_VAR
    vy = vy / denom + MIN_VAR
    cxy = mode === 'qda' ? cxy / denom : 0

    const det = Math.max(1e-6, vx * vy - cxy * cxy)
    classes.push({
      classLabel: c,
      count,
      prior: count / total,
      meanX: mx,
      meanY: my,
      varX: vx,
      varY: vy,
      covXY: cxy,
      det,
      invXX: vy / det,
      invXY: -cxy / det,
      invYY: vx / det,
    })
  }

  return { mode, nClasses, classes }
}

export function predictBayesDetails(model: BayesModel, x: number, y: number): BayesBreakdown[] {
  const raw: BayesBreakdown[] = model.classes.map((g) => {
    if (model.mode === 'nb') {
      const likX = gauss1D(x, g.meanX, g.varX)
      const likY = gauss1D(y, g.meanY, g.varY)
      const jointLik = likX * likY
      return {
        classLabel: g.classLabel,
        prior: g.prior,
        likX,
        likY,
        jointLik,
        unnorm: g.prior * jointLik,
        posterior: 0,
      }
    }
    const dx = x - g.meanX
    const dy = y - g.meanY
    const quad = dx * dx * g.invXX + 2 * dx * dy * g.invXY + dy * dy * g.invYY
    const jointLik = Math.exp(-0.5 * quad) / (2 * Math.PI * Math.sqrt(g.det))
    return {
      classLabel: g.classLabel,
      prior: g.prior,
      likX: null,
      likY: null,
      jointLik,
      unnorm: g.prior * jointLik,
      posterior: 0,
    }
  })

  const sum = raw.reduce((a, b) => a + b.unnorm, 0)
  for (const r of raw) {
    r.posterior = sum > 0 ? r.unnorm / sum : 1 / model.nClasses
  }
  return raw
}

export function predictBayesClass(model: BayesModel, x: number, y: number): { label: number; confidence: number } {
  const details = predictBayesDetails(model, x, y)
  let best = details[0]
  for (let i = 1; i < details.length; i++) {
    if (details[i].posterior > best.posterior) best = details[i]
  }
  return { label: best.classLabel, confidence: best.posterior }
}

export function bayesAccuracy(model: BayesModel, points: Point[]): number {
  if (!points.length) return 0
  let ok = 0
  for (const p of points) {
    if (predictBayesClass(model, p.x, p.y).label === p.label) ok++
  }
  return ok / points.length
}

/** Closed-form eigen-decomposition of a 2×2 symmetric covariance matrix for drawing ellipses. */
export function covarianceEllipse(g: GaussianParams): { rx: number; ry: number; angle: number } {
  const a = g.varX
  const b = g.covXY
  const c = g.varY
  const trace = a + c
  const disc = Math.sqrt(Math.max(0, (a - c) * (a - c) + 4 * b * b))
  const l1 = Math.max(1e-6, 0.5 * (trace + disc))
  const l2 = Math.max(1e-6, 0.5 * (trace - disc))
  const angle = Math.abs(b) < 1e-10 ? (a >= c ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b)
  return { rx: Math.sqrt(l1), ry: Math.sqrt(l2), angle }
}
