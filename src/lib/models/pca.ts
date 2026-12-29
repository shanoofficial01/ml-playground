import type { Point } from '../datasets'

export interface PCAResult {
  meanX: number
  meanY: number
  stdX: number
  stdY: number
  standardized: boolean
  /** Transformed points (centered, optionally divided by std) */
  cov: [[number, number], [number, number]]
  lambda1: number
  lambda2: number
  /** Unit eigenvectors in working space */
  v1: [number, number]
  v2: [number, number]
  explained1: number
  explained2: number
  /** Projected points mapped back to world space */
  projectedWorld: { x: number; y: number }[]
  /** Mean squared reconstruction error in working space */
  reconstructionMse: number
  /** Angle of PC1 in degrees (0..180) */
  angleDeg: number
}

export function computePCA2D(points: Point[], standardize: boolean): PCAResult {
  const n = Math.max(1, points.length)
  let meanX = 0
  let meanY = 0
  for (const p of points) {
    meanX += p.x
    meanY += p.y
  }
  meanX /= n
  meanY /= n

  let varX = 0
  let varY = 0
  for (const p of points) {
    const dx = p.x - meanX
    const dy = p.y - meanY
    varX += dx * dx
    varY += dy * dy
  }
  const stdX = Math.max(1e-6, Math.sqrt(varX / n))
  const stdY = Math.max(1e-6, Math.sqrt(varY / n))

  const sx = standardize ? stdX : 1
  const sy = standardize ? stdY : 1

  let cxx = 0
  let cyy = 0
  let cxy = 0
  for (const p of points) {
    const u = (p.x - meanX) / sx
    const v = (p.y - meanY) / sy
    cxx += u * u
    cyy += v * v
    cxy += u * v
  }
  const denom = Math.max(1, n - 1)
  cxx /= denom
  cyy /= denom
  cxy /= denom

  const trace = cxx + cyy
  const disc = Math.sqrt(Math.max(0, (cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy))
  const lambda1 = Math.max(0, 0.5 * (trace + disc))
  const lambda2 = Math.max(0, 0.5 * (trace - disc))

  let v1x: number
  let v1y: number
  if (Math.abs(cxy) < 1e-10) {
    v1x = cxx >= cyy ? 1 : 0
    v1y = cxx >= cyy ? 0 : 1
  } else {
    v1x = cxy
    v1y = lambda1 - cxx
    const norm = Math.hypot(v1x, v1y) || 1
    v1x /= norm
    v1y /= norm
  }
  if (v1x < 0 || (Math.abs(v1x) < 1e-6 && v1y < 0)) {
    v1x = -v1x
    v1y = -v1y
  }
  const v2x = -v1y
  const v2y = v1x

  const totalVar = Math.max(1e-9, lambda1 + lambda2)
  let mse = 0
  const projectedWorld = points.map((p) => {
    const u = (p.x - meanX) / sx
    const v = (p.y - meanY) / sy
    const t = u * v1x + v * v1y
    const pu = t * v1x
    const pv = t * v1y
    const du = u - pu
    const dv = v - pv
    mse += du * du + dv * dv
    return { x: meanX + pu * sx, y: meanY + pv * sy }
  })
  mse /= n

  let angleDeg = (Math.atan2(v1y, v1x) * 180) / Math.PI
  if (angleDeg < 0) angleDeg += 180

  return {
    meanX,
    meanY,
    stdX,
    stdY,
    standardized: standardize,
    cov: [
      [cxx, cxy],
      [cxy, cyy],
    ],
    lambda1,
    lambda2,
    v1: [v1x, v1y],
    v2: [v2x, v2y],
    explained1: lambda1 / totalVar,
    explained2: lambda2 / totalVar,
    projectedWorld,
    reconstructionMse: mse,
    angleDeg,
  }
}
