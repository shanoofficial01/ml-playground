/**
 * Lightweight 2-D marching-squares iso-contour generator.
 * Returns arrays of line segments in world coordinates where `fn(x, y) === level`.
 */
export interface Segment {
  x1: number
  y1: number
  x2: number
  y2: number
}

export function extractContours(
  fn: (x: number, y: number) => number,
  domain: [number, number],
  level = 0,
  resolution = 50,
): Segment[] {
  const [lo, hi] = domain
  const n = resolution
  const step = (hi - lo) / n
  const grid = new Float32Array((n + 1) * (n + 1))

  for (let j = 0; j <= n; j++) {
    const y = lo + j * step
    for (let i = 0; i <= n; i++) {
      const x = lo + i * step
      grid[j * (n + 1) + i] = fn(x, y) - level
    }
  }

  const interp = (a: number, b: number, va: number, vb: number) => {
    const d = vb - va
    if (Math.abs(d) < 1e-12) return (a + b) * 0.5
    const t = Math.max(0, Math.min(1, -va / d))
    return a + t * (b - a)
  }

  const segs: Segment[] = []
  for (let j = 0; j < n; j++) {
    const y0 = lo + j * step
    const y1 = y0 + step
    for (let i = 0; i < n; i++) {
      const x0 = lo + i * step
      const x1 = x0 + step
      const v0 = grid[j * (n + 1) + i] // bottom-left
      const v1 = grid[j * (n + 1) + i + 1] // bottom-right
      const v2 = grid[(j + 1) * (n + 1) + i + 1] // top-right
      const v3 = grid[(j + 1) * (n + 1) + i] // top-left

      let mask = 0
      if (v0 >= 0) mask |= 1
      if (v1 >= 0) mask |= 2
      if (v2 >= 0) mask |= 4
      if (v3 >= 0) mask |= 8
      if (mask === 0 || mask === 15) continue

      const bottom = { x: interp(x0, x1, v0, v1), y: y0 }
      const right = { x: x1, y: interp(y0, y1, v1, v2) }
      const top = { x: interp(x0, x1, v3, v2), y: y1 }
      const left = { x: x0, y: interp(y0, y1, v0, v3) }

      const push = (p: { x: number; y: number }, q: { x: number; y: number }) => {
        segs.push({ x1: p.x, y1: p.y, x2: q.x, y2: q.y })
      }

      switch (mask) {
        case 1:
        case 14:
          push(left, bottom)
          break
        case 2:
        case 13:
          push(bottom, right)
          break
        case 3:
        case 12:
          push(left, right)
          break
        case 4:
        case 11:
          push(right, top)
          break
        case 5: {
          const center = (v0 + v1 + v2 + v3) * 0.25
          if (center >= 0) {
            push(left, top)
            push(bottom, right)
          } else {
            push(left, bottom)
            push(right, top)
          }
          break
        }
        case 6:
        case 9:
          push(bottom, top)
          break
        case 7:
        case 8:
          push(left, top)
          break
        case 10: {
          const center = (v0 + v1 + v2 + v3) * 0.25
          if (center >= 0) {
            push(left, bottom)
            push(right, top)
          } else {
            push(left, top)
            push(bottom, right)
          }
          break
        }
      }
    }
  }
  return segs
}

/** Draw marching-squares segments on a Plot2D canvas context. */
export function drawContourSegments(
  ctx: CanvasRenderingContext2D,
  px: (x: number) => number,
  py: (y: number) => number,
  segs: Segment[],
  color: string,
  width = 2.2,
  dash: number[] = [],
) {
  if (!segs.length) return
  ctx.save()
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.lineCap = 'round'
  ctx.setLineDash(dash)
  ctx.beginPath()
  for (const s of segs) {
    ctx.moveTo(px(s.x1), py(s.y1))
    ctx.lineTo(px(s.x2), py(s.y2))
  }
  ctx.stroke()
  ctx.restore()
}
