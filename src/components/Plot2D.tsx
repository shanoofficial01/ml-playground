import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Point } from '../lib/datasets'
import { CLASS_HEX, INK_3, type RGB } from '../lib/colors'

/**
 * Plot2D — the shared square canvas used by every 2-D lesson.
 *
 * World coordinates span `domain` on both axes (default [-6, 6]); y points up.
 * Rendering order: background field → axes → `draw` → points → `drawOver`.
 * The canvas re-renders after every React render of the parent, so animate
 * by updating parent state (e.g. a tick counter) inside requestAnimationFrame.
 */

export interface PlotView {
  /** world x → css px */
  px: (x: number) => number
  /** world y → css px */
  py: (y: number) => number
  /** css px → world */
  toWorld: (px: number, py: number) => { x: number; y: number }
  /** size of the square in css px */
  size: number
  domain: [number, number]
  /** css px per world unit */
  scale: number
}

export interface PointStyle {
  fill?: string
  stroke?: string
  radius?: number
  hollow?: boolean
  alpha?: number
}

export interface Plot2DProps {
  id?: string
  domain?: [number, number]
  points?: Point[]
  /** Colour of the background at a world coordinate. Sampled on a coarse grid. */
  background?: ((x: number, y: number) => RGB) | null
  /** Grid cells per side for `background` (default 90). */
  backgroundResolution?: number
  /** Smooth (bilinear) upscaling of the background grid (default true). */
  smoothBackground?: boolean
  showAxes?: boolean
  pointRadius?: number
  pointStyle?: (p: Point, i: number) => PointStyle | null
  draw?: (ctx: CanvasRenderingContext2D, view: PlotView) => void
  drawOver?: (ctx: CanvasRenderingContext2D, view: PlotView) => void
  onPointerDown?: (w: { x: number; y: number }, e: React.PointerEvent<HTMLCanvasElement>) => void
  onPointerMove?: (w: { x: number; y: number }, e: React.PointerEvent<HTMLCanvasElement>) => void
  onPointerUp?: (w: { x: number; y: number }, e: React.PointerEvent<HTMLCanvasElement>) => void
  hint?: string
  /** CSS aspect-ratio of the frame (default 1). Non-square frames still map the domain to the shorter side… use 1 unless needed. */
  className?: string
}

export function Plot2D({
  id,
  domain = [-6, 6],
  points = [],
  background,
  backgroundResolution = 90,
  smoothBackground = true,
  showAxes = true,
  pointRadius = 4.5,
  pointStyle,
  draw,
  drawOver,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  hint,
  className = '',
}: Plot2DProps) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const bgCanvas = useRef<HTMLCanvasElement | null>(null)
  const [size, setSize] = useState(0)

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const r = entry.contentRect
      setSize(Math.floor(Math.min(r.width, r.height)))
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const makeView = useCallback(
    (s: number): PlotView => {
      const [lo, hi] = domain
      const scale = s / (hi - lo)
      return {
        px: (x) => (x - lo) * scale,
        py: (y) => (hi - y) * scale,
        toWorld: (px, py) => ({ x: lo + px / scale, y: hi - py / scale }),
        size: s,
        domain,
        scale,
      }
    },
    [domain],
  )

  // Draw after every render.
  useLayoutEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || size <= 0) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const W = Math.round(size * dpr)
    if (canvas.width !== W || canvas.height !== W) {
      canvas.width = W
      canvas.height = W
    }
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, size, size)
    const view = makeView(size)

    // Background field
    if (background) {
      const res = backgroundResolution
      if (!bgCanvas.current) bgCanvas.current = document.createElement('canvas')
      const bc = bgCanvas.current
      if (bc.width !== res) {
        bc.width = res
        bc.height = res
      }
      const bctx = bc.getContext('2d')!
      const img = bctx.createImageData(res, res)
      const [lo, hi] = domain
      const step = (hi - lo) / res
      let k = 0
      for (let j = 0; j < res; j++) {
        const y = hi - (j + 0.5) * step
        for (let i = 0; i < res; i++) {
          const x = lo + (i + 0.5) * step
          const c = background(x, y)
          img.data[k++] = c[0]
          img.data[k++] = c[1]
          img.data[k++] = c[2]
          img.data[k++] = 255
        }
      }
      bctx.putImageData(img, 0, 0)
      ctx.imageSmoothingEnabled = smoothBackground
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(bc, 0, 0, size, size)
    } else {
      ctx.fillStyle = '#f7f4ee'
      ctx.fillRect(0, 0, size, size)
    }

    // Axes + ticks
    if (showAxes) {
      const [lo, hi] = domain
      ctx.save()
      ctx.strokeStyle = 'rgba(29, 40, 54, 0.16)'
      ctx.lineWidth = 1
      ctx.beginPath()
      if (lo < 0 && hi > 0) {
        ctx.moveTo(view.px(0) + 0.5, 0)
        ctx.lineTo(view.px(0) + 0.5, size)
        ctx.moveTo(0, view.py(0) + 0.5)
        ctx.lineTo(size, view.py(0) + 0.5)
      }
      ctx.stroke()
      ctx.fillStyle = INK_3
      ctx.font = '10px "JetBrains Mono", monospace'
      const span = hi - lo
      const tick = span > 16 ? 5 : span > 8 ? 2 : 1
      ctx.beginPath()
      for (let t = Math.ceil(lo / tick) * tick; t <= hi; t += tick) {
        if (t === 0 || t === lo || t === hi) continue
        const x = view.px(t)
        const y = view.py(t)
        const ox = lo < 0 && hi > 0 ? view.py(0) : size
        const oy = lo < 0 && hi > 0 ? view.px(0) : 0
        ctx.moveTo(x + 0.5, ox - 3)
        ctx.lineTo(x + 0.5, ox + 3)
        ctx.moveTo(oy - 3, y + 0.5)
        ctx.lineTo(oy + 3, y + 0.5)
      }
      ctx.stroke()
      ctx.restore()
    }

    draw?.(ctx, view)

    // Points
    for (let i = 0; i < points.length; i++) {
      const p = points[i]
      const st = pointStyle ? pointStyle(p, i) : {}
      if (st === null) continue
      const r = st.radius ?? pointRadius
      const fill = st.fill ?? (p.label >= 0 ? CLASS_HEX[p.label % CLASS_HEX.length] : '#7f8993')
      const x = view.px(p.x)
      const y = view.py(p.y)
      ctx.globalAlpha = st.alpha ?? 1
      ctx.beginPath()
      ctx.arc(x, y, r, 0, Math.PI * 2)
      if (st.hollow) {
        ctx.lineWidth = 2
        ctx.strokeStyle = fill
        ctx.fillStyle = 'rgba(255,255,255,0.85)'
        ctx.fill()
        ctx.stroke()
      } else {
        ctx.fillStyle = fill
        ctx.fill()
        ctx.lineWidth = 1.25
        ctx.strokeStyle = st.stroke ?? 'rgba(255,255,255,0.95)'
        ctx.stroke()
      }
      ctx.globalAlpha = 1
    }

    drawOver?.(ctx, view)
  })

  const toWorld = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    return makeView(size).toWorld(e.clientX - rect.left, e.clientY - rect.top)
  }

  const interactive = !!(onPointerDown || onPointerMove)

  return (
    <div ref={wrapRef} className={`canvas-wrap ${interactive ? 'clickable' : ''} ${className}`}>
      <canvas
        id={id}
        ref={canvasRef}
        style={{ width: size || '100%', height: size || '100%', margin: '0 auto' }}
        onPointerDown={onPointerDown ? (e) => onPointerDown(toWorld(e), e) : undefined}
        onPointerMove={onPointerMove ? (e) => onPointerMove(toWorld(e), e) : undefined}
        onPointerUp={onPointerUp ? (e) => onPointerUp(toWorld(e), e) : undefined}
        onContextMenu={interactive ? (e) => e.preventDefault() : undefined}
      />
      {hint && <div className="canvas-hint">{hint}</div>}
    </div>
  )
}

/** Draw a line through world points (helper for regression curves, boundaries…). */
export function strokePath(
  ctx: CanvasRenderingContext2D,
  view: PlotView,
  pts: { x: number; y: number }[],
  color: string,
  width = 2.5,
  dash: number[] = [],
) {
  if (pts.length < 2) return
  ctx.save()
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  ctx.setLineDash(dash)
  ctx.beginPath()
  ctx.moveTo(view.px(pts[0].x), view.py(pts[0].y))
  for (let i = 1; i < pts.length; i++) ctx.lineTo(view.px(pts[i].x), view.py(pts[i].y))
  ctx.stroke()
  ctx.restore()
}

/** Line a·x + b·y + c = 0 clipped to the domain. */
export function strokeLine(
  ctx: CanvasRenderingContext2D,
  view: PlotView,
  a: number,
  b: number,
  c: number,
  color: string,
  width = 2.5,
  dash: number[] = [],
) {
  const [lo, hi] = view.domain
  const pts: { x: number; y: number }[] = []
  if (Math.abs(b) > 1e-9) {
    pts.push({ x: lo, y: -(a * lo + c) / b }, { x: hi, y: -(a * hi + c) / b })
  } else if (Math.abs(a) > 1e-9) {
    pts.push({ x: -c / a, y: lo }, { x: -c / a, y: hi })
  }
  strokePath(ctx, view, pts, color, width, dash)
}
