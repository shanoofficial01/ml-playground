import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Legend, Select, Slider, Stat, Toggle } from '../../components/ui'
import { PauseIcon, PlayIcon, ResetIcon, StepIcon } from '../../components/icons'
import { CLASS_HEX, INK, mix, type RGB } from '../../lib/colors'

type SurfaceId = 'bowl' | 'valley' | 'rosenbrock' | 'waves'
type OptimizerId = 'sgd' | 'momentum' | 'rmsprop' | 'adam'

interface SurfaceDef {
  label: string
  domain: [number, number]
  start: [number, number]
  minVal: number
  f: (x: number, y: number) => number
  grad: (x: number, y: number) => [number, number]
  formula: string
}

const SURFACES: Record<SurfaceId, SurfaceDef> = {
  bowl: {
    label: 'Quadratic bowl',
    domain: [-5, 5],
    start: [4.2, 3.3],
    minVal: 0,
    f: (x, y) => 0.25 * (x * x + y * y),
    grad: (x, y) => [0.5 * x, 0.5 * y],
    formula: 'f(x,y) = 0.25(x^2 + y^2)',
  },
  valley: {
    label: 'Elongated valley',
    domain: [-5, 5],
    start: [4.4, 2.2],
    minVal: 0,
    f: (x, y) => 0.08 * x * x + 1.2 * y * y,
    grad: (x, y) => [0.16 * x, 2.4 * y],
    formula: 'f(x,y) = 0.08x^2 + 1.2y^2',
  },
  rosenbrock: {
    label: 'Rosenbrock valley',
    domain: [-2.5, 2.5],
    start: [-1.7, 1.8],
    minVal: 0,
    f: (x, y) => (1 - x) * (1 - x) + 10 * (y - x * x) * (y - x * x),
    grad: (x, y) => [
      -2 * (1 - x) - 40 * x * (y - x * x),
      20 * (y - x * x),
    ],
    formula: 'f(x,y) = (1 - x)^2 + 10(y - x^2)^2',
  },
  waves: {
    label: 'Waves & saddle',
    domain: [-5, 5],
    start: [3.6, 3.9],
    minVal: -0.9,
    f: (x, y) => 0.14 * (x * x + y * y) + Math.sin(1.2 * x) * Math.cos(1.2 * y),
    grad: (x, y) => [
      0.28 * x + 1.2 * Math.cos(1.2 * x) * Math.cos(1.2 * y),
      0.28 * y - 1.2 * Math.sin(1.2 * x) * Math.sin(1.2 * y),
    ],
    formula: 'f(x,y) = 0.14(x^2 + y^2) + \\sin(1.2x)\\cos(1.2y)',
  },
}

const OPT_META: Record<OptimizerId, { label: string; color: string }> = {
  sgd: { label: 'SGD', color: CLASS_HEX[0] },
  momentum: { label: 'Momentum', color: CLASS_HEX[1] },
  rmsprop: { label: 'RMSProp', color: CLASS_HEX[2] },
  adam: { label: 'Adam', color: CLASS_HEX[3] },
}

const ALL_OPTS: OptimizerId[] = ['sgd', 'momentum', 'rmsprop', 'adam']

interface OptState {
  x: number
  y: number
  vx: number
  vy: number
  sx: number
  sy: number
  t: number
  path: { x: number; y: number }[]
  losses: number[]
}

function initState(surf: SurfaceDef, start: [number, number]): OptState {
  return {
    x: start[0],
    y: start[1],
    vx: 0,
    vy: 0,
    sx: 0,
    sy: 0,
    t: 0,
    path: [{ x: start[0], y: start[1] }],
    losses: [surf.f(start[0], start[1])],
  }
}

function stepState(st: OptState, opt: OptimizerId, surf: SurfaceDef, lr: number, beta: number) {
  let [gx, gy] = surf.grad(st.x, st.y)
  const gnorm = Math.hypot(gx, gy)
  if (gnorm > 50) {
    gx = (gx / gnorm) * 50
    gy = (gy / gnorm) * 50
  }
  st.t += 1
  const eps = 1e-8
  if (opt === 'sgd') {
    st.x -= lr * gx
    st.y -= lr * gy
  } else if (opt === 'momentum') {
    st.vx = beta * st.vx + gx
    st.vy = beta * st.vy + gy
    st.x -= lr * st.vx
    st.y -= lr * st.vy
  } else if (opt === 'rmsprop') {
    const rho = Math.max(0.5, beta)
    st.sx = rho * st.sx + (1 - rho) * gx * gx
    st.sy = rho * st.sy + (1 - rho) * gy * gy
    st.x -= (lr * gx) / (Math.sqrt(st.sx) + eps)
    st.y -= (lr * gy) / (Math.sqrt(st.sy) + eps)
  } else {
    const b1 = Math.min(0.95, beta)
    const b2 = 0.999
    st.vx = b1 * st.vx + (1 - b1) * gx
    st.vy = b1 * st.vy + (1 - b1) * gy
    st.sx = b2 * st.sx + (1 - b2) * gx * gx
    st.sy = b2 * st.sy + (1 - b2) * gy * gy
    const mhX = st.vx / (1 - Math.pow(b1, st.t))
    const mhY = st.vy / (1 - Math.pow(b1, st.t))
    const vhX = st.sx / (1 - Math.pow(b2, st.t))
    const vhY = st.sy / (1 - Math.pow(b2, st.t))
    st.x -= (lr * mhX) / (Math.sqrt(vhX) + eps)
    st.y -= (lr * mhY) / (Math.sqrt(vhY) + eps)
  }

  const [lo, hi] = surf.domain
  const pad = (hi - lo) * 0.4
  st.x = Math.max(lo - pad, Math.min(hi + pad, st.x))
  st.y = Math.max(lo - pad, Math.min(hi + pad, st.y))
  if (st.path.length < 400) {
    st.path.push({ x: st.x, y: st.y })
    st.losses.push(surf.f(st.x, st.y))
  }
}

const LOW_RGB: RGB = [225, 240, 234] // soft teal-cream low loss
const MID_RGB: RGB = [244, 236, 214] // warm paper mid
const HIGH_RGB: RGB = [196, 134, 102] // terracotta high loss
const CONTOUR_RGB: RGB = [98, 108, 114]

export default function GradientDescent() {
  const [surfaceId, setSurfaceId] = useState<SurfaceId>('valley')
  const [optimizer, setOptimizer] = useState<OptimizerId>('sgd')
  const [compareAll, setCompareAll] = useState(true)
  const [lrExp, setLrExp] = useState(-0.7) // 10^-0.7 ≈ 0.2
  const [beta, setBeta] = useState(0.85)
  const [playing, setPlaying] = useState(false)
  const [start, setStart] = useState<[number, number]>(SURFACES.valley.start)
  const [, setTick] = useState(0)

  const lr = Math.pow(10, lrExp)
  const surf = SURFACES[surfaceId]

  const statesRef = useRef<Record<OptimizerId, OptState>>({
    sgd: initState(surf, start),
    momentum: initState(surf, start),
    rmsprop: initState(surf, start),
    adam: initState(surf, start),
  })

  const resetStates = useCallback(
    (nextSurf = surf, nextStart = start) => {
      setPlaying(false)
      statesRef.current = {
        sgd: initState(nextSurf, nextStart),
        momentum: initState(nextSurf, nextStart),
        rmsprop: initState(nextSurf, nextStart),
        adam: initState(nextSurf, nextStart),
      }
      setTick((t) => t + 1)
    },
    [surf, start],
  )

  const stepOnce = useCallback(
    (steps = 1) => {
      const ids = compareAll ? ALL_OPTS : [optimizer]
      for (let s = 0; s < steps; s++) {
        for (const id of ids) stepState(statesRef.current[id], id, surf, lr, beta)
      }
      setTick((t) => t + 1)
    },
    [compareAll, optimizer, surf, lr, beta],
  )

  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last = 0
    const loop = (now: number) => {
      if (now - last >= 55) {
        last = now
        stepOnce(1)
        const active = statesRef.current[compareAll ? 'sgd' : optimizer]
        if (active.t >= 260) {
          setPlaying(false)
          return
        }
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [playing, stepOnce, compareAll, optimizer])

  const background = useMemo(() => {
    const [lo, hi] = surf.domain
    const cornerMax = Math.max(surf.f(lo, lo), surf.f(hi, hi), surf.f(lo, hi), surf.f(hi, lo))
    const scaleMax = Math.log1p(Math.max(1, cornerMax - surf.minVal))
    return (x: number, y: number): RGB => {
      const v = surf.f(x, y)
      const s = Math.min(1, Math.log1p(Math.max(0, v - surf.minVal)) / scaleMax)
      const base = s < 0.45 ? mix(LOW_RGB, MID_RGB, s / 0.45) : mix(MID_RGB, HIGH_RGB, (s - 0.45) / 0.55)
      const band = (s * 12) % 1
      if (band < 0.055) return mix(base, CONTOUR_RGB, 0.32)
      return base
    }
  }, [surf])

  const activeIds = compareAll ? ALL_OPTS : [optimizer]
  const focusState = statesRef.current[optimizer]
  const chartSeries = activeIds.map((id) => ({
    label: OPT_META[id].label,
    color: OPT_META[id].color,
    values: statesRef.current[id].losses,
  }))

  return (
    <LessonLayout
      title="Gradient Descent"
      lede="Mochi wants to find her warm sunbeam at the very bottom of the valley. She simply feels which way the floor tilts under her paws and takes a step downhill!"
      story={
        <CatStoryPlayer
          topic="gradient-descent"
          live={{ lr, loss: focusState.losses[focusState.losses.length - 1] }}
          liveBadge={lr > 0.65 ? 'Huge step! Mochi bounces!' : `Paw step = ${lr.toFixed(2)}`}
        />
      }
      visual={
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Plot2D
            id="gd-plot"
            domain={surf.domain}
            background={background}
            backgroundResolution={84}
            onPointerDown={(w) => {
              const pt: [number, number] = [w.x, w.y]
              setStart(pt)
              resetStates(surf, pt)
            }}
            drawOver={(ctx, v) => {
              // Mark global minimum where known cleanly.
              const minPt = surfaceId === 'rosenbrock' ? { x: 1, y: 1 } : surfaceId === 'waves' ? null : { x: 0, y: 0 }
              if (minPt) {
                const mx = v.px(minPt.x)
                const my = v.py(minPt.y)
                ctx.save()
                ctx.strokeStyle = 'rgba(29,40,54,0.65)'
                ctx.lineWidth = 1.8
                ctx.beginPath()
                ctx.moveTo(mx - 6, my)
                ctx.lineTo(mx + 6, my)
                ctx.moveTo(mx, my - 6)
                ctx.lineTo(mx, my + 6)
                ctx.stroke()
                ctx.restore()
              }

              // Draw trajectories
              for (const id of activeIds) {
                const st = statesRef.current[id]
                const color = OPT_META[id].color
                if (st.path.length > 1) {
                  ctx.save()
                  ctx.strokeStyle = color
                  ctx.lineWidth = 2.4
                  ctx.lineJoin = 'round'
                  ctx.lineCap = 'round'
                  ctx.beginPath()
                  ctx.moveTo(v.px(st.path[0].x), v.py(st.path[0].y))
                  for (let i = 1; i < st.path.length; i++) {
                    ctx.lineTo(v.px(st.path[i].x), v.py(st.path[i].y))
                  }
                  ctx.stroke()
                  // Trail dots
                  ctx.fillStyle = color
                  for (let i = 0; i < st.path.length - 1; i += Math.max(1, Math.floor(st.path.length / 24))) {
                    ctx.beginPath()
                    ctx.arc(v.px(st.path[i].x), v.py(st.path[i].y), 2.3, 0, Math.PI * 2)
                    ctx.fill()
                  }
                  ctx.restore()
                }
                // Current ball
                ctx.save()
                ctx.beginPath()
                ctx.arc(v.px(st.x), v.py(st.y), 6.5, 0, Math.PI * 2)
                ctx.fillStyle = color
                ctx.fill()
                ctx.lineWidth = 2.2
                ctx.strokeStyle = '#ffffff'
                ctx.stroke()
                ctx.restore()
              }

              // Start pin
              ctx.save()
              ctx.beginPath()
              ctx.arc(v.px(start[0]), v.py(start[1]), 4.5, 0, Math.PI * 2)
              ctx.fillStyle = INK
              ctx.fill()
              ctx.strokeStyle = '#ffffff'
              ctx.lineWidth = 1.5
              ctx.stroke()
              ctx.restore()
            }}
            hint="Click anywhere to move the start point"
          />
          <Legend items={activeIds.map((id) => ({ color: OPT_META[id].color, label: OPT_META[id].label }))} />
          <div style={{ padding: '4px 4px 2px' }}>
            <div className="field-label" style={{ marginBottom: 6 }}>
              <span>Loss vs. step</span>
              <span className="muted" style={{ fontSize: '0.75rem' }}>lower is better</span>
            </div>
            <MiniChart series={chartSeries} height={118} xLabel="Step" emptyText="Press Play to run" />
          </div>
        </div>
      }
      controls={
        <>
          <Select
            id="gd-surface"
            label="Loss surface"
            value={surfaceId}
            options={(Object.keys(SURFACES) as SurfaceId[]).map((k) => ({ value: k, label: SURFACES[k].label }))}
            onChange={(id) => {
              const ns = SURFACES[id]
              setSurfaceId(id)
              setStart(ns.start)
              resetStates(ns, ns.start)
            }}
          />
          <Select
            id="gd-optimizer"
            label="Optimizer"
            value={optimizer}
            options={ALL_OPTS.map((k) => ({ value: k, label: OPT_META[k].label }))}
            onChange={setOptimizer}
          />
          <Toggle id="gd-compare" label="Compare all 4 optimizers" checked={compareAll} onChange={setCompareAll} />
          <Slider
            id="gd-lr"
            label="Learning rate"
            value={lrExp}
            min={-3}
            max={0}
            step={0.05}
            onChange={setLrExp}
            format={(e) => Math.pow(10, e).toFixed(Math.pow(10, e) < 0.01 ? 4 : 3)}
            help="Log scale from 0.001 to 1.0."
          />
          <Slider
            id="gd-beta"
            label="Momentum / β"
            value={beta}
            min={0}
            max={0.98}
            step={0.02}
            onChange={setBeta}
            format={(v) => v.toFixed(2)}
            help="Controls smoothing for Momentum, RMSProp & Adam."
          />
          <div className="control-row">
            <button type="button" className="btn btn-primary" id="gd-play" onClick={() => setPlaying((p) => !p)}>
              {playing ? <PauseIcon /> : <PlayIcon />} {playing ? 'Pause' : 'Play'}
            </button>
            <button type="button" className="btn" id="gd-step" onClick={() => stepOnce(1)} disabled={playing}>
              <StepIcon /> Step
            </button>
            <button type="button" className="btn btn-ghost" id="gd-reset" onClick={() => resetStates()}>
              <ResetIcon /> Reset
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Step" value={focusState.t} />
            <Stat label="Loss" value={focusState.losses[focusState.losses.length - 1].toFixed(3)} />
            <Stat label="Position" value={`${focusState.x.toFixed(1)}, ${focusState.y.toFixed(1)}`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Almost every modern ML model learns by minimizing a loss function. At each step, the optimizer computes the{' '}
            <strong>gradient</strong> — the direction of steepest ascent — and moves in the opposite direction.
          </p>
          <ul>
            <li><strong>SGD</strong> takes a plain step proportional to the slope. It zig-zags across steep narrow valleys.</li>
            <li><strong>Momentum</strong> keeps a running velocity, damping oscillations and accelerating along consistent slopes.</li>
            <li><strong>RMSProp</strong> scales each axis by its recent gradient size so steep axes take smaller steps.</li>
            <li><strong>Adam</strong> combines Momentum and RMSProp with bias correction — the default workhorse of deep learning.</li>
          </ul>
          <Callout>
            <span>
              <strong>Try it:</strong> switch to <em>Elongated valley</em> and compare all 4 optimizers with learning rate{' '}
              <code>0.6</code>. Notice how SGD bounces wildly up and down the steep y-wall while Adam glides smoothly to{' '}
              <code>(0, 0)</code>.
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title="How Mochi takes one step downhill"
            tokens={[
              { id: 't1', story: 'Mochi’s next spot', tex: '\\theta_{t+1}', label: 'Where Mochi lands next', mlTerm: 'Updated weights', meaning: 'After feeling the floor slope and taking one step downhill.', value: `(${focusState.x.toFixed(2)}, ${focusState.y.toFixed(2)})`, tone: 'c' },
              { id: 'eq', story: '=', tex: '=', interactive: false },
              { id: 't0', story: 'Spot right now', tex: '\\theta_t', label: 'Current position', mlTerm: 'Current weights', meaning: 'Where Mochi’s paws are standing right this second.', value: `(${focusState.x.toFixed(2)}, ${focusState.y.toFixed(2)})`, tone: 'b' },
              { id: 'minus', story: '−', tex: '-', interactive: false },
              { id: 'eta', story: 'Paw step size', tex: '\\eta', label: 'How big a leap Mochi takes', mlTerm: 'Learning rate (η)', meaning: 'Small number = careful baby steps. Huge number = cartoon leaps right past the sunbeam!', value: lr.toFixed(3), tone: 'a' },
              { id: 'dot', story: '×', tex: '\\cdot', interactive: false },
              { id: 'g', story: 'Floor slope', tex: '\\nabla f(\\theta_t)', label: 'Steepness under paws', mlTerm: 'Gradient (∇f)', meaning: 'Always points uphill — so subtracting it sends Mochi straight downhill!', value: `(${surf.grad(focusState.x, focusState.y)[0].toFixed(2)}, ${surf.grad(focusState.x, focusState.y)[1].toFixed(2)})`, tone: 'd' },
            ]}
            substitutedTex={(() => {
              const [gx, gy] = surf.grad(focusState.x, focusState.y)
              const nx = focusState.x - lr * gx
              const ny = focusState.y - lr * gy
              return `(${nx.toFixed(2)},\\, ${ny.toFixed(2)}) = (${focusState.x.toFixed(2)},\\, ${focusState.y.toFixed(2)}) - ${lr.toFixed(3)}\\,(${gx.toFixed(2)},\\, ${gy.toFixed(2)})`
            })()}
          />
          <p className="muted" style={{ fontSize: '0.84rem' }}>
            Valley shape formula: <M>{surf.formula}</M>. (Click <strong>∑ Math</strong> above anytime to connect the story words to real symbols!)
          </p>
        </>
      }
      footer={
        <>
          <StoryCheck
            path="/learn/gradient-descent"
            experimentTitle="Give Mochi rocket boots!"
            experimentPrompt="Switch to Elongated valley and drag Learning rate up to 0.70, then press Play. Watch what happens to Mochi both in the video above and on the contour map!"
            liveReaction={
              lr > 0.65
                ? `Whoa! Paw step ${lr.toFixed(2)} is huge — Mochi is bouncing right past the sunbeam!`
                : focusState.losses[focusState.losses.length - 1] < 0.05 && focusState.t > 0
                  ? `Purr! Loss is ${focusState.losses[focusState.losses.length - 1].toFixed(4)} — Mochi found the warm sunbeam!`
                  : `Step ${focusState.t} · Distance from sunbeam (loss): ${focusState.losses[focusState.losses.length - 1].toFixed(3)}.`
            }
          />
          <LessonNav currentPath="/learn/gradient-descent" />
        </>
      }
    />
  )
}
