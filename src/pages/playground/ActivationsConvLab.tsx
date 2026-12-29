import { useEffect, useMemo, useRef, useState } from 'react'
import { InteractiveFormula, type FormulaToken } from '../../components/InteractiveFormula'
import { LessonNav, MasteryCard } from '../../components/MasteryCard'
import { Callout, Panel, Segmented, Select, Slider, Toggle } from '../../components/ui'
import { PauseIcon, PlayIcon, StepIcon } from '../../components/icons'
import { ACCENT, CLASS_HEX, INK, INK_3, LINE, divergingColor, rgba } from '../../lib/colors'
import './ActivationsConvLab.css'

type ActId = 'relu' | 'leakyrelu' | 'gelu' | 'sigmoid' | 'tanh' | 'silu'
type LossId = 'bce' | 'mse' | 'hinge' | 'huber'

const ACT_DEFS: Record<ActId, { label: string; color: string; fn: (z: number) => number; dfn: (z: number) => number; tex: string; dtex: string; note: string }> = {
  relu: {
    label: 'ReLU',
    color: CLASS_HEX[0],
    fn: (z) => (z > 0 ? z : 0),
    dfn: (z) => (z > 0 ? 1 : 0),
    tex: '\\max(0, z)',
    dtex: '1 \\text{ if } z>0 \\text{ else } 0',
    note: 'Fast and avoids vanishing gradients for z > 0, but negative neurons output 0 and can "die".',
  },
  leakyrelu: {
    label: 'LeakyReLU',
    color: CLASS_HEX[2],
    fn: (z) => (z > 0 ? z : 0.1 * z),
    dfn: (z) => (z > 0 ? 1 : 0.1),
    tex: '\\max(0.1z, z)',
    dtex: '1 \\text{ if } z>0 \\text{ else } 0.1',
    note: 'Keeps a small negative slope (shown exaggerated at 0.1×) so gradients never completely die.',
  },
  sigmoid: {
    label: 'Sigmoid',
    color: CLASS_HEX[1],
    fn: (z) => 1 / (1 + Math.exp(-z)),
    dfn: (z) => {
      const s = 1 / (1 + Math.exp(-z))
      return s * (1 - s)
    },
    tex: '\\frac{1}{1+e^{-z}}',
    dtex: '\\sigma(z)(1-\\sigma(z))',
    note: 'Outputs probabilities in (0, 1), but derivative peaks at 0.25 and vanishes when |z| is large.',
  },
  tanh: {
    label: 'Tanh',
    color: CLASS_HEX[3],
    fn: (z) => Math.tanh(z),
    dfn: (z) => 1 - Math.tanh(z) ** 2,
    tex: '\\frac{e^z - e^{-z}}{e^z + e^{-z}}',
    dtex: '1 - \\tanh^2(z)',
    note: 'Zero-centered in (−1, 1), steeper than sigmoid near 0, yet still saturates in the tails.',
  },
  gelu: {
    label: 'GELU',
    color: '#7c5cbf',
    fn: (z) => 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))),
    dfn: (z) => {
      const eps = 1e-4
      const g = (x: number) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))
      return (g(z + eps) - g(z - eps)) / (2 * eps)
    },
    tex: 'z\\,\\Phi(z)',
    dtex: '\\Phi(z) + z\\phi(z)',
    note: 'Smooth curve used in modern Transformers (BERT, GPT, ViT) — gently bends around 0.',
  },
  silu: {
    label: 'SiLU / Swish',
    color: '#b88f1d',
    fn: (z) => z / (1 + Math.exp(-z)),
    dfn: (z) => {
      const s = 1 / (1 + Math.exp(-z))
      return s + z * s * (1 - s)
    },
    tex: 'z\\,\\sigma(z)',
    dtex: '\\sigma(z) + z\\sigma(z)(1-\\sigma(z))',
    note: 'Self-gated smooth activation that allows a tiny negative dip near z ≈ −1.28.',
  },
}

const LOSS_DEFS: Record<LossId, { label: string; color: string; fn: (p: number, y: number) => number; dfn: (p: number, y: number) => number; tex: string; note: string }> = {
  bce: {
    label: 'Cross-Entropy',
    color: CLASS_HEX[0],
    fn: (p, y) => {
      const pc = Math.max(0.01, Math.min(0.99, p))
      return -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc))
    },
    dfn: (p, y) => {
      const pc = Math.max(0.01, Math.min(0.99, p))
      return -(y / pc - (1 - y) / (1 - pc))
    },
    tex: '-[y\\log\\hat{p} + (1-y)\\log(1-\\hat{p})]',
    note: 'Huge penalty & steep slope when confidently wrong — drives fast classification learning.',
  },
  mse: {
    label: 'MSE',
    color: CLASS_HEX[1],
    fn: (p, y) => (p - y) ** 2,
    dfn: (p, y) => 2 * (p - y),
    tex: '(\\hat{p} - y)^2',
    note: 'Smooth quadratic bowl; gentler than cross-entropy when a classifier is very wrong.',
  },
  huber: {
    label: 'Huber (δ=0.4)',
    color: ACCENT,
    fn: (p, y) => {
      const d = Math.abs(p - y)
      const del = 0.4
      return d <= del ? 0.5 * d * d : del * (d - 0.5 * del)
    },
    dfn: (p, y) => {
      const diff = p - y
      const del = 0.4
      return Math.abs(diff) <= del ? diff : del * Math.sign(diff)
    },
    tex: '\\text{quadratic near }0,\\;\\text{linear for outliers}',
    note: 'Caps the slope at ±δ so extreme outlier errors cannot destabilize updates.',
  },
  hinge: {
    label: 'Hinge (0/1→−1/+1)',
    color: CLASS_HEX[3],
    fn: (p, y) => {
      const s = 2 * p - 1
      const ys = y === 1 ? 1 : -1
      return Math.max(0, 1 - ys * s)
    },
    dfn: (p, y) => {
      const s = 2 * p - 1
      const ys = y === 1 ? 1 : -1
      return 1 - ys * s > 0 ? -2 * ys : 0
    },
    tex: '\\max(0,\\; 1 - y_s(2\\hat{p}-1))',
    note: 'Used by SVMs — stops penalizing once a sample sits safely past the margin.',
  },
}

function makePresetImage(id: string): number[][] {
  const g = Array.from({ length: 12 }, () => new Array<number>(12).fill(0))
  const set = (r: number, c: number) => { if (r >= 0 && r < 12 && c >= 0 && c < 12) g[r][c] = 1 }
  if (id === 'seven') {
    for (let c = 2; c <= 9; c++) { set(2, c); set(3, c) }
    for (let r = 3; r <= 9; r++) {
      const c = Math.round(9 - (r - 3) * 0.8)
      set(r, c)
      set(r, c - 1)
    }
  } else if (id === 'zero') {
    for (let r = 2; r <= 9; r++) for (let c = 3; c <= 8; c++) {
      if (r === 2 || r === 9 || c === 3 || c === 8) set(r, c)
    }
  } else if (id === 'cross') {
    for (let i = 1; i <= 10; i++) { set(5, i); set(6, i); set(i, 5); set(i, 6) }
  } else if (id === 'diag') {
    for (let i = 1; i <= 10; i++) { set(i, i); set(i, i + 1) }
  } else {
    for (let r = 3; r <= 8; r++) for (let c = 3; c <= 8; c++) set(r, c)
  }
  return g
}

const KERNEL_PRESETS: Record<string, { label: string; k: number[][] }> = {
  vert: { label: 'Vertical edge', k: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]] },
  horiz: { label: 'Horizontal edge', k: [[-1, -1, -1], [0, 0, 0], [1, 1, 1]] },
  sobel: { label: 'Sobel X', k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  sharpen: { label: 'Sharpen', k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  blur: { label: 'Box blur', k: [[0.11, 0.11, 0.11], [0.11, 0.11, 0.11], [0.11, 0.11, 0.11]] },
  emboss: { label: 'Emboss', k: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]] },
  identity: { label: 'Identity', k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
}

export default function ActivationsConvLab() {
  const [tab, setTab] = useState<'act' | 'conv'>('act')

  // Tab A state
  const [primaryAct, setPrimaryAct] = useState<ActId>('sigmoid')
  const [compareActs, setCompareActs] = useState<ActId[]>(['relu', 'tanh'])
  const [probeZ, setProbeZ] = useState(4.2)
  const [lossId, setLossId] = useState<LossId>('bce')
  const [targetY, setTargetY] = useState<0 | 1>(1)
  const [probeP, setProbeP] = useState(0.22)
  const [visitedVanishing, setVisitedVanishing] = useState(false)

  // Tab B state
  const [imgPreset, setImgPreset] = useState('seven')
  const [image, setImage] = useState<number[][]>(() => makePresetImage('seven'))
  const [kernelPreset, setKernelPreset] = useState('vert')
  const [kernel, setKernel] = useState<number[][]>(() => KERNEL_PRESETS.vert.k.map((r) => [...r]))
  const [winPos, setWinPos] = useState<{ r: number; c: number }>({ r: 2, c: 4 })
  const [applyRelu, setApplyRelu] = useState(false)
  const [playingConv, setPlayingConv] = useState(false)
  const [usedConv, setUsedConv] = useState(false)
  const paintValRef = useRef<number | null>(null)

  const actCanvasRef = useRef<HTMLCanvasElement>(null)
  const lossCanvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (primaryAct === 'sigmoid' && Math.abs(probeZ) >= 4) {
      setVisitedVanishing(true)
    }
  }, [primaryAct, probeZ])

  useEffect(() => {
    if (!playingConv || tab !== 'conv') return
    const timer = window.setInterval(() => {
      setUsedConv(true)
      setWinPos((p) => {
        const nextC = p.c + 1
        if (nextC < 10) return { r: p.r, c: nextC }
        return { r: (p.r + 1) % 10, c: 0 }
      })
    }, 180)
    return () => window.clearInterval(timer)
  }, [playingConv, tab])

  // Draw Activation + Derivative canvas
  useEffect(() => {
    if (tab !== 'act') return
    const c = actCanvasRef.current
    if (!c) return
    const W = 440
    const H = 250
    c.width = W
    c.height = H
    const ctx = c.getContext('2d')!
    ctx.fillStyle = '#f7f4ee'
    ctx.fillRect(0, 0, W, H)

    const pad = 28
    const sx = (z: number) => pad + ((z + 6) / 12) * (W - 2 * pad)
    const sy = (v: number) => H / 2 - (v / 3.2) * (H / 2 - pad)

    // Grid
    ctx.strokeStyle = LINE
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(pad, sy(0)); ctx.lineTo(W - pad, sy(0))
    ctx.moveTo(sx(0), pad); ctx.lineTo(sx(0), H - pad)
    ctx.stroke()

    ctx.fillStyle = INK_3
    ctx.font = '10px "JetBrains Mono", monospace'
    ctx.fillText('z = −6', pad, sy(0) + 14)
    ctx.fillText('z = +6', W - pad - 34, sy(0) + 14)
    ctx.fillText('f(z)', sx(0) + 5, pad + 6)

    // Faint comparisons
    for (const id of compareActs) {
      if (id === primaryAct) continue
      const def = ACT_DEFS[id]
      ctx.save()
      ctx.strokeStyle = def.color
      ctx.globalAlpha = 0.28
      ctx.lineWidth = 1.6
      ctx.beginPath()
      for (let i = 0; i <= 140; i++) {
        const z = -6 + (i / 140) * 12
        const v = Math.max(-3.5, Math.min(3.5, def.fn(z)))
        if (i === 0) ctx.moveTo(sx(z), sy(v))
        else ctx.lineTo(sx(z), sy(v))
      }
      ctx.stroke()
      ctx.restore()
    }

    // Primary f(z) solid & f'(z) dashed
    const pDef = ACT_DEFS[primaryAct]
    ctx.save()
    ctx.strokeStyle = pDef.color
    ctx.lineWidth = 2.8
    ctx.beginPath()
    for (let i = 0; i <= 180; i++) {
      const z = -6 + (i / 180) * 12
      const v = Math.max(-3.5, Math.min(3.5, pDef.fn(z)))
      if (i === 0) ctx.moveTo(sx(z), sy(v))
      else ctx.lineTo(sx(z), sy(v))
    }
    ctx.stroke()

    ctx.strokeStyle = ACCENT
    ctx.lineWidth = 2
    ctx.setLineDash([5, 4])
    ctx.beginPath()
    for (let i = 0; i <= 180; i++) {
      const z = -6 + (i / 180) * 12
      const d = Math.max(-3.5, Math.min(3.5, pDef.dfn(z)))
      if (i === 0) ctx.moveTo(sx(z), sy(d))
      else ctx.lineTo(sx(z), sy(d))
    }
    ctx.stroke()
    ctx.restore()

    // Probe line & dots
    const px = sx(probeZ)
    const fy = pDef.fn(probeZ)
    const dy = pDef.dfn(probeZ)
    ctx.save()
    ctx.strokeStyle = 'rgba(29,40,54,0.3)'
    ctx.beginPath(); ctx.moveTo(px, pad); ctx.lineTo(px, H - pad); ctx.stroke()
    ctx.fillStyle = pDef.color
    ctx.beginPath(); ctx.arc(px, sy(Math.max(-3.2, Math.min(3.2, fy))), 5.5, 0, Math.PI * 2); ctx.fill()
    ctx.fillStyle = ACCENT
    ctx.beginPath(); ctx.arc(px, sy(Math.max(-3.2, Math.min(3.2, dy))), 4.5, 0, Math.PI * 2); ctx.fill()
    ctx.restore()
  }, [tab, primaryAct, compareActs, probeZ])

  // Draw Loss + Tangent canvas
  useEffect(() => {
    if (tab !== 'act') return
    const c = lossCanvasRef.current
    if (!c) return
    const W = 440
    const H = 250
    c.width = W
    c.height = H
    const ctx = c.getContext('2d')!
    ctx.fillStyle = '#f7f4ee'
    ctx.fillRect(0, 0, W, H)

    const pad = 28
    const sx = (p: number) => pad + p * (W - 2 * pad)
    const sy = (l: number) => H - pad - (Math.min(4.2, l) / 4.2) * (H - 2 * pad)

    ctx.strokeStyle = LINE
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(pad, sy(0)); ctx.lineTo(W - pad, sy(0))
    ctx.moveTo(sx(targetY), pad); ctx.lineTo(sx(targetY), H - pad)
    ctx.stroke()

    ctx.fillStyle = INK_3
    ctx.font = '10px "JetBrains Mono", monospace'
    ctx.fillText('p̂=0', pad, sy(0) + 14)
    ctx.fillText('p̂=1', W - pad - 24, sy(0) + 14)
    ctx.fillText(`target=${targetY}`, sx(targetY) + (targetY === 1 ? -54 : 5), pad + 10)

    const def = LOSS_DEFS[lossId]
    ctx.save()
    ctx.strokeStyle = def.color
    ctx.lineWidth = 2.6
    ctx.beginPath()
    for (let i = 1; i < 100; i++) {
      const p = i / 100
      const l = def.fn(p, targetY)
      if (i === 1) ctx.moveTo(sx(p), sy(l))
      else ctx.lineTo(sx(p), sy(l))
    }
    ctx.stroke()

    // Tangent line at probeP
    const lp = def.fn(probeP, targetY)
    const slope = def.dfn(probeP, targetY)
    ctx.strokeStyle = INK
    ctx.lineWidth = 1.8
    ctx.setLineDash([5, 4])
    ctx.beginPath()
    const p1 = Math.max(0.01, probeP - 0.22)
    const p2 = Math.min(0.99, probeP + 0.22)
    ctx.moveTo(sx(p1), sy(Math.max(0, Math.min(4.2, lp + slope * (p1 - probeP)))))
    ctx.lineTo(sx(p2), sy(Math.max(0, Math.min(4.2, lp + slope * (p2 - probeP)))))
    ctx.stroke()
    ctx.setLineDash([])

    ctx.fillStyle = def.color
    ctx.beginPath(); ctx.arc(sx(probeP), sy(lp), 6, 0, Math.PI * 2); ctx.fill()
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke()
    ctx.restore()
  }, [tab, lossId, targetY, probeP])

  // Compute 10×10 conv feature map + 5×5 max pool
  const convData = useMemo(() => {
    const raw: number[][] = []
    let maxAbs = 0.001
    for (let r = 0; r < 10; r++) {
      const row: number[] = []
      for (let c = 0; c < 10; c++) {
        let sum = 0
        for (let u = 0; u < 3; u++) {
          for (let v = 0; v < 3; v++) sum += image[r + u][c + v] * kernel[u][v]
        }
        const val = applyRelu ? Math.max(0, sum) : sum
        row.push(val)
        maxAbs = Math.max(maxAbs, Math.abs(val))
      }
      raw.push(row)
    }
    const pool: number[][] = []
    for (let r = 0; r < 5; r++) {
      const prow: number[] = []
      for (let c = 0; c < 5; c++) {
        prow.push(Math.max(raw[r * 2][c * 2], raw[r * 2][c * 2 + 1], raw[r * 2 + 1][c * 2], raw[r * 2 + 1][c * 2 + 1]))
      }
      pool.push(prow)
    }
    return { map: raw, pool, maxAbs }
  }, [image, kernel, applyRelu])

  const patchVals: number[] = []
  const kerVals: number[] = []
  for (let u = 0; u < 3; u++) {
    for (let v = 0; v < 3; v++) {
      patchVals.push(image[winPos.r + u][winPos.c + v])
      kerVals.push(kernel[u][v])
    }
  }
  const activeDotRaw = patchVals.reduce((s, p, i) => s + p * kerVals[i], 0)
  const activeDotOut = applyRelu ? Math.max(0, activeDotRaw) : activeDotRaw

  const pDef = ACT_DEFS[primaryAct]
  const fVal = pDef.fn(probeZ)
  const dfVal = pDef.dfn(probeZ)
  const lDef = LOSS_DEFS[lossId]
  const lVal = lDef.fn(probeP, targetY)
  const dlVal = lDef.dfn(probeP, targetY)

  const actTokens: FormulaToken[] = [
    { id: 'f', tex: 'f(z)', label: pDef.label, meaning: pDef.note, value: fVal.toFixed(3), tone: 'b' },
    { id: 'eq', tex: '=', interactive: false },
    { id: 'expr', tex: pDef.tex, label: 'Formula', meaning: `Evaluated at probe z = ${probeZ.toFixed(2)}.`, value: `z=${probeZ.toFixed(2)}`, tone: 'a' },
    { id: 'sep', tex: '\\quad', interactive: false },
    { id: 'df', tex: "f'(z)", label: 'Local slope (derivative)', meaning: 'This exact number multiplies the gradient during backpropagation.', value: dfVal.toFixed(3), tone: 'c' },
  ]

  const lossTokens: FormulaToken[] = [
    { id: 'l', tex: 'L', label: lDef.label, meaning: lDef.note, value: lVal.toFixed(3), tone: 'a' },
    { id: 'eq', tex: '=', interactive: false },
    { id: 'expr', tex: lDef.tex, label: 'Loss formula', meaning: `Target y = ${targetY}, prediction p̂ = ${probeP.toFixed(2)}.`, value: `p̂=${probeP.toFixed(2)}`, tone: 'b' },
    { id: 'sep', tex: '\\quad', interactive: false },
    { id: 'dl', tex: '\\frac{dL}{d\\hat{p}}', label: 'Tangent slope', meaning: 'Direction and steepness pulling p̂ toward y.', value: dlVal.toFixed(2), tone: 'd' },
  ]

  const convTokens: FormulaToken[] = [
    { id: 'out', tex: 'O_{i,j}', label: 'Feature map cell', meaning: 'Output at the highlighted cell (row, col).', value: `${activeDotOut.toFixed(2)}`, tone: 'b' },
    { id: 'eq', tex: '=', interactive: false },
    { id: 'sum', tex: '\\sum_{u=0}^{2}\\sum_{v=0}^{2}', label: '3×3 sum', meaning: 'Adds all 9 element-wise products inside the sliding window.', tone: 'ink' },
    { id: 'img', tex: 'I_{i+u,\\,j+v}', label: 'Input pixel patch', meaning: `Top-left corner currently at (${winPos.r}, ${winPos.c}).`, tone: 'c' },
    { id: 'ker', tex: 'K_{u,v}', label: 'Kernel weight', meaning: 'Learned filter weight detecting edges, corners, or textures.', tone: 'a' },
  ]

  const handleDragZ = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const frac = (e.clientX - rect.left - 28 * (rect.width / 440)) / (rect.width - 56 * (rect.width / 440))
    setProbeZ(Math.max(-6, Math.min(6, frac * 12 - 6)))
  }

  const handleDragP = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const frac = (e.clientX - rect.left - 28 * (rect.width / 440)) / (rect.width - 56 * (rect.width / 440))
    setProbeP(Math.max(0.02, Math.min(0.98, frac)))
  }

  const isVanishing = (primaryAct === 'sigmoid' || primaryAct === 'tanh') && Math.abs(dfVal) < 0.05
  const isDeadRelu = primaryAct === 'relu' && probeZ < 0

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Playground · Building Blocks</div>
        <h1>Activations, Losses & Conv Filters</h1>
        <p className="lede">
          Understand the three most important micro-mechanics in deep learning: why activation slopes vanish, why loss curves
          shape learning speed, and how a tiny 3×3 CNN kernel finds edges in images.
        </p>
      </header>

      <div className="ac-tabs">
        <Segmented
          id="ac-tab"
          value={tab}
          onChange={(t) => {
            setTab(t)
            if (t === 'conv') setUsedConv(true)
          }}
          options={[
            { value: 'act', label: 'Activations & Losses' },
            { value: 'conv', label: '2-D Convolution Kernel Lab' },
          ]}
        />
      </div>

      {tab === 'act' ? (
        <div className="ac-grid">
          <Panel title="Activation f(z) (solid) & Derivative f′(z) (dashed)">
            <div className="ac-chips">
              {(Object.keys(ACT_DEFS) as ActId[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  id={`ac-act-${id}`}
                  className={`ac-chip ${primaryAct === id ? 'on' : ''}`}
                  onClick={() => setPrimaryAct(id)}
                >
                  {ACT_DEFS[id].label}
                </button>
              ))}
            </div>
            <canvas
              ref={actCanvasRef}
              className="ac-canvas"
              onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); handleDragZ(e) }}
              onPointerMove={(e) => { if (e.buttons === 1) handleDragZ(e) }}
            />
            <div style={{ marginTop: 10 }}>
              <Slider id="ac-z" label="Probe input z" value={probeZ} min={-6} max={6} step={0.1} onChange={setProbeZ} format={(v) => v.toFixed(1)} />
            </div>
            <div className="ac-chips" style={{ marginTop: 8 }}>
              <span className="muted" style={{ fontSize: '0.74rem', marginRight: 4, alignSelf: 'center' }}>Overlay:</span>
              {(['relu', 'sigmoid', 'tanh', 'gelu'] as ActId[]).map((id) => {
                const on = compareActs.includes(id)
                return (
                  <button
                    key={id}
                    type="button"
                    className={`ac-chip ${on ? 'on' : ''}`}
                    onClick={() => setCompareActs((c) => (on ? c.filter((x) => x !== id) : [...c, id]))}
                  >
                    {ACT_DEFS[id].label}
                  </button>
                )
              })}
            </div>
            {isVanishing && (
              <div className="ac-alert">
                <strong>Vanishing gradient alert!</strong> At <code>z = {probeZ.toFixed(1)}</code>,{' '}
                <code>f′(z) = {dfVal.toFixed(4)}</code>. Multiplying tiny slopes like this across layers freezes learning.
              </div>
            )}
            {isDeadRelu && (
              <div className="ac-alert">
                <strong>Dead ReLU zone!</strong> Because <code>z &lt; 0</code>, both output and derivative are{' '}
                <code>0</code> — try <em>LeakyReLU</em> or <em>GELU</em> to keep gradients alive.
              </div>
            )}
            <div style={{ marginTop: 12 }}>
              <InteractiveFormula
                title={`${pDef.label} & derivative`}
                tokens={actTokens}
                substitutedTex={`f(${probeZ.toFixed(1)}) = ${fVal.toFixed(3)}, \\qquad f'(${probeZ.toFixed(1)}) = ${dfVal.toFixed(3)}`}
                defaultShowLive
              />
            </div>
          </Panel>

          <Panel title="Loss Function & Gradient Tangent Slope">
            <div className="ac-chips">
              {(Object.keys(LOSS_DEFS) as LossId[]).map((id) => (
                <button
                  key={id}
                  type="button"
                  id={`ac-loss-${id}`}
                  className={`ac-chip ${lossId === id ? 'on' : ''}`}
                  onClick={() => setLossId(id)}
                >
                  {LOSS_DEFS[id].label}
                </button>
              ))}
            </div>
            <canvas
              ref={lossCanvasRef}
              className="ac-canvas"
              onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); handleDragP(e) }}
              onPointerMove={(e) => { if (e.buttons === 1) handleDragP(e) }}
            />
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 120px', gap: 12, marginTop: 10, alignItems: 'end' }}>
              <Slider id="ac-p" label="Prediction p̂" value={probeP} min={0.02} max={0.98} step={0.02} onChange={setProbeP} format={(v) => v.toFixed(2)} />
              <Segmented
                id="ac-target"
                label="Target y"
                value={targetY}
                options={[{ value: 0, label: '0' }, { value: 1, label: '1' }]}
                onChange={setTargetY}
              />
            </div>
            <div style={{ marginTop: 12 }}>
              <InteractiveFormula
                title={`${lDef.label} at p̂ = ${probeP.toFixed(2)}`}
                tokens={lossTokens}
                substitutedTex={`L(${probeP.toFixed(2)},\\,${targetY}) = ${lVal.toFixed(3)}, \\qquad \\frac{dL}{d\\hat{p}} = ${dlVal.toFixed(2)}`}
                defaultShowLive
              />
            </div>
            <Callout>
              <span>
                <strong>Try it:</strong> keep Target <code>y = 1</code> and drag <code>p̂</code> down to <code>0.06</code>.
                Compare the tangent slope on <em>Cross-Entropy</em> (huge rescue push!) vs <em>MSE</em> (gentle slope).
              </span>
            </Callout>
          </Panel>
        </div>
      ) : (
        <Panel
          title="3×3 Convolution Pipeline (12×12 → 10×10 → 5×5)"
          actions={
            <>
              <button type="button" className="btn btn-sm btn-primary" id="ac-conv-play" onClick={() => { setUsedConv(true); setPlayingConv((p) => !p) }}>
                {playingConv ? <PauseIcon size={13} /> : <PlayIcon size={13} />} {playingConv ? 'Pause' : 'Slide window'}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                id="ac-conv-step"
                onClick={() => {
                  setUsedConv(true)
                  setPlayingConv(false)
                  setWinPos((p) => (p.c + 1 < 10 ? { r: p.r, c: p.c + 1 } : { r: (p.r + 1) % 10, c: 0 }))
                }}
              >
                <StepIcon size={13} /> Step
              </button>
            </>
          }
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'flex-end', marginBottom: 16 }}>
            <div style={{ minWidth: 160 }}>
              <Select
                id="ac-img-preset"
                label="Input drawing"
                value={imgPreset}
                options={[
                  { value: 'seven', label: 'Digit 7' },
                  { value: 'zero', label: 'Digit 0' },
                  { value: 'cross', label: 'Cross (+)' },
                  { value: 'diag', label: 'Diagonal' },
                  { value: 'square', label: 'Filled square' },
                ]}
                onChange={(id) => { setImgPreset(id); setImage(makePresetImage(id)); setUsedConv(true) }}
              />
            </div>
            <div style={{ minWidth: 170 }}>
              <Select
                id="ac-ker-preset"
                label="Kernel preset"
                value={kernelPreset}
                options={Object.entries(KERNEL_PRESETS).map(([k, v]) => ({ value: k, label: v.label }))}
                onChange={(id) => { setKernelPreset(id); setKernel(KERNEL_PRESETS[id].k.map((r) => [...r])); setUsedConv(true) }}
              />
            </div>
            <Toggle id="ac-conv-relu" label="Apply ReLU before pooling" checked={applyRelu} onChange={setApplyRelu} />
          </div>

          <div className="conv-pipeline">
            <div className="conv-stage">
              <span className="conv-stage-title">12×12 Input (drag to paint)</span>
              <div
                className="conv-input-grid"
                onPointerUp={() => { paintValRef.current = null }}
                onPointerLeave={() => { paintValRef.current = null }}
              >
                {image.map((row, r) =>
                  row.map((val, c) => {
                    const inWin = r >= winPos.r && r < winPos.r + 3 && c >= winPos.c && c < winPos.c + 3
                    return (
                      <button
                        key={`${r}-${c}`}
                        type="button"
                        aria-label={`pixel ${r},${c}`}
                        className={`conv-px ${inWin ? 'in-win' : ''}`}
                        style={{ background: val ? '#1d2836' : '#fbfaf6' }}
                        onPointerDown={() => {
                          const next = val ? 0 : 1
                          paintValRef.current = next
                          setUsedConv(true)
                          setImage((img) => img.map((rw, ri) => (ri === r ? rw.map((v, ci) => (ci === c ? next : v)) : rw)))
                        }}
                        onPointerEnter={() => {
                          const pv = paintValRef.current
                          if (pv === null) return
                          setImage((img) => img.map((rw, ri) => (ri === r ? rw.map((v, ci) => (ci === c ? pv : v)) : rw)))
                        }}
                      />
                    )
                  }),
                )}
              </div>
            </div>

            <div className="conv-stage">
              <span className="conv-stage-title">3×3 Kernel (editable)</span>
              <div className="conv-kernel-grid">
                {kernel.map((row, r) =>
                  row.map((val, c) => (
                    <input
                      key={`${r}-${c}`}
                      type="number"
                      step={0.5}
                      min={-5}
                      max={5}
                      value={val}
                      className="conv-k-input"
                      style={{ background: rgba(divergingColor(val / 2, 0.35), 1) }}
                      onChange={(e) => {
                        const num = Number(e.target.value)
                        if (!Number.isFinite(num)) return
                        setUsedConv(true)
                        setKernel((kk) => kk.map((rw, ri) => (ri === r ? rw.map((v, ci) => (ci === c ? num : v)) : rw)))
                      }}
                    />
                  )),
                )}
              </div>
              <span className="muted" style={{ fontSize: '0.76rem', textAlign: 'center', maxWidth: 200 }}>
                Blue = positive weight, orange = negative. Try editing cells!
              </span>
            </div>

            <div className="conv-stage">
              <span className="conv-stage-title">10×10 Feature Map (click cell)</span>
              <div className="conv-out-grid">
                {convData.map.map((row, r) =>
                  row.map((val, c) => {
                    const rgb = divergingColor(val / convData.maxAbs, 0.85)
                    const selected = winPos.r === r && winPos.c === c
                    return (
                      <button
                        key={`${r}-${c}`}
                        type="button"
                        aria-label={`feature ${r},${c}: ${val.toFixed(1)}`}
                        className={`conv-out-cell ${selected ? 'selected' : ''}`}
                        style={{ background: rgba(rgb, 1) }}
                        onClick={() => { setPlayingConv(false); setWinPos({ r, c }); setUsedConv(true) }}
                      />
                    )
                  }),
                )}
              </div>
            </div>

            <div className="conv-stage">
              <span className="conv-stage-title">5×5 MaxPool (2×2)</span>
              <div className="conv-pool-grid">
                {convData.pool.map((row, r) =>
                  row.map((val, c) => {
                    const rgb = divergingColor(val / convData.maxAbs, 0.72)
                    return (
                      <div key={`${r}-${c}`} className="conv-pool-cell" style={{ background: rgba(rgb, 1) }}>
                        {val.toFixed(1)}
                      </div>
                    )
                  }),
                )}
              </div>
            </div>
          </div>

          <div className="conv-dot-box">
            <div>
              <div className="conv-stage-title" style={{ textAlign: 'center', marginBottom: 4 }}>Patch ({winPos.r},{winPos.c})</div>
              <div className="conv-mini-3">
                {patchVals.map((p, i) => <span key={i}>{p}</span>)}
              </div>
            </div>
            <strong style={{ fontSize: '1.2rem', color: 'var(--ink-3)' }}>⊗</strong>
            <div>
              <div className="conv-stage-title" style={{ textAlign: 'center', marginBottom: 4 }}>Kernel</div>
              <div className="conv-mini-3">
                {kerVals.map((k, i) => <span key={i}>{k.toFixed(1)}</span>)}
              </div>
            </div>
            <strong style={{ fontSize: '1.2rem', color: 'var(--ink-3)' }}>=</strong>
            <div className="stat" style={{ minWidth: 92, textAlign: 'center' }}>
              <div className="stat-label">{applyRelu ? 'ReLU out' : 'Output'}</div>
              <div className="stat-value">{activeDotOut.toFixed(2)}</div>
            </div>
            <div className="conv-sum-text">
              {patchVals.map((p, i) => `(${p}·${kerVals[i].toFixed(1)})`).join(' + ')} = {activeDotRaw.toFixed(2)}
              {applyRelu ? ` → max(0, ${activeDotRaw.toFixed(2)}) = ${activeDotOut.toFixed(2)}` : ''}
            </div>
          </div>

          <div style={{ marginTop: 14 }}>
            <InteractiveFormula
              title="2-D Convolution at highlighted window"
              tokens={convTokens}
              substitutedTex={`O_{${winPos.r},${winPos.c}} = ${activeDotRaw.toFixed(2)}${applyRelu ? ` \\xrightarrow{\\text{ReLU}} ${activeDotOut.toFixed(2)}` : ''}`}
              defaultShowLive
            />
          </div>
        </Panel>
      )}

      <MasteryCard
        path="/playground/activations-conv"
        missionTitle="Explore vanishing slopes & filters"
        missionGoal="Drag Sigmoid’s probe to |z| ≥ 4 to trigger the vanishing gradient alert, AND explore the 2-D Convolution Kernel Lab tab."
        missionDone={visitedVanishing && usedConv}
        missionStatus={`Vanishing Sigmoid: ${visitedVanishing ? '✓' : 'pending'} · Conv Lab: ${usedConv ? '✓' : 'pending'}`}
      />
      <LessonNav currentPath="/playground/activations-conv" />
    </article>
  )
}
