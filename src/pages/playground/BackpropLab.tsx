import { useEffect, useMemo, useState } from 'react'
import { InteractiveFormula, type FormulaToken } from '../../components/InteractiveFormula'
import { MasteryCard, LessonNav } from '../../components/MasteryCard'
import { MiniChart } from '../../components/MiniChart'
import { Callout, Panel, Select, Slider, Stat } from '../../components/ui'
import { ArrowRightIcon, PauseIcon, PlayIcon, ResetIcon } from '../../components/icons'
import { CLASS_HEX, INK, INK_2, INK_3 } from '../../lib/colors'
import {
  MICRO_PRESETS,
  evaluateMicro,
  stepMicro,
  type MicroActivation,
  type MicroParams,
  type MicroState,
} from '../../lib/nn/micrograph'
import './BackpropLab.css'

type Phase = 'all' | 'forward' | 'backward' | 'updated'
type Selection =
  | 'h1'
  | 'h2'
  | 'yhat'
  | 'loss'
  | 'w11'
  | 'w12'
  | 'w21'
  | 'w22'
  | 'v1'
  | 'v2'

const fmt = (v: number) => (Math.abs(v) < 0.005 && v !== 0 ? v.toExponential(1) : v.toFixed(3))
const f2 = (v: number) => v.toFixed(2)

function buildSelectionFormulas(sel: Selection, st: MicroState): { fwdTitle: string; fwd: FormulaToken[]; fwdSub: string; bwdTitle: string; bwd: FormulaToken[]; bwdSub: string } {
  const actName = st.act === 'relu' ? '\\text{ReLU}' : st.act === 'sigmoid' ? '\\sigma' : '\\tanh'
  const dActTex =
    st.act === 'relu'
      ? '\\mathbb{1}[z > 0]'
      : st.act === 'sigmoid'
        ? '\\sigma(z)(1-\\sigma(z))'
        : '1 - h^2'

  if (sel === 'w11' || sel === 'w12') {
    const is1 = sel === 'w11'
    const wVal = is1 ? st.params.w11 : st.params.w12
    const xVal = is1 ? st.x1 : st.x2
    const gVal = is1 ? st.dw11 : st.dw12
    const wTex = is1 ? 'w_{11}' : 'w_{12}'
    const xTex = is1 ? 'x_1' : 'x_2'
    return {
      fwdTitle: `Forward contribution of ${is1 ? 'w₁₁' : 'w₁₂'}`,
      fwd: [
        { id: 'z1', tex: 'z_1', label: 'Pre-activation z₁', meaning: 'Weighted sum arriving at hidden neuron h₁ before activation.', value: fmt(st.z1), tone: 'b' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'w', tex: wTex, label: `Weight ${is1 ? 'w₁₁' : 'w₁₂'}`, meaning: 'Adjustable multiplier on this connection.', value: f2(wVal), tone: 'a' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'x', tex: xTex, label: `Input ${is1 ? 'x₁' : 'x₂'}`, meaning: 'Signal entering from the input layer.', value: f2(xVal), tone: 'c' },
        { id: 'rest', tex: '+ \\text{other}', label: 'Other terms', meaning: 'Contribution from the other input weight and bias b₁.', value: fmt(st.z1 - wVal * xVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z1)} = (${f2(wVal)})(${f2(xVal)}) + ${fmt(st.z1 - wVal * xVal)}`,
      bwdTitle: `Chain rule for ∂L / ∂${is1 ? 'w₁₁' : 'w₁₂'}`,
      bwd: [
        { id: 'g', tex: `\\frac{\\partial L}{\\partial ${wTex}}`, label: 'Weight gradient', meaning: 'How much loss changes if we nudge this weight up slightly.', value: fmt(gVal), tone: 'a' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'up', tex: '\\frac{\\partial L}{\\partial z_1}', label: 'Upstream gradient', meaning: 'Sensitivity of loss to h₁’s pre-activation z₁.', value: fmt(st.dZ1), tone: 'd' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'loc', tex: xTex, label: 'Local slope', meaning: `Since z₁ contains ${is1 ? 'w₁₁·x₁' : 'w₁₂·x₂'}, its derivative w.r.t. weight is simply ${is1 ? 'x₁' : 'x₂'}.`, value: f2(xVal), tone: 'c' },
      ],
      bwdSub: `${fmt(gVal)} = (${fmt(st.dZ1)}) \\times (${f2(xVal)})`,
    }
  }

  if (sel === 'w21' || sel === 'w22') {
    const is1 = sel === 'w21'
    const wVal = is1 ? st.params.w21 : st.params.w22
    const xVal = is1 ? st.x1 : st.x2
    const gVal = is1 ? st.dw21 : st.dw22
    const wTex = is1 ? 'w_{21}' : 'w_{22}'
    const xTex = is1 ? 'x_1' : 'x_2'
    return {
      fwdTitle: `Forward contribution of ${is1 ? 'w₂₁' : 'w₂₂'}`,
      fwd: [
        { id: 'z2', tex: 'z_2', label: 'Pre-activation z₂', meaning: 'Weighted sum arriving at hidden neuron h₂ before activation.', value: fmt(st.z2), tone: 'b' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'w', tex: wTex, label: `Weight ${is1 ? 'w₂₁' : 'w₂₂'}`, meaning: 'Adjustable multiplier on this connection.', value: f2(wVal), tone: 'a' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'x', tex: xTex, label: `Input ${is1 ? 'x₁' : 'x₂'}`, meaning: 'Signal entering from the input layer.', value: f2(xVal), tone: 'c' },
        { id: 'rest', tex: '+ \\text{other}', label: 'Other terms', meaning: 'Contribution from the other input weight and bias b₂.', value: fmt(st.z2 - wVal * xVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z2)} = (${f2(wVal)})(${f2(xVal)}) + ${fmt(st.z2 - wVal * xVal)}`,
      bwdTitle: `Chain rule for ∂L / ∂${is1 ? 'w₂₁' : 'w₂₂'}`,
      bwd: [
        { id: 'g', tex: `\\frac{\\partial L}{\\partial ${wTex}}`, label: 'Weight gradient', meaning: 'How much loss changes if we nudge this weight up slightly.', value: fmt(gVal), tone: 'a' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'up', tex: '\\frac{\\partial L}{\\partial z_2}', label: 'Upstream gradient', meaning: 'Sensitivity of loss to h₂’s pre-activation z₂.', value: fmt(st.dZ2), tone: 'd' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'loc', tex: xTex, label: 'Local slope', meaning: `Derivative of z₂ w.r.t. ${is1 ? 'w₂₁' : 'w₂₂'} is simply ${is1 ? 'x₁' : 'x₂'}.`, value: f2(xVal), tone: 'c' },
      ],
      bwdSub: `${fmt(gVal)} = (${fmt(st.dZ2)}) \\times (${f2(xVal)})`,
    }
  }

  if (sel === 'v1' || sel === 'v2') {
    const is1 = sel === 'v1'
    const vVal = is1 ? st.params.v1 : st.params.v2
    const hVal = is1 ? st.h1 : st.h2
    const gVal = is1 ? st.dv1 : st.dv2
    const vTex = is1 ? 'v_1' : 'v_2'
    const hTex = is1 ? 'h_1' : 'h_2'
    return {
      fwdTitle: `Forward contribution of ${is1 ? 'v₁' : 'v₂'}`,
      fwd: [
        { id: 'z3', tex: 'z_3', label: 'Output logit z₃', meaning: 'Score before the final sigmoid squashes it to (0, 1).', value: fmt(st.z3), tone: 'b' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'v', tex: vTex, label: `Output weight ${is1 ? 'v₁' : 'v₂'}`, meaning: 'How strongly this hidden neuron votes on the output.', value: f2(vVal), tone: 'a' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'h', tex: hTex, label: `Hidden output ${is1 ? 'h₁' : 'h₂'}`, meaning: 'Activated output of the hidden neuron.', value: fmt(hVal), tone: 'c' },
        { id: 'rest', tex: '+ \\text{other}', label: 'Other terms', meaning: 'Other hidden term plus output bias b₃.', value: fmt(st.z3 - vVal * hVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z3)} = (${f2(vVal)})(${fmt(hVal)}) + ${fmt(st.z3 - vVal * hVal)}`,
      bwdTitle: `Chain rule for ∂L / ∂${is1 ? 'v₁' : 'v₂'}`,
      bwd: [
        { id: 'g', tex: `\\frac{\\partial L}{\\partial ${vTex}}`, label: 'Weight gradient', meaning: 'Direct gradient telling v how to move to reduce loss.', value: fmt(gVal), tone: 'a' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'up', tex: '\\frac{\\partial L}{\\partial z_3}', label: 'Upstream gradient', meaning: 'Error signal arriving at output logit z₃.', value: fmt(st.dZ3), tone: 'd' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'loc', tex: hTex, label: 'Hidden activation', meaning: 'If a hidden neuron outputs 0, its outgoing weight gets 0 gradient.', value: fmt(hVal), tone: 'c' },
      ],
      bwdSub: `${fmt(gVal)} = (${fmt(st.dZ3)}) \\times (${fmt(hVal)})`,
    }
  }

  if (sel === 'h1' || sel === 'h2') {
    const is1 = sel === 'h1'
    const zVal = is1 ? st.z1 : st.z2
    const hVal = is1 ? st.h1 : st.h2
    const dH = is1 ? st.dH1 : st.dH2
    const dAct = is1 ? st.dAct1 : st.dAct2
    const dZ = is1 ? st.dZ1 : st.dZ2
    const vVal = is1 ? st.params.v1 : st.params.v2
    const wA = is1 ? st.params.w11 : st.params.w21
    const wB = is1 ? st.params.w12 : st.params.w22
    const bVal = is1 ? st.params.b1 : st.params.b2
    const idx = is1 ? '1' : '2'
    return {
      fwdTitle: `Hidden neuron h${is1 ? '₁' : '₂'} forward pass`,
      fwd: [
        { id: 'h', tex: `h_${idx}`, label: `Neuron output h${is1 ? '₁' : '₂'}`, meaning: 'Activated signal sent to the output layer.', value: fmt(hVal), tone: 'b' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'act', tex: `${actName}(z_${idx})`, label: 'Activation function', meaning: `Applied to pre-activation z${is1 ? '₁' : '₂'} = ${f2(wA)}·${f2(st.x1)} + ${f2(wB)}·${f2(st.x2)} + ${f2(bVal)} = ${fmt(zVal)}.`, value: `z=${fmt(zVal)}`, tone: 'c' },
      ],
      fwdSub: `h_${idx} = ${actName}(${fmt(zVal)}) = ${fmt(hVal)}`,
      bwdTitle: `Chain rule through h${is1 ? '₁' : '₂'}`,
      bwd: [
        { id: 'dz', tex: `\\frac{\\partial L}{\\partial z_${idx}}`, label: `Gradient at z${is1 ? '₁' : '₂'}`, meaning: 'Error signal that flows onward into this neuron’s input weights.', value: fmt(dZ), tone: 'a' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'dh', tex: `\\frac{\\partial L}{\\partial h_${idx}}`, label: 'Upstream from output', meaning: `Equal to (∂L/∂z₃)·v${is1 ? '₁' : '₂'} = (${fmt(st.dZ3)})·(${f2(vVal)}).`, value: fmt(dH), tone: 'd' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'da', tex: dActTex, label: 'Activation derivative', meaning: 'If this local slope is near 0 (saturated sigmoid or dead ReLU), gradients vanish!', value: fmt(dAct), tone: 'c' },
      ],
      bwdSub: `${fmt(dZ)} = (${fmt(dH)}) \\times (${fmt(dAct)})`,
    }
  }

  if (sel === 'yhat') {
    return {
      fwdTitle: 'Output neuron ŷ forward pass',
      fwd: [
        { id: 'y', tex: '\\hat{y}', label: 'Prediction ŷ', meaning: 'Final probability-like output in (0, 1).', value: fmt(st.yhat), tone: 'b' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'sig', tex: '\\sigma(z_3)', label: 'Sigmoid of logit z₃', meaning: `z₃ = v₁·h₁ + v₂·h₂ + b₃ = ${fmt(st.z3)}.`, value: fmt(st.z3), tone: 'c' },
      ],
      fwdSub: `\\hat{y} = \\sigma(${fmt(st.z3)}) = ${fmt(st.yhat)}`,
      bwdTitle: 'Chain rule through output sigmoid',
      bwd: [
        { id: 'dz3', tex: '\\frac{\\partial L}{\\partial z_3}', label: 'Gradient at z₃', meaning: 'Error signal entering the output layer.', value: fmt(st.dZ3), tone: 'a' },
        { id: 'eq', tex: '=', interactive: false },
        { id: 'dy', tex: '(\\hat{y} - y)', label: 'Loss derivative ∂L/∂ŷ', meaning: 'Prediction minus target: positive means prediction is too high.', value: fmt(st.dYhat), tone: 'd' },
        { id: 'mul', tex: '\\cdot', interactive: false },
        { id: 'ds', tex: '\\hat{y}(1-\\hat{y})', label: 'Sigmoid derivative σ′(z₃)', meaning: 'Peaks at 0.25 when ŷ = 0.5; shrinks toward 0 near 0 or 1.', value: fmt(st.dSig3), tone: 'c' },
      ],
      bwdSub: `${fmt(st.dZ3)} = (${fmt(st.dYhat)}) \\times (${fmt(st.dSig3)})`,
    }
  }

  // loss
  return {
    fwdTitle: 'Squared error loss',
    fwd: [
      { id: 'l', tex: 'L', label: 'Loss L', meaning: 'Single scalar score measuring how wrong the network is (lower is better).', value: st.loss.toFixed(4), tone: 'a' },
      { id: 'eq', tex: '=', interactive: false },
      { id: 'half', tex: '\\tfrac{1}{2}', label: 'Factor of ½', meaning: 'Cancels the 2 when differentiating the square.', tone: 'ink' },
      { id: 'err', tex: '(\\hat{y} - y)^2', label: 'Squared error', meaning: `Difference between prediction ${fmt(st.yhat)} and target ${f2(st.target)}, squared.`, value: fmt((st.yhat - st.target) ** 2), tone: 'b' },
    ],
    fwdSub: `${st.loss.toFixed(4)} = \\tfrac{1}{2}(${fmt(st.yhat)} - ${f2(st.target)})^2`,
    bwdTitle: 'Start of backpropagation',
    bwd: [
      { id: 'dy', tex: '\\frac{\\partial L}{\\partial \\hat{y}}', label: 'Gradient at ŷ', meaning: 'Every gradient flows backward from here.', value: fmt(st.dYhat), tone: 'a' },
      { id: 'eq', tex: '=', interactive: false },
      { id: 'yhat', tex: '\\hat{y}', label: 'Prediction', meaning: 'Current network output.', value: fmt(st.yhat), tone: 'b' },
      { id: 'minus', tex: '-', interactive: false },
      { id: 'tgt', tex: 'y', label: 'Target', meaning: 'Ground-truth label we want to match.', value: f2(st.target), tone: 'c' },
    ],
    bwdSub: `${fmt(st.dYhat)} = ${fmt(st.yhat)} - ${f2(st.target)}`,
  }
}

export default function BackpropLab() {
  const [presetId, setPresetId] = useState('default')
  const [act, setAct] = useState<MicroActivation>(MICRO_PRESETS[0].act)
  const [x1, setX1] = useState(MICRO_PRESETS[0].x1)
  const [x2, setX2] = useState(MICRO_PRESETS[0].x2)
  const [target, setTarget] = useState(MICRO_PRESETS[0].target)
  const [params, setParams] = useState<MicroParams>(MICRO_PRESETS[0].params)
  const [lr, setLr] = useState(0.8)
  const [phase, setPhase] = useState<Phase>('all')
  const [selected, setSelected] = useState<Selection>('w11')
  const [stepCount, setStepCount] = useState(0)
  const [lossHist, setLossHist] = useState<number[]>(() => [
    evaluateMicro(MICRO_PRESETS[0].x1, MICRO_PRESETS[0].x2, MICRO_PRESETS[0].target, MICRO_PRESETS[0].params, MICRO_PRESETS[0].act).loss,
  ])
  const [playing, setPlaying] = useState(false)

  const st = useMemo(() => evaluateMicro(x1, x2, target, params, act), [x1, x2, target, params, act])

  const loadPreset = (id: string) => {
    const p = MICRO_PRESETS.find((m) => m.id === id)
    if (!p) return
    setPlaying(false)
    setPresetId(id)
    setAct(p.act)
    setX1(p.x1)
    setX2(p.x2)
    setTarget(p.target)
    setParams({ ...p.params })
    setStepCount(0)
    setPhase('all')
    setLossHist([evaluateMicro(p.x1, p.x2, p.target, p.params, p.act).loss])
  }

  const doUpdate = () => {
    const nextParams = stepMicro(st, lr)
    const nextState = evaluateMicro(x1, x2, target, nextParams, act)
    setParams(nextParams)
    setStepCount((n) => n + 1)
    setPhase('updated')
    setLossHist((h) => [...h.slice(-199), nextState.loss])
  }

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      setParams((cur) => {
        const curSt = evaluateMicro(x1, x2, target, cur, act)
        const nextP = stepMicro(curSt, lr)
        const nextSt = evaluateMicro(x1, x2, target, nextP, act)
        setLossHist((h) => [...h.slice(-199), nextSt.loss])
        setStepCount((n) => n + 1)
        if (nextSt.loss < 0.002) setPlaying(false)
        return nextP
      })
    }, 90)
    return () => window.clearInterval(timer)
  }, [playing, x1, x2, target, act, lr])

  const formulas = useMemo(() => buildSelectionFormulas(selected, st), [selected, st])

  const showFwd = phase === 'forward' || phase === 'all' || phase === 'updated'
  const showBwd = phase === 'backward' || phase === 'all'

  const nodePos = {
    x1: { x: 86, y: 112 },
    x2: { x: 86, y: 248 },
    h1: { x: 318, y: 102 },
    h2: { x: 318, y: 258 },
    yhat: { x: 548, y: 180 },
    loss: { x: 756, y: 180 },
  }

  const edges: { id: Selection; x1: number; y1: number; x2: number; y2: number; w: number; g: number; lx: number; ly: number; label: string }[] = [
    { id: 'w11', x1: 138, y1: 112, x2: 262, y2: 102, w: params.w11, g: st.dw11, lx: 200, ly: 82, label: 'w₁₁' },
    { id: 'w12', x1: 138, y1: 248, x2: 262, y2: 118, w: params.w12, g: st.dw12, lx: 170, ly: 146, label: 'w₁₂' },
    { id: 'w21', x1: 138, y1: 118, x2: 262, y2: 242, w: params.w21, g: st.dw21, lx: 170, ly: 214, label: 'w₂₁' },
    { id: 'w22', x1: 138, y1: 248, x2: 262, y2: 258, w: params.w22, g: st.dw22, lx: 200, ly: 280, label: 'w₂₂' },
    { id: 'v1', x1: 374, y1: 102, x2: 492, y2: 168, w: params.v1, g: st.dv1, lx: 432, ly: 112, label: 'v₁' },
    { id: 'v2', x1: 374, y1: 258, x2: 492, y2: 192, w: params.v2, g: st.dv2, lx: 432, ly: 250, label: 'v₂' },
  ]

  const isDeadH1 = act === 'relu' && st.z1 <= 0
  const isDeadH2 = act === 'relu' && st.z2 <= 0

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Playground · Deep Learning Intuition</div>
        <h1>Backprop Microscope</h1>
        <p className="lede">
          Zoom into a tiny 2 → 2 → 1 neural network and inspect every single multiplication in the forward pass and every
          single chain-rule gradient flowing backward from the loss.
        </p>
      </header>

      <div className="bp-layout">
        <div>
          <Panel title="Interactive Computation Graph — click any node or weight">
            <div className="bp-phase-bar">
              <button type="button" className={`btn btn-sm ${phase === 'forward' ? 'btn-primary' : ''}`} id="bp-fwd" onClick={() => { setPlaying(false); setPhase('forward') }}>
                1. Forward
              </button>
              <ArrowRightIcon size={14} className="muted" />
              <button type="button" className={`btn btn-sm ${phase === 'backward' ? 'btn-primary' : ''}`} id="bp-bwd" onClick={() => { setPlaying(false); setPhase('backward') }}>
                2. Backward
              </button>
              <ArrowRightIcon size={14} className="muted" />
              <button type="button" className="btn btn-sm" id="bp-step" onClick={() => { setPlaying(false); doUpdate() }}>
                3. Update weights
              </button>
              <button type="button" className="btn btn-sm btn-primary" id="bp-play" style={{ marginLeft: 'auto' }} onClick={() => setPlaying((p) => !p)}>
                {playing ? <PauseIcon size={14} /> : <PlayIcon size={14} />} {playing ? 'Pause' : 'Auto-Train'}
              </button>
              <button type="button" className="btn btn-sm btn-ghost" id="bp-reset" onClick={() => loadPreset(presetId)}>
                <ResetIcon size={14} /> Reset
              </button>
            </div>

            <div className="bp-graph-wrap">
              <svg className="bp-svg" viewBox="0 0 850 340" role="img" aria-label="2-2-1 computation graph">
                {/* Edge lines pass */}
                {edges.map((e) => {
                  const isSel = selected === e.id
                  const strokeCol = showBwd && Math.abs(e.g) > 1e-4 ? CLASS_HEX[0] : CLASS_HEX[1]
                  const width = Math.max(1.6, Math.min(4.8, 1.4 + Math.abs(e.w) * 1.4))
                  return (
                    <g key={`ln-${e.id}`} className="bp-edge-hit" onClick={() => setSelected(e.id)}>
                      <line x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} stroke="transparent" strokeWidth={16} />
                      <line
                        x1={e.x1}
                        y1={e.y1}
                        x2={e.x2}
                        y2={e.y2}
                        stroke={isSel ? INK : strokeCol}
                        strokeWidth={isSel ? width + 1.2 : width}
                        strokeDasharray={showBwd ? '6 4' : undefined}
                        opacity={0.78}
                      />
                    </g>
                  )
                })}
                {/* Edge pills pass (always on top of crossing lines) */}
                {edges.map((e) => {
                  const isSel = selected === e.id
                  return (
                    <g key={`lb-${e.id}`} className="bp-edge-hit" onClick={() => setSelected(e.id)}>
                      <rect x={e.lx - 35} y={e.ly - 13} width={70} height={showBwd ? 28 : 18} rx={5} fill="#fffdf9" stroke={isSel ? INK : '#ddd6ca'} strokeWidth={isSel ? 1.8 : 1} />
                      <text x={e.lx} y={e.ly - 1} textAnchor="middle" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill={INK}>
                        {e.label}={e.w.toFixed(2)}
                      </text>
                      {showBwd && (
                        <text x={e.lx} y={e.ly + 11} textAnchor="middle" fontSize="8.8" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[0]}>
                          ∇{fmt(e.g)}
                        </text>
                      )}
                    </g>
                  )
                })}

                {/* Arrow yhat -> loss */}
                <line x1={604} y1={180} x2={698} y2={180} stroke={showBwd ? CLASS_HEX[0] : INK_3} strokeWidth={2.4} strokeDasharray={showBwd ? '6 4' : undefined} />

                {/* Inputs */}
                {(['x1', 'x2'] as const).map((k) => {
                  const p = nodePos[k]
                  const val = k === 'x1' ? st.x1 : st.x2
                  const grad = k === 'x1' ? st.dx1 : st.dx2
                  return (
                    <g key={k} className="bp-node" transform={`translate(${p.x}, ${p.y})`}>
                      <rect className="bp-box" x={-52} y={-28} width={104} height={56} rx={10} />
                      <text x={0} y={-10} textAnchor="middle" fontSize="11" fontWeight="600" fill={INK}>{k === 'x1' ? 'Input x₁' : 'Input x₂'}</text>
                      <text x={0} y={7} textAnchor="middle" fontSize="11" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[1]}>val {val.toFixed(2)}</text>
                      {showBwd && <text x={0} y={20} textAnchor="middle" fontSize="9" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[0]}>∇ {fmt(grad)}</text>}
                    </g>
                  )
                })}

                {/* Hidden neurons */}
                {(['h1', 'h2'] as const).map((k) => {
                  const p = nodePos[k]
                  const isSel = selected === k
                  const dead = k === 'h1' ? isDeadH1 : isDeadH2
                  const z = k === 'h1' ? st.z1 : st.z2
                  const h = k === 'h1' ? st.h1 : st.h2
                  const dZ = k === 'h1' ? st.dZ1 : st.dZ2
                  return (
                    <g key={k} className={`bp-node ${isSel ? 'selected' : ''} ${dead ? 'dead' : ''}`} transform={`translate(${p.x}, ${p.y})`} onClick={() => setSelected(k)}>
                      <rect className="bp-box" x={-56} y={-36} width={112} height={72} rx={10} />
                      <text x={0} y={-18} textAnchor="middle" fontSize="11" fontWeight="600" fill={INK}>
                        {k === 'h1' ? 'Hidden h₁' : 'Hidden h₂'} ({act})
                      </text>
                      <text x={0} y={-2} textAnchor="middle" fontSize="9.8" fontFamily="JetBrains Mono, monospace" fill={INK_2}>
                        z={z.toFixed(2)}
                      </text>
                      {showFwd && (
                        <text x={0} y={13} textAnchor="middle" fontSize="10.5" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[1]} fontWeight="600">
                          h={fmt(h)}
                        </text>
                      )}
                      {showBwd && (
                        <text x={0} y={28} textAnchor="middle" fontSize="9.3" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[0]}>
                          ∂L/∂z={fmt(dZ)}
                        </text>
                      )}
                    </g>
                  )
                })}

                {/* Output */}
                <g className={`bp-node ${selected === 'yhat' ? 'selected' : ''}`} transform={`translate(${nodePos.yhat.x}, ${nodePos.yhat.y})`} onClick={() => setSelected('yhat')}>
                  <rect className="bp-box" x={-56} y={-36} width={112} height={72} rx={10} />
                  <text x={0} y={-18} textAnchor="middle" fontSize="11" fontWeight="600" fill={INK}>Output ŷ (σ)</text>
                  <text x={0} y={-2} textAnchor="middle" fontSize="9.8" fontFamily="JetBrains Mono, monospace" fill={INK_2}>z₃={st.z3.toFixed(2)}</text>
                  {showFwd && <text x={0} y={13} textAnchor="middle" fontSize="10.5" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[1]} fontWeight="600">ŷ={fmt(st.yhat)}</text>}
                  {showBwd && <text x={0} y={28} textAnchor="middle" fontSize="9.3" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[0]}>∂L/∂z₃={fmt(st.dZ3)}</text>}
                </g>

                {/* Loss */}
                <g className={`bp-node ${selected === 'loss' ? 'selected' : ''}`} transform={`translate(${nodePos.loss.x}, ${nodePos.loss.y})`} onClick={() => setSelected('loss')}>
                  <rect className="bp-box" x={-58} y={-34} width={116} height={68} rx={10} />
                  <text x={0} y={-15} textAnchor="middle" fontSize="11" fontWeight="600" fill={INK}>Loss L</text>
                  <text x={0} y={4} textAnchor="middle" fontSize="12" fontFamily="JetBrains Mono, monospace" fill={CLASS_HEX[3]} fontWeight="600">{st.loss.toFixed(4)}</text>
                  <text x={0} y={21} textAnchor="middle" fontSize="9.2" fontFamily="JetBrains Mono, monospace" fill={INK_3}>target = {target.toFixed(2)}</text>
                </g>
              </svg>
            </div>

            <div className="bp-formulas">
              <InteractiveFormula
                title={formulas.fwdTitle}
                tokens={formulas.fwd}
                substitutedTex={formulas.fwdSub}
                defaultShowLive
              />
              <InteractiveFormula
                title={formulas.bwdTitle}
                tokens={formulas.bwd}
                substitutedTex={formulas.bwdSub}
                defaultShowLive
              />
            </div>

            <div style={{ marginTop: 12 }}>
              <Callout>
                <span>
                  <strong>Try it:</strong> switch the Scenario preset to <em>Vanishing Sigmoid</em> and inspect{' '}
                  <code>w₁₁</code> — see how small its gradient is compared to <em>Balanced</em>. Then try <em>Dead ReLU</em>{' '}
                  and click <code>h₁</code> to watch its local derivative freeze at <code>0.000</code>!
                </span>
              </Callout>
            </div>
          </Panel>
        </div>

        {/* Right: Controls */}
        <Panel title="Controls & Parameters">
          <div className="controls">
            <Select
              id="bp-preset"
              label="Scenario preset"
              value={presetId}
              options={MICRO_PRESETS.map((p) => ({ value: p.id, label: p.label }))}
              onChange={loadPreset}
              help={MICRO_PRESETS.find((p) => p.id === presetId)?.description}
            />
            <Select
              id="bp-act"
              label="Hidden activation"
              value={act}
              options={[
                { value: 'tanh', label: 'Tanh' },
                { value: 'relu', label: 'ReLU' },
                { value: 'sigmoid', label: 'Sigmoid' },
              ]}
              onChange={(a) => setAct(a)}
            />
            <Slider id="bp-x1" label="Input x₁" value={x1} min={-2} max={2} step={0.1} onChange={setX1} format={(v) => v.toFixed(1)} />
            <Slider id="bp-x2" label="Input x₂" value={x2} min={-2} max={2} step={0.1} onChange={setX2} format={(v) => v.toFixed(1)} />
            <Slider id="bp-target" label="Target y" value={target} min={0.0} max={1.0} step={0.05} onChange={setTarget} format={(v) => v.toFixed(2)} />
            <Slider id="bp-lr" label="Learning rate (η)" value={lr} min={0.1} max={2.5} step={0.1} onChange={setLr} format={(v) => v.toFixed(1)} />

            <hr className="divider" />
            <div className="field-label"><span>Weights & biases (editable)</span></div>
            <div className="bp-weight-grid">
              {(['w11', 'w12', 'b1', 'w21', 'w22', 'b2', 'v1', 'v2', 'b3'] as (keyof MicroParams)[]).map((k) => (
                <label key={k} className="bp-w-cell">
                  <span className="mono">{k}</span>
                  <input
                    type="number"
                    step={0.1}
                    value={Number(params[k].toFixed(3))}
                    onChange={(e) => {
                      const val = Number(e.target.value)
                      if (Number.isFinite(val)) setParams((p) => ({ ...p, [k]: val }))
                    }}
                  />
                </label>
              ))}
            </div>

            <hr className="divider" />
            <div className="stats">
              <Stat label="Step" value={stepCount} />
              <Stat label="Loss" value={st.loss.toFixed(4)} />
              <Stat label="ŷ" value={st.yhat.toFixed(3)} />
            </div>
            <MiniChart series={[{ label: 'Loss', color: CLASS_HEX[3], values: lossHist }]} height={100} yMin={0} emptyText="Step or Auto-Train" />
          </div>
        </Panel>
      </div>

      <MasteryCard
        path="/playground/backprop"
        missionTitle="Watch the chain rule converge"
        missionGoal="Use Step or Auto-Train (from any scenario) to drive the network loss below 0.01."
        missionDone={st.loss < 0.01 && stepCount > 0}
        missionStatus={`Current loss: ${st.loss.toFixed(4)} (goal < 0.0100)`}
      />
      <LessonNav currentPath="/playground/backprop" />
    </article>
  )
}
