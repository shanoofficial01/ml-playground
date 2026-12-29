import { useEffect, useMemo, useState } from 'react'
import { InteractiveFormula, type FormulaToken } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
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
  const actPlain = st.act === 'relu' ? 'ReLU gate' : st.act === 'sigmoid' ? 'Sigmoid squeezer' : 'Tanh squeezer'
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
    const wName = is1 ? 'w₁₁' : 'w₁₂'
    const xName = is1 ? 'x₁' : 'x₂'
    return {
      fwdTitle: `Forward: how wire ${wName} pushes kitten h₁`,
      fwd: [
        { id: 'z1', story: 'Raw score at h₁', tex: 'z_1', label: 'Sum arriving at hidden kitten h₁', mlTerm: 'Pre-activation z₁', meaning: 'Weighted inputs added together before the dimmer switch runs.', value: fmt(st.z1), tone: 'b' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'w', story: `Wire ${wName}`, tex: wTex, label: `Strength knob on wire ${wName}`, mlTerm: `Weight ${wName}`, meaning: 'Mochi tweaks this knob to jump closer to the fish!', value: f2(wVal), tone: 'a' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'x', story: `Clue ${xName}`, tex: xTex, label: `Eye clue ${xName}`, mlTerm: `Input ${xName}`, meaning: 'Raw number entering the brain from Mochi’s eyes.', value: f2(xVal), tone: 'c' },
        { id: 'rest', story: '+ rest', tex: '+ \\text{other}', label: 'Other wire + bias b₁', mlTerm: 'Remaining sum', meaning: 'What the other wire and baseline shift add to h₁.', value: fmt(st.z1 - wVal * xVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z1)} = (${f2(wVal)})(${f2(xVal)}) + ${fmt(st.z1 - wVal * xVal)}`,
      bwdTitle: `Backward blame on wire ${wName}`,
      bwd: [
        { id: 'g', story: `Blame on ${wName}`, tex: `\\frac{\\partial L}{\\partial ${wTex}}`, label: 'How much this wire caused the missed fish', mlTerm: `Gradient ∂L/∂${wName}`, meaning: 'Positive blame → turn knob down. Negative blame → turn knob up!', value: fmt(gVal), tone: 'a' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'up', story: 'Blame reaching h₁', tex: '\\frac{\\partial L}{\\partial z_1}', label: 'Error spark passed back from the output', mlTerm: 'Upstream gradient ∂L/∂z₁', meaning: 'How urgently kitten h₁ wishes its raw score moved.', value: fmt(st.dZ1), tone: 'd' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'loc', story: `Clue ${xName}`, tex: xTex, label: `How loud clue ${xName} was`, mlTerm: 'Local derivative', meaning: `If clue ${xName} was 0, this wire gets 0 blame — it didn’t send any signal!`, value: f2(xVal), tone: 'c' },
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
    const wName = is1 ? 'w₂₁' : 'w₂₂'
    const xName = is1 ? 'x₁' : 'x₂'
    return {
      fwdTitle: `Forward: how wire ${wName} pushes kitten h₂`,
      fwd: [
        { id: 'z2', story: 'Raw score at h₂', tex: 'z_2', label: 'Sum arriving at hidden kitten h₂', mlTerm: 'Pre-activation z₂', meaning: 'Weighted inputs added together before h₂’s dimmer switch runs.', value: fmt(st.z2), tone: 'b' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'w', story: `Wire ${wName}`, tex: wTex, label: `Strength knob on wire ${wName}`, mlTerm: `Weight ${wName}`, meaning: 'Adjustable multiplier between input and kitten h₂.', value: f2(wVal), tone: 'a' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'x', story: `Clue ${xName}`, tex: xTex, label: `Eye clue ${xName}`, mlTerm: `Input ${xName}`, meaning: 'Signal entering from Mochi’s eyes.', value: f2(xVal), tone: 'c' },
        { id: 'rest', story: '+ rest', tex: '+ \\text{other}', label: 'Other wire + bias b₂', mlTerm: 'Remaining sum', meaning: 'Contribution from the other input wire and bias b₂.', value: fmt(st.z2 - wVal * xVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z2)} = (${f2(wVal)})(${f2(xVal)}) + ${fmt(st.z2 - wVal * xVal)}`,
      bwdTitle: `Backward blame on wire ${wName}`,
      bwd: [
        { id: 'g', story: `Blame on ${wName}`, tex: `\\frac{\\partial L}{\\partial ${wTex}}`, label: 'How much wire caused the miss', mlTerm: `Gradient ∂L/∂${wName}`, meaning: 'Tells Mochi which way to nudge this knob next jump!', value: fmt(gVal), tone: 'a' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'up', story: 'Blame reaching h₂', tex: '\\frac{\\partial L}{\\partial z_2}', label: 'Error spark passed back into h₂', mlTerm: 'Upstream gradient ∂L/∂z₂', meaning: 'Sensitivity of the fish-miss score to z₂.', value: fmt(st.dZ2), tone: 'd' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'loc', story: `Clue ${xName}`, tex: xTex, label: `Signal strength ${xName}`, mlTerm: 'Local derivative', meaning: `Since wire multiplies ${xName}, blame scales directly with ${xName}!`, value: f2(xVal), tone: 'c' },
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
    const vName = is1 ? 'v₁' : 'v₂'
    const hName = is1 ? 'h₁' : 'h₂'
    return {
      fwdTitle: `Forward: kitten ${hName}’s vote on the jump`,
      fwd: [
        { id: 'z3', story: 'Jump power score', tex: 'z_3', label: 'Score before final sigmoid squeezer', mlTerm: 'Output logit z₃', meaning: 'Combines both hidden kittens’ votes plus baseline b₃.', value: fmt(st.z3), tone: 'b' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'v', story: `Trust ${vName}`, tex: vTex, label: `How much Mochi trusts kitten ${hName}`, mlTerm: `Output weight ${vName}`, meaning: 'Negative means Mochi does the opposite of what this kitten suggests.', value: f2(vVal), tone: 'a' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'h', story: `Kitten ${hName}`, tex: hTex, label: `Output of hidden kitten ${hName}`, mlTerm: `Activation ${hName}`, meaning: 'Message sent from the middle layer toward the jump.', value: fmt(hVal), tone: 'c' },
        { id: 'rest', story: '+ rest', tex: '+ \\text{other}', label: 'Other kitten + bias b₃', mlTerm: 'Remaining sum', meaning: 'Other hidden neuron’s vote plus output bias b₃.', value: fmt(st.z3 - vVal * hVal), tone: 'ink' },
      ],
      fwdSub: `${fmt(st.z3)} = (${f2(vVal)})(${fmt(hVal)}) + ${fmt(st.z3 - vVal * hVal)}`,
      bwdTitle: `Backward blame on wire ${vName}`,
      bwd: [
        { id: 'g', story: `Blame on ${vName}`, tex: `\\frac{\\partial L}{\\partial ${vTex}}`, label: 'How to adjust trust in this kitten', mlTerm: `Gradient ∂L/∂${vName}`, meaning: 'Directly updates wire weight v every step!', value: fmt(gVal), tone: 'a' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'up', story: 'Jump blame', tex: '\\frac{\\partial L}{\\partial z_3}', label: 'Error spark at the jump score', mlTerm: 'Upstream gradient ∂L/∂z₃', meaning: 'Comes straight from how far Mochi missed the fish!', value: fmt(st.dZ3), tone: 'd' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'loc', story: `Kitten ${hName}`, tex: hTex, label: `How loudly ${hName} spoke`, mlTerm: 'Local derivative', meaning: 'If a kitten stayed silent (output 0), its wire gets zero blame.', value: fmt(hVal), tone: 'c' },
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
    const hName = is1 ? 'h₁' : 'h₂'
    return {
      fwdTitle: `Forward: inside hidden kitten ${hName}`,
      fwd: [
        { id: 'h', story: `Kitten ${hName} out`, tex: `h_${idx}`, label: `Final signal from ${hName}`, mlTerm: `Hidden activation ${hName}`, meaning: 'Passed onward to the output jump neuron.', value: fmt(hVal), tone: 'b' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'act', story: `${actPlain}(raw score)`, tex: `${actName}(z_${idx})`, label: 'Dimmer switch bends the signal', mlTerm: 'Activation function', meaning: `Applied to z${is1 ? '₁' : '₂'} = ${f2(wA)}·${f2(st.x1)} + ${f2(wB)}·${f2(st.x2)} + ${f2(bVal)} = ${fmt(zVal)}.`, value: `z = ${fmt(zVal)}`, tone: 'c' },
      ],
      fwdSub: `h_${idx} = ${actName}(${fmt(zVal)}) = ${fmt(hVal)}`,
      bwdTitle: `Backward chain rule through ${hName}`,
      bwd: [
        { id: 'dz', story: `Blame passing ${hName}`, tex: `\\frac{\\partial L}{\\partial z_${idx}}`, label: 'Blame continuing back to input wires', mlTerm: `Gradient ∂L/∂z${is1 ? '₁' : '₂'}`, meaning: 'Gets multiplied again by x₁ and x₂ to update w wires!', value: fmt(dZ), tone: 'a' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'dh', story: 'From output', tex: `\\frac{\\partial L}{\\partial h_${idx}}`, label: 'Blame sent back through wire v', mlTerm: 'Upstream gradient', meaning: `Equal to (jump blame) × v${is1 ? '₁' : '₂'} = (${fmt(st.dZ3)})·(${f2(vVal)}).`, value: fmt(dH), tone: 'd' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'da', story: 'Dimmer slope', tex: dActTex, label: 'How awake this dimmer switch is', mlTerm: 'Activation derivative', meaning: 'If near 0 (sleepy Sigmoid tail or dead ReLU), blame vanishes!', value: fmt(dAct), tone: 'c' },
      ],
      bwdSub: `${fmt(dZ)} = (${fmt(dH)}) \\times (${fmt(dAct)})`,
    }
  }

  if (sel === 'yhat') {
    return {
      fwdTitle: 'Forward: Mochi’s final jump guess ŷ',
      fwd: [
        { id: 'y', story: 'Mochi’s guess', tex: '\\hat{y}', label: 'Final jump height (0 to 1)', mlTerm: 'Prediction ŷ', meaning: 'Output squashed cleanly between 0 and 1.', value: fmt(st.yhat), tone: 'b' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'sig', story: 'S-curve(score)', tex: '\\sigma(z_3)', label: 'Sigmoid squeezer on raw score', mlTerm: 'Sigmoid(z₃)', meaning: `z₃ = v₁·h₁ + v₂·h₂ + b₃ = ${fmt(st.z3)}.`, value: fmt(st.z3), tone: 'c' },
      ],
      fwdSub: `\\hat{y} = \\sigma(${fmt(st.z3)}) = ${fmt(st.yhat)}`,
      bwdTitle: 'Backward blame through final S-curve',
      bwd: [
        { id: 'dz3', story: 'Jump blame', tex: '\\frac{\\partial L}{\\partial z_3}', label: 'Blame passed back to both kittens', mlTerm: 'Gradient ∂L/∂z₃', meaning: 'Feeds straight into wires v₁, v₂, and hidden kittens.', value: fmt(st.dZ3), tone: 'a' },
        { id: 'eq', story: '=', tex: '=', interactive: false },
        { id: 'dy', story: '(guess − fish)', tex: '(\\hat{y} - y)', label: 'How far off Mochi jumped', mlTerm: 'Loss derivative ∂L/∂ŷ', meaning: 'Positive = jumped too high; negative = jumped too low!', value: fmt(st.dYhat), tone: 'd' },
        { id: 'mul', story: '×', tex: '\\cdot', interactive: false },
        { id: 'ds', story: 'S-curve slope', tex: '\\hat{y}(1-\\hat{y})', label: 'Steepness of the S-curve right now', mlTerm: 'Sigmoid derivative', meaning: 'Peaks at 0.25 near ŷ = 0.5; nearly 0 when stuck near 0 or 1.', value: fmt(st.dSig3), tone: 'c' },
      ],
      bwdSub: `${fmt(st.dZ3)} = (${fmt(st.dYhat)}) \\times (${fmt(st.dSig3)})`,
    }
  }

  // loss
  return {
    fwdTitle: 'How badly Mochi missed the fish',
    fwd: [
      { id: 'l', story: 'Miss score', tex: 'L', label: 'Always ≥ 0; 0 = CHOMP!', mlTerm: 'Squared Error Loss L', meaning: 'Goal of training is to shrink this tiny score as close to 0 as possible.', value: st.loss.toFixed(4), tone: 'a' },
      { id: 'eq', story: '=', tex: '=', interactive: false },
      { id: 'half', story: '½ ×', tex: '\\tfrac{1}{2}', label: 'Tidy math shortcut', mlTerm: 'Factor ½', meaning: 'Cancels the 2 cleanly when taking the slope of a square.', tone: 'ink' },
      { id: 'err', story: '(guess − fish)²', tex: '(\\hat{y} - y)^2', label: 'Gap squared (no minus signs!)', mlTerm: 'Squared error', meaning: `Gap between guess ${fmt(st.yhat)} and fish ${f2(st.target)}, squared.`, value: fmt((st.yhat - st.target) ** 2), tone: 'b' },
    ],
    fwdSub: `${st.loss.toFixed(4)} = \\tfrac{1}{2}(${fmt(st.yhat)} - ${f2(st.target)})^2`,
    bwdTitle: 'Where all the blame starts!',
    bwd: [
      { id: 'dy', story: 'First blame', tex: '\\frac{\\partial L}{\\partial \\hat{y}}', label: 'Starting spark of backpropagation', mlTerm: 'Gradient ∂L/∂ŷ', meaning: 'Every backward arrow starts right here at the missed fish!', value: fmt(st.dYhat), tone: 'a' },
      { id: 'eq', story: '=', tex: '=', interactive: false },
      { id: 'yhat', story: 'guess', tex: '\\hat{y}', label: 'Mochi’s jump guess', mlTerm: 'Prediction ŷ', meaning: 'What the network predicted.', value: fmt(st.yhat), tone: 'b' },
      { id: 'minus', story: '−', tex: '-', interactive: false },
      { id: 'tgt', story: 'fish', tex: 'y', label: 'Where the fish actually hangs', mlTerm: 'Target y', meaning: 'The true answer we want Mochi to hit.', value: f2(st.target), tone: 'c' },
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
        <div className="eyebrow">Playground · How Neural Nets Learn</div>
        <h1>Backprop Microscope</h1>
        <p className="lede">
          Zoom into Mochi’s tiny 2 → 2 → 1 brain as she tries to catch a dangling fish! Follow numbers flowing forward to make a
          jump guess, then orange “blame sparks” racing backward so every wire knows how to improve.
        </p>
      </header>

      <CatStoryPlayer
        topic="backprop"
        live={{ loss: st.loss, act }}
        liveBadge={st.loss < 0.01 ? 'CHOMP! Caught the fish!' : `Miss score L = ${st.loss.toFixed(3)} · ${act}`}
      />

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
                  <strong>Try it:</strong> pick <em>Vanishing Sigmoid</em> and click wire <code>w₁₁</code> — watch how tiny the
                  blame spark gets compared to <em>Balanced</em>! Then try <em>Dead ReLU</em> and click kitten <code>h₁</code> to
                  see its dimmer switch freeze at <code>0.000</code>.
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
              label="Hidden dimmer switch (activation)"
              value={act}
              options={[
                { value: 'tanh', label: 'Tanh' },
                { value: 'relu', label: 'ReLU' },
                { value: 'sigmoid', label: 'Sigmoid' },
              ]}
              onChange={(a) => setAct(a)}
            />
            <Slider id="bp-x1" label="Eye clue x₁" value={x1} min={-2} max={2} step={0.1} onChange={setX1} format={(v) => v.toFixed(1)} />
            <Slider id="bp-x2" label="Eye clue x₂" value={x2} min={-2} max={2} step={0.1} onChange={setX2} format={(v) => v.toFixed(1)} />
            <Slider id="bp-target" label="Fish height (target y)" value={target} min={0.0} max={1.0} step={0.05} onChange={setTarget} format={(v) => v.toFixed(2)} />
            <Slider id="bp-lr" label="Paw step size (learning rate η)" value={lr} min={0.1} max={2.5} step={0.1} onChange={setLr} format={(v) => v.toFixed(1)} />

            <hr className="divider" />
            <div className="field-label"><span>Wire knobs & shifts (editable)</span></div>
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
              <Stat label="Miss (L)" value={st.loss.toFixed(4)} />
              <Stat label="Guess ŷ" value={st.yhat.toFixed(3)} />
            </div>
            <MiniChart series={[{ label: 'Miss score (Loss)', color: CLASS_HEX[3], values: lossHist }]} height={100} yMin={0} emptyText="Step or Auto-Train" />
          </div>
        </Panel>
      </div>

      <StoryCheck
        path="/playground/backprop"
        experimentTitle="Help Mochi catch the fish!"
        experimentPrompt="Click 1. Forward → 2. Backward → 3. Update weights a few times (or hit Auto-Train!). Click any wire or kitten box to read its Story formula!"
        liveReaction={
          st.loss < 0.01
            ? `CHOMP! Mochi caught the fish in ${stepCount} tries (miss score ${st.loss.toFixed(4)})!`
            : `After ${stepCount} jumps, Mochi’s miss score is ${st.loss.toFixed(4)} (guess ŷ = ${st.yhat.toFixed(2)}, fish = ${target.toFixed(2)}).`
        }
      />
      <LessonNav currentPath="/playground/backprop" />
    </article>
  )
}
