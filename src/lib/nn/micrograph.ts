export type MicroActivation = 'tanh' | 'relu' | 'sigmoid'

export interface MicroParams {
  w11: number
  w12: number
  b1: number
  w21: number
  w22: number
  b2: number
  v1: number
  v2: number
  b3: number
}

export interface MicroState {
  x1: number
  x2: number
  target: number
  act: MicroActivation
  params: MicroParams
  // Forward values
  z1: number
  h1: number
  z2: number
  h2: number
  z3: number
  yhat: number
  loss: number
  // Local derivatives
  dAct1: number
  dAct2: number
  dSig3: number
  // Backward gradients (dL / d...)
  dLoss: number
  dYhat: number
  dZ3: number
  dv1: number
  dv2: number
  db3: number
  dH1: number
  dH2: number
  dZ1: number
  dZ2: number
  dw11: number
  dw12: number
  db1: number
  dw21: number
  dw22: number
  db2: number
  dx1: number
  dx2: number
}

export interface MicroPreset {
  id: string
  label: string
  description: string
  act: MicroActivation
  x1: number
  x2: number
  target: number
  params: MicroParams
}

export const MICRO_PRESETS: MicroPreset[] = [
  {
    id: 'default',
    label: 'Balanced (learn cleanly)',
    description: 'Moderate weights where gradients flow smoothly to both hidden neurons.',
    act: 'tanh',
    x1: 1.0,
    x2: -0.6,
    target: 0.9,
    params: { w11: 0.7, w12: -0.5, b1: 0.1, w21: -0.4, w22: 0.8, b2: 0.2, v1: 0.6, v2: -0.7, b3: 0.0 },
  },
  {
    id: 'vanishing',
    label: 'Vanishing Sigmoid',
    description: 'Large pre-activations saturate sigmoid so σ′(z) ≈ 0 and early weights barely budge.',
    act: 'sigmoid',
    x1: 1.5,
    x2: 1.2,
    target: 0.0,
    params: { w11: 2.2, w12: 2.0, b1: 1.0, w21: 2.1, w22: 1.8, b2: 0.8, v1: 2.6, v2: 2.4, b3: 1.2 },
  },
  {
    id: 'dead-relu',
    label: 'Dead ReLU neuron',
    description: 'Neuron h₁ has z₁ < 0, so ReLU outputs 0 and blocks all gradients into w₁₁, w₁₂, b₁.',
    act: 'relu',
    x1: 1.2,
    x2: 0.8,
    target: 0.95,
    params: { w11: -0.9, w12: -0.6, b1: -0.5, w21: 0.5, w22: 0.7, b2: 0.1, v1: 1.1, v2: -0.6, b3: -0.2 },
  },
  {
    id: 'overshoot',
    label: 'High initial error',
    description: 'Model predicts near 0.1 while target is 0.95 — strong gradient signal drives fast learning.',
    act: 'tanh',
    x1: 0.9,
    x2: 1.1,
    target: 0.95,
    params: { w11: -0.8, w12: 0.6, b1: -0.1, w21: 0.9, w22: -0.4, b2: 0.2, v1: -1.4, v2: -1.2, b3: -0.6 },
  },
]

function sigmoid(z: number): number {
  if (z > 30) return 1
  if (z < -30) return 0
  return 1 / (1 + Math.exp(-z))
}

function forwardAct(act: MicroActivation, z: number): { a: number; da: number } {
  if (act === 'relu') {
    return z > 0 ? { a: z, da: 1 } : { a: 0, da: 0 }
  }
  if (act === 'sigmoid') {
    const a = sigmoid(z)
    return { a, da: a * (1 - a) }
  }
  const a = Math.tanh(z)
  return { a, da: 1 - a * a }
}

/** Exact forward + backward pass through the 2→2→1 computation graph. */
export function evaluateMicro(
  x1: number,
  x2: number,
  target: number,
  params: MicroParams,
  act: MicroActivation,
): MicroState {
  const z1 = params.w11 * x1 + params.w12 * x2 + params.b1
  const f1 = forwardAct(act, z1)
  const h1 = f1.a
  const dAct1 = f1.da

  const z2 = params.w21 * x1 + params.w22 * x2 + params.b2
  const f2 = forwardAct(act, z2)
  const h2 = f2.a
  const dAct2 = f2.da

  const z3 = params.v1 * h1 + params.v2 * h2 + params.b3
  const yhat = sigmoid(z3)
  const dSig3 = yhat * (1 - yhat)

  const loss = 0.5 * (yhat - target) * (yhat - target)

  // Reverse-mode autodiff (chain rule)
  const dLoss = 1
  const dYhat = yhat - target
  const dZ3 = dYhat * dSig3

  const dv1 = dZ3 * h1
  const dv2 = dZ3 * h2
  const db3 = dZ3

  const dH1 = dZ3 * params.v1
  const dH2 = dZ3 * params.v2

  const dZ1 = dH1 * dAct1
  const dZ2 = dH2 * dAct2

  const dw11 = dZ1 * x1
  const dw12 = dZ1 * x2
  const db1 = dZ1

  const dw21 = dZ2 * x1
  const dw22 = dZ2 * x2
  const db2 = dZ2

  const dx1 = dZ1 * params.w11 + dZ2 * params.w21
  const dx2 = dZ1 * params.w12 + dZ2 * params.w22

  return {
    x1, x2, target, act, params: { ...params },
    z1, h1, z2, h2, z3, yhat, loss,
    dAct1, dAct2, dSig3,
    dLoss, dYhat, dZ3, dv1, dv2, db3, dH1, dH2, dZ1, dZ2,
    dw11, dw12, db1, dw21, dw22, db2, dx1, dx2,
  }
}

export function stepMicro(state: MicroState, lr: number): MicroParams {
  const p = state.params
  return {
    w11: p.w11 - lr * state.dw11,
    w12: p.w12 - lr * state.dw12,
    b1: p.b1 - lr * state.db1,
    w21: p.w21 - lr * state.dw21,
    w22: p.w22 - lr * state.dw22,
    b2: p.b2 - lr * state.db2,
    v1: p.v1 - lr * state.dv1,
    v2: p.v2 - lr * state.dv2,
    b3: p.b3 - lr * state.db3,
  }
}
