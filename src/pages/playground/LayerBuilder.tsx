import { useEffect, useMemo, useState } from 'react'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { Callout, Panel, Segmented, Select, Stat, Toggle } from '../../components/ui'
import { CheckIcon, CopyIcon, DownloadIcon, GripIcon, TrashIcon } from '../../components/icons'
import { generateKeras, generatePyTorch } from '../../lib/builder/codegen'
import { formatParams, formatShape, inferArchitecture, type TensorShape } from '../../lib/builder/infer'
import {
  LAYER_CATEGORIES,
  LAYER_META,
  PALETTE_BY_CATEGORY,
  PRESETS,
  loadPreset,
  makeLayerNode,
  type InputMode,
  type InputSpec,
  type LayerKind,
  type LayerNode,
  type LayerParams,
} from '../../lib/builder/types'
import './LayerBuilder.css'

const STORAGE_KEY = 'ml-playground:builder:v1'

const SHORT_LABEL: Record<LayerKind, string> = {
  Linear: 'Linear',
  Conv2d: 'Conv',
  Embedding: 'Embed',
  LSTM: 'LSTM',
  GRU: 'GRU',
  MaxPool2d: 'MaxP',
  AvgPool2d: 'AvgP',
  AdaptiveAvgPool2d: 'AdAvg',
  Flatten: 'Flat',
  BatchNorm1d: 'BN1d',
  BatchNorm2d: 'BN2d',
  Dropout: 'Drop',
  ReLU: 'ReLU',
  LeakyReLU: 'LReLU',
  GELU: 'GELU',
  Sigmoid: 'Sigm',
  Tanh: 'Tanh',
  Softmax: 'Softm',
}

const TONE_COLOR: Record<string, string> = {
  core: 'hsl(204 64% 47%)',
  pool: 'hsl(164 48% 36%)',
  shape: 'hsl(38 92% 48%)',
  norm: 'hsl(346 62% 54%)',
  act: 'hsl(24 86% 56%)',
}

function summarizeLayer(layer: LayerNode): string {
  const p = layer.params
  switch (layer.kind) {
    case 'Linear':
      return `out=${p.outFeatures ?? 128}`
    case 'Conv2d':
      return `c=${p.outChannels ?? 32}, k=${p.kernelSize ?? 3}, s=${p.stride ?? 1}, p=${p.padding ?? 1}`
    case 'MaxPool2d':
    case 'AvgPool2d':
      return `k=${p.kernelSize ?? 2}, s=${p.stride ?? 2}`
    case 'AdaptiveAvgPool2d':
      return `(${p.outH ?? 1}, ${p.outW ?? 1})`
    case 'Dropout':
      return `p=${(p.p ?? 0.25).toFixed(2)}`
    case 'LeakyReLU':
      return `slope=${p.negativeSlope ?? 0.01}`
    case 'Embedding':
      return `V=${p.numEmbeddings ?? 5000}, d=${p.embeddingDim ?? 64}`
    case 'LSTM':
    case 'GRU':
      return `h=${p.hiddenSize ?? 64}, L=${p.numLayers ?? 1}`
    default:
      return ''
  }
}

function blockHeight(shape: TensorShape | null): number {
  if (!shape) return 22
  if (shape.dims.length === 4) {
    return Math.max(20, Math.min(48, 12 + Math.round(shape.dims[2] * 1.1)))
  }
  const f = shape.dims[shape.dims.length - 1]
  return Math.max(18, Math.min(48, 10 + Math.round(Math.log2(Math.max(2, f)) * 4.2)))
}

/** Tiny safe Python syntax highlighter returning React elements. */
function highlightPython(code: string) {
  const kw = new Set(['import', 'from', 'class', 'def', 'return', 'if', 'else', 'for', 'in', 'super', 'True', 'False', 'None', 'self'])
  const types = new Set(['nn', 'torch', 'tf', 'layers', 'models', 'CustomNet', 'Sequential'])
  const re = /(#[^\n]*)|("[^"]*"|'[^']*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g
  const nodes: React.ReactNode[] = []
  let last = 0
  let key = 0
  for (const m of code.matchAll(re)) {
    const idx = m.index ?? 0
    if (idx > last) nodes.push(code.slice(last, idx))
    const [text, com, str, num, word] = m
    if (com) nodes.push(<span key={key++} className="tok-com">{text}</span>)
    else if (str) nodes.push(<span key={key++} className="tok-str">{text}</span>)
    else if (num) nodes.push(<span key={key++} className="tok-num">{text}</span>)
    else if (word && kw.has(word)) nodes.push(<span key={key++} className="tok-kw">{text}</span>)
    else if (word && types.has(word)) nodes.push(<span key={key++} className="tok-type">{text}</span>)
    else nodes.push(text)
    last = idx + text.length
  }
  if (last < code.length) nodes.push(code.slice(last))
  return nodes
}

function loadInitialState(): { input: InputSpec; layers: LayerNode[]; presetId: string } {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as { input: InputSpec; layers: LayerNode[]; presetId?: string }
      if (parsed && parsed.input && Array.isArray(parsed.layers)) {
        return { input: parsed.input, layers: parsed.layers, presetId: parsed.presetId ?? 'custom' }
      }
    }
  } catch {
    // Ignore storage errors and fall back to LeNet-5 preset.
  }
  return { ...loadPreset(PRESETS[0]), presetId: PRESETS[0].id }
}

export default function LayerBuilder() {
  const [initState] = useState(loadInitialState)
  const [input, setInput] = useState<InputSpec>(initState.input)
  const [layers, setLayers] = useState<LayerNode[]>(initState.layers)
  const [selectedId, setSelectedId] = useState<string>('input')
  const [presetId, setPresetId] = useState<string>(initState.presetId)
  const [framework, setFramework] = useState<'pytorch' | 'keras'>('pytorch')
  const [copied, setCopied] = useState(false)
  const [dropIdx, setDropIdx] = useState<number | null>(null)
  const [dragPayload, setDragPayload] = useState<{ kind: 'palette'; layerKind: LayerKind } | { kind: 'stack'; fromIdx: number } | null>(null)

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ input, layers, presetId }))
    } catch {
      // Ignore quota errors
    }
  }, [input, layers, presetId])

  const report = useMemo(() => inferArchitecture(input, layers), [input, layers])
  const code = useMemo(
    () => (framework === 'pytorch' ? generatePyTorch(input, layers, report) : generateKeras(input, layers, report)),
    [framework, input, layers, report],
  )

  const selectedLayer = useMemo(() => layers.find((l) => l.id === selectedId) ?? null, [layers, selectedId])
  const selectedInf = useMemo(() => report.steps.find((s) => s.id === selectedId) ?? null, [report, selectedId])

  const appendLayer = (kind: LayerKind) => {
    const node = makeLayerNode(kind)
    setLayers((ls) => [...ls, node])
    setSelectedId(node.id)
  }

  const insertAt = (targetIdx: number) => {
    if (!dragPayload) return
    if (dragPayload.kind === 'palette') {
      const node = makeLayerNode(dragPayload.layerKind)
      setLayers((ls) => {
        const next = [...ls]
        next.splice(targetIdx, 0, node)
        return next
      })
      setSelectedId(node.id)
    } else {
      const from = dragPayload.fromIdx
      if (from === targetIdx || from + 1 === targetIdx) return
      setLayers((ls) => {
        const next = [...ls]
        const [item] = next.splice(from, 1)
        const adj = targetIdx > from ? targetIdx - 1 : targetIdx
        next.splice(adj, 0, item)
        return next
      })
    }
    setDragPayload(null)
    setDropIdx(null)
  }

  const moveLayer = (idx: number, delta: number) => {
    const to = idx + delta
    if (to < 0 || to >= layers.length) return
    setLayers((ls) => {
      const next = [...ls]
      ;[next[idx], next[to]] = [next[to], next[idx]]
      return next
    })
  }

  const duplicateLayer = (idx: number) => {
    const src = layers[idx]
    const copy = makeLayerNode(src.kind, { ...src.params })
    setLayers((ls) => {
      const next = [...ls]
      next.splice(idx + 1, 0, copy)
      return next
    })
    setSelectedId(copy.id)
  }

  const deleteLayer = (id: string) => {
    setLayers((ls) => ls.filter((l) => l.id !== id))
    if (selectedId === id) setSelectedId('input')
  }

  const updateParam = (id: string, patch: Partial<LayerParams>) => {
    setLayers((ls) => ls.map((l) => (l.id === id ? { ...l, params: { ...l.params, ...patch } } : l)))
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      // Clipboard blocked in some headless contexts
    }
  }

  const handleDownload = () => {
    const blob = new Blob([code], { type: 'text/x-python' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = framework === 'pytorch' ? 'custom_net.py' : 'custom_net_keras.py'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Playground · LEGO Brain</div>
        <h1>Layer Builder</h1>
        <p className="lede">
          Snap neural network bricks together like LEGOs! Mochi checks every box size live so pieces click smoothly together,
          counts every learnable knob, and writes real PyTorch or Keras code for you.
        </p>
      </header>

      <CatStoryPlayer
        topic="builder"
        live={{ hasErrors: report.hasErrors, count: layers.length }}
        liveBadge={report.hasErrors ? 'Oops! A brick size doesn’t fit' : `${layers.length} bricks snapped cleanly!`}
      />

      <div className="builder-topbar">
        <div className="control-row">
          <div style={{ minWidth: 220 }}>
            <Select
              id="builder-preset"
              value={presetId}
              options={[
                ...PRESETS.map((p) => ({ value: p.id, label: `Preset: ${p.name}` })),
                ...(presetId === 'custom' ? [{ value: 'custom', label: 'Preset: Custom' }] : []),
              ]}
              onChange={(id) => {
                const p = PRESETS.find((x) => x.id === id)
                if (!p) return
                const st = loadPreset(p)
                setPresetId(id)
                setInput(st.input)
                setLayers(st.layers)
                setSelectedId('input')
              }}
            />
          </div>
          <button
            type="button"
            className="btn btn-ghost"
            id="builder-clear"
            onClick={() => { setLayers([]); setSelectedId('input') }}
          >
            <TrashIcon size={14} /> Clear stack
          </button>
        </div>

        <div className="stats" style={{ minWidth: 380 }}>
          <Stat label="Layers" value={layers.length} />
          <Stat label="Parameters" value={formatParams(report.totalParams)} />
          <Stat
            label="Act. mem (f32)"
            value={(() => {
              const elems = report.steps.reduce(
                (s, st) => s + (st.outputShape ? st.outputShape.dims.slice(1).reduce((a, b) => a * b, 1) : 0),
                0,
              )
              return `${((elems * 4) / 1024).toFixed(1)} KB`
            })()}
          />
          <Stat label="Output" value={formatShape(report.finalShape)} />
        </div>
      </div>

      {/* Compact horizontal architecture strip */}
      <div className="builder-arch-strip" aria-label="Architecture block preview">
        <div
          className={`arch-block ${selectedId === 'input' ? 'selected' : ''}`}
          onClick={() => setSelectedId('input')}
          title={`Input: ${formatShape(report.inputShape)}`}
        >
          <div className="arch-rect" style={{ height: blockHeight(report.inputShape), background: '#d4ddd9' }} />
          <span className="arch-label">In</span>
        </div>
        {layers.map((l, idx) => {
          const inf = report.steps[idx]
          const meta = LAYER_META[l.kind]
          return (
            <div key={l.id} style={{ display: 'flex', alignItems: 'flex-end', gap: 6 }}>
              <span className="arch-arrow">→</span>
              <div
                className={`arch-block ${selectedId === l.id ? 'selected' : ''} ${inf?.error ? 'err' : ''}`}
                onClick={() => setSelectedId(l.id)}
                title={`${l.kind}: ${inf?.error ?? formatShape(inf?.outputShape ?? null)}`}
              >
                <div className="arch-rect" style={{ height: blockHeight(inf?.outputShape ?? null), background: TONE_COLOR[meta.tone] }} />
                <span className="arch-label">{SHORT_LABEL[l.kind]}</span>
              </div>
            </div>
          )
        })}
      </div>

      <div className="builder-grid">
        {/* Palette */}
        <Panel title="Layer Palette (drag or click)">
          {LAYER_CATEGORIES.map((cat) => (
            <div key={cat} className="palette-group">
              <div className="palette-group-title">{cat}</div>
              <div className="palette-items">
                {PALETTE_BY_CATEGORY[cat].map((kind) => {
                  const meta = LAYER_META[kind]
                  return (
                    <button
                      key={kind}
                      type="button"
                      id={`builder-add-${kind}`}
                      className="palette-chip"
                      draggable
                      onDragStart={() => setDragPayload({ kind: 'palette', layerKind: kind })}
                      onDragEnd={() => { setDragPayload(null); setDropIdx(null) }}
                      onClick={() => appendLayer(kind)}
                    >
                      <span className={`tone-dot tone-${meta.tone}`} />
                      {meta.label}
                    </button>
                  )
                })}
              </div>
            </div>
          ))}
        </Panel>

        {/* Ordered Stack */}
        <Panel
          title="Model Stack"
          actions={report.hasErrors ? <span className="badge" style={{ color: 'var(--danger)' }}>Shape error</span> : <span className="badge">Valid</span>}
        >
          <div className="stack-list">
            <div
              className={`stack-card ${selectedId === 'input' ? 'selected' : ''}`}
              id="builder-input-card"
              onClick={() => setSelectedId('input')}
            >
              <div className="stack-card-top">
                <span className="badge">INPUT</span>
                <span className="stack-name">{input.mode.replace('_', ' ')}</span>
                <span className="stack-summary" style={{ marginLeft: 'auto' }}>{formatShape(report.inputShape)}</span>
              </div>
            </div>

            <div
              className={`drop-slot ${dropIdx === 0 ? 'active' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setDropIdx(0) }}
              onDragLeave={() => setDropIdx((d) => (d === 0 ? null : d))}
              onDrop={(e) => { e.preventDefault(); insertAt(0) }}
            />

            {layers.length === 0 && (
              <p className="muted" style={{ textAlign: 'center', padding: '20px 12px' }}>
                Click or drag layers from the palette to build your model.
              </p>
            )}

            {layers.map((layer, idx) => {
              const inf = report.steps[idx]
              const meta = LAYER_META[layer.kind]
              return (
                <div key={layer.id}>
                  <div
                    id={`builder-layer-${idx}`}
                    className={`stack-card ${selectedId === layer.id ? 'selected' : ''} ${inf?.error ? 'error' : ''}`}
                    draggable
                    tabIndex={0}
                    onClick={() => setSelectedId(layer.id)}
                    onKeyDown={(e) => {
                      if (e.altKey && e.key === 'ArrowUp') { e.preventDefault(); moveLayer(idx, -1) }
                      if (e.altKey && e.key === 'ArrowDown') { e.preventDefault(); moveLayer(idx, 1) }
                    }}
                    onDragStart={() => setDragPayload({ kind: 'stack', fromIdx: idx })}
                    onDragEnd={() => { setDragPayload(null); setDropIdx(null) }}
                  >
                    <div className="stack-card-top">
                      <span className="stack-grip" title="Drag to reorder"><GripIcon size={14} /></span>
                      <span className={`tone-dot tone-${meta.tone}`} />
                      <span className="stack-name">{meta.label}</span>
                      <span className="stack-summary">{summarizeLayer(layer)}</span>
                      <div className="stack-actions" onClick={(e) => e.stopPropagation()}>
                        <button type="button" className="stack-icon-btn" title="Move up" disabled={idx === 0} onClick={() => moveLayer(idx, -1)}>↑</button>
                        <button type="button" className="stack-icon-btn" title="Move down" disabled={idx === layers.length - 1} onClick={() => moveLayer(idx, 1)}>↓</button>
                        <button type="button" className="stack-icon-btn" title="Duplicate" onClick={() => duplicateLayer(idx)}><CopyIcon size={13} /></button>
                        <button type="button" className="stack-icon-btn" title="Remove" onClick={() => deleteLayer(layer.id)}><TrashIcon size={13} /></button>
                      </div>
                    </div>
                    <div className="stack-meta">
                      <span>out: {formatShape(inf?.outputShape ?? null)}</span>
                      <span>params: {formatParams(inf?.params ?? 0)}</span>
                    </div>
                    {inf?.error && <div className="stack-error-msg">⚠ {inf.error}</div>}
                  </div>

                  <div
                    className={`drop-slot ${dropIdx === idx + 1 ? 'active' : ''}`}
                    onDragOver={(e) => { e.preventDefault(); setDropIdx(idx + 1) }}
                    onDragLeave={() => setDropIdx((d) => (d === idx + 1 ? null : d))}
                    onDrop={(e) => { e.preventDefault(); insertAt(idx + 1) }}
                  />
                </div>
              )
            })}
          </div>
        </Panel>

        {/* Inspector + Notes */}
        <Panel title={selectedId === 'input' ? 'Input Inspector' : `${selectedLayer?.kind ?? 'Layer'} Inspector`}>
          <div className="controls">
            {selectedId === 'input' || !selectedLayer ? (
              <>
                <Select<InputMode>
                  id="builder-input-mode"
                  label="Input type"
                  value={input.mode}
                  options={[
                    { value: 'image', label: 'Image [N, C, H, W]' },
                    { value: 'vector', label: 'Flat vector [N, F]' },
                    { value: 'sequence_tokens', label: 'Token IDs [N, L]' },
                    { value: 'sequence_float', label: 'Float sequence [N, L, D]' },
                  ]}
                  onChange={(mode) => setInput((inp) => ({ ...inp, mode }))}
                />
                {input.mode === 'image' && (
                  <div className="inspector-grid">
                    <div className="field">
                      <label className="field-label" htmlFor="builder-in-c">Channels (C)</label>
                      <input id="builder-in-c" className="num-input" type="number" min={1} max={128} value={input.channels} onChange={(e) => setInput((i) => ({ ...i, channels: Math.max(1, Number(e.target.value) || 1) }))} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-in-h">Height (H)</label>
                      <input id="builder-in-h" className="num-input" type="number" min={1} max={512} value={input.height} onChange={(e) => setInput((i) => ({ ...i, height: Math.max(1, Number(e.target.value) || 1) }))} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-in-w">Width (W)</label>
                      <input id="builder-in-w" className="num-input" type="number" min={1} max={512} value={input.width} onChange={(e) => setInput((i) => ({ ...i, width: Math.max(1, Number(e.target.value) || 1) }))} />
                    </div>
                  </div>
                )}
                {input.mode === 'vector' && (
                  <div className="field">
                    <label className="field-label" htmlFor="builder-in-f">Features (F)</label>
                    <input id="builder-in-f" className="num-input" type="number" min={1} max={16384} value={input.features} onChange={(e) => setInput((i) => ({ ...i, features: Math.max(1, Number(e.target.value) || 1) }))} />
                  </div>
                )}
                {(input.mode === 'sequence_tokens' || input.mode === 'sequence_float') && (
                  <div className="inspector-grid">
                    <div className="field">
                      <label className="field-label" htmlFor="builder-in-seq">Length (L)</label>
                      <input id="builder-in-seq" className="num-input" type="number" min={1} max={2048} value={input.seqLen} onChange={(e) => setInput((i) => ({ ...i, seqLen: Math.max(1, Number(e.target.value) || 1) }))} />
                    </div>
                    {input.mode === 'sequence_tokens' ? (
                      <div className="field">
                        <label className="field-label" htmlFor="builder-in-vocab">Vocab size</label>
                        <input id="builder-in-vocab" className="num-input" type="number" min={2} max={200000} value={input.vocabSize} onChange={(e) => setInput((i) => ({ ...i, vocabSize: Math.max(2, Number(e.target.value) || 2) }))} />
                      </div>
                    ) : (
                      <div className="field">
                        <label className="field-label" htmlFor="builder-in-dim">Features (D)</label>
                        <input id="builder-in-dim" className="num-input" type="number" min={1} max={4096} value={input.seqFeatures} onChange={(e) => setInput((i) => ({ ...i, seqFeatures: Math.max(1, Number(e.target.value) || 1) }))} />
                      </div>
                    )}
                  </div>
                )}
                <p className="muted" style={{ fontSize: '0.84rem', marginBottom: 0 }}>
                  PyTorch uses <strong>channels-first</strong> format <code>[N, C, H, W]</code> for images, where <code>N</code> is the batch size.
                </p>
              </>
            ) : (
              <>
                {selectedLayer.kind === 'Linear' && (
                  <>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-out">out_features</label>
                      <input id="builder-p-out" className="num-input" type="number" min={1} max={8192} value={selectedLayer.params.outFeatures ?? 64} onChange={(e) => updateParam(selectedLayer.id, { outFeatures: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                    <Toggle id="builder-p-bias" label="Include bias term" checked={selectedLayer.params.bias !== false} onChange={(b) => updateParam(selectedLayer.id, { bias: b })} />
                  </>
                )}
                {selectedLayer.kind === 'Conv2d' && (
                  <>
                    <div className="inspector-grid">
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-cout">out_channels</label>
                        <input id="builder-p-cout" className="num-input" type="number" min={1} max={1024} value={selectedLayer.params.outChannels ?? 32} onChange={(e) => updateParam(selectedLayer.id, { outChannels: Math.max(1, Number(e.target.value) || 1) })} />
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-k">kernel_size</label>
                        <input id="builder-p-k" className="num-input" type="number" min={1} max={15} value={selectedLayer.params.kernelSize ?? 3} onChange={(e) => updateParam(selectedLayer.id, { kernelSize: Math.max(1, Number(e.target.value) || 1) })} />
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-s">stride</label>
                        <input id="builder-p-s" className="num-input" type="number" min={1} max={8} value={selectedLayer.params.stride ?? 1} onChange={(e) => updateParam(selectedLayer.id, { stride: Math.max(1, Number(e.target.value) || 1) })} />
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-pad">padding</label>
                        <input id="builder-p-pad" className="num-input" type="number" min={0} max={8} value={selectedLayer.params.padding ?? 0} onChange={(e) => updateParam(selectedLayer.id, { padding: Math.max(0, Number(e.target.value) || 0) })} />
                      </div>
                    </div>
                    <Toggle id="builder-p-cbias" label="Include bias term" checked={selectedLayer.params.bias !== false} onChange={(b) => updateParam(selectedLayer.id, { bias: b })} />
                  </>
                )}
                {(selectedLayer.kind === 'MaxPool2d' || selectedLayer.kind === 'AvgPool2d') && (
                  <div className="inspector-grid">
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-pk">kernel_size</label>
                      <input id="builder-p-pk" className="num-input" type="number" min={1} max={16} value={selectedLayer.params.kernelSize ?? 2} onChange={(e) => updateParam(selectedLayer.id, { kernelSize: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-ps">stride</label>
                      <input id="builder-p-ps" className="num-input" type="number" min={1} max={16} value={selectedLayer.params.stride ?? 2} onChange={(e) => updateParam(selectedLayer.id, { stride: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-ppad">padding</label>
                      <input id="builder-p-ppad" className="num-input" type="number" min={0} max={8} value={selectedLayer.params.padding ?? 0} onChange={(e) => updateParam(selectedLayer.id, { padding: Math.max(0, Number(e.target.value) || 0) })} />
                    </div>
                  </div>
                )}
                {selectedLayer.kind === 'AdaptiveAvgPool2d' && (
                  <div className="inspector-grid">
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-oh">out H</label>
                      <input id="builder-p-oh" className="num-input" type="number" min={1} max={32} value={selectedLayer.params.outH ?? 1} onChange={(e) => updateParam(selectedLayer.id, { outH: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-ow">out W</label>
                      <input id="builder-p-ow" className="num-input" type="number" min={1} max={32} value={selectedLayer.params.outW ?? 1} onChange={(e) => updateParam(selectedLayer.id, { outW: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                  </div>
                )}
                {selectedLayer.kind === 'Dropout' && (
                  <div className="field">
                    <label className="field-label" htmlFor="builder-p-drop">drop probability p</label>
                    <input id="builder-p-drop" className="num-input" type="number" min={0} max={0.95} step={0.05} value={selectedLayer.params.p ?? 0.25} onChange={(e) => updateParam(selectedLayer.id, { p: Math.max(0, Math.min(0.95, Number(e.target.value) || 0)) })} />
                  </div>
                )}
                {selectedLayer.kind === 'LeakyReLU' && (
                  <div className="field">
                    <label className="field-label" htmlFor="builder-p-slope">negative_slope</label>
                    <input id="builder-p-slope" className="num-input" type="number" min={0} max={0.5} step={0.01} value={selectedLayer.params.negativeSlope ?? 0.01} onChange={(e) => updateParam(selectedLayer.id, { negativeSlope: Math.max(0, Number(e.target.value) || 0) })} />
                  </div>
                )}
                {selectedLayer.kind === 'Embedding' && (
                  <div className="inspector-grid">
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-vocab">num_embeddings</label>
                      <input id="builder-p-vocab" className="num-input" type="number" min={2} max={200000} value={selectedLayer.params.numEmbeddings ?? 5000} onChange={(e) => updateParam(selectedLayer.id, { numEmbeddings: Math.max(2, Number(e.target.value) || 2) })} />
                    </div>
                    <div className="field">
                      <label className="field-label" htmlFor="builder-p-edim">embedding_dim</label>
                      <input id="builder-p-edim" className="num-input" type="number" min={1} max={2048} value={selectedLayer.params.embeddingDim ?? 64} onChange={(e) => updateParam(selectedLayer.id, { embeddingDim: Math.max(1, Number(e.target.value) || 1) })} />
                    </div>
                  </div>
                )}
                {(selectedLayer.kind === 'LSTM' || selectedLayer.kind === 'GRU') && (
                  <>
                    <div className="inspector-grid">
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-h">hidden_size</label>
                        <input id="builder-p-h" className="num-input" type="number" min={1} max={2048} value={selectedLayer.params.hiddenSize ?? 64} onChange={(e) => updateParam(selectedLayer.id, { hiddenSize: Math.max(1, Number(e.target.value) || 1) })} />
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="builder-p-nl">num_layers</label>
                        <input id="builder-p-nl" className="num-input" type="number" min={1} max={6} value={selectedLayer.params.numLayers ?? 1} onChange={(e) => updateParam(selectedLayer.id, { numLayers: Math.max(1, Number(e.target.value) || 1) })} />
                      </div>
                    </div>
                    <Toggle id="builder-p-last" label="Return last time step only" checked={selectedLayer.params.returnLastOnly !== false} onChange={(v) => updateParam(selectedLayer.id, { returnLastOnly: v })} />
                  </>
                )}

                <hr className="divider" />
                <div className="stats">
                  <Stat label="Input" value={formatShape(selectedInf?.inputShape ?? null)} />
                  <Stat label="Output" value={formatShape(selectedInf?.outputShape ?? null)} />
                </div>
                <p style={{ fontSize: '0.84rem', color: 'var(--ink-2)', margin: 0 }}>
                  {LAYER_META[selectedLayer.kind].summary}
                </p>
                {(() => {
                  const k = selectedLayer.kind
                  if ((k === 'Conv2d' || k === 'MaxPool2d' || k === 'AvgPool2d') && selectedInf?.inputShape?.dims.length === 4) {
                    const hIn = selectedInf.inputShape.dims[2]
                    const pad = selectedLayer.params.padding ?? 0
                    const ker = selectedLayer.params.kernelSize ?? (k === 'Conv2d' ? 3 : 2)
                    const str = selectedLayer.params.stride ?? (k === 'Conv2d' ? 1 : 2)
                    const hOut = Math.floor((hIn + 2 * pad - ker) / str) + 1
                    return (
                      <InteractiveFormula
                        title="Output picture height"
                        tokens={[
                          { id: 'ho', story: 'New height', tex: 'H_{\\text{out}}', label: 'Height leaving this brick', mlTerm: 'Output height Hₒᵤₜ', meaning: 'How tall the picture map is after the lens slides across.', value: String(hOut), tone: 'c' },
                          { id: 'eq', story: '=', tex: '=', interactive: false },
                          { id: 'h', story: 'Old height', tex: 'H', label: 'Incoming picture height', mlTerm: 'Input height H', meaning: 'Height entering this brick.', value: String(hIn), tone: 'b' },
                          { id: 'p', story: '+ border', tex: '+2p', label: 'Extra blank rim on both sides', mlTerm: 'Padding (p)', meaning: 'Adding padding stops the picture from shrinking too fast!', value: String(pad), tone: 'a' },
                          { id: 'kk', story: '− lens', tex: '-k', label: 'Size of the sliding lens', mlTerm: 'Kernel size (k)', meaning: 'Bigger lens grabs a wider patch each glance.', value: String(ker), tone: 'd' },
                          { id: 'ss', story: '÷ jump + 1', tex: '\\div s + 1', label: 'Steps the lens jumps each move', mlTerm: 'Stride (s)', meaning: 'Takes floor((H + 2p − k) / s) + 1.', value: `s = ${str}`, tone: 'ink' },
                        ]}
                        substitutedTex={`\\left\\lfloor \\frac{${hIn} + 2(${pad}) - ${ker}}{${str}} \\right\\rfloor + 1 = ${hOut}`}
                        defaultShowLive
                      />
                    )
                  }
                  if (k === 'Linear' && selectedInf?.inputShape) {
                    const dims = selectedInf.inputShape.dims
                    const fIn = dims[dims.length - 1]
                    const fOut = selectedLayer.params.outFeatures ?? 64
                    const hasB = selectedLayer.params.bias !== false
                    return (
                      <InteractiveFormula
                        title="How many knobs live in this brick"
                        tokens={[
                          { id: 'P', story: 'Total knobs', tex: 'P', label: 'Numbers this brick learns during training', mlTerm: 'Trainable parameters', meaning: 'More knobs = smarter brick, but slower & more memory!', value: String(selectedInf.params), tone: 'c' },
                          { id: 'eq', story: '=', tex: '=', interactive: false },
                          { id: 'fin', story: 'Wires in', tex: 'F_{\\text{in}}', label: 'Auto-matched to previous brick', mlTerm: 'in_features', meaning: 'Every input wire connects to every output kitten.', value: String(fIn), tone: 'b' },
                          { id: 'mul', story: '×', tex: '\\times', interactive: false },
                          { id: 'fout', story: 'Kittens out', tex: 'F_{\\text{out}}', label: 'Neurons inside this brick', mlTerm: 'out_features', meaning: 'How many scores this brick sends out.', value: String(fOut), tone: 'a' },
                          ...(hasB ? [{ id: 'plus', story: '+ shifts', tex: '+ F_{\\text{out}}', label: 'One baseline shift per kitten', mlTerm: 'Bias vector', meaning: 'Lets each neuron fire earlier or later!', value: String(fOut), tone: 'd' as const }] : []),
                        ]}
                        substitutedTex={`${fIn} \\times ${fOut}${hasB ? ` + ${fOut}` : ''} = ${selectedInf.params}`}
                        defaultShowLive
                      />
                    )
                  }
                  if (LAYER_META[k].formula) {
                    return (
                      <InteractiveFormula
                        title={`${k} rule`}
                        tokens={[{ id: 'f', story: `${k} brick`, tex: LAYER_META[k].formula!, label: k, mlTerm: k, meaning: LAYER_META[k].summary, tone: 'b' }]}
                      />
                    )
                  }
                  return null
                })()}
              </>
            )}
          </div>
        </Panel>
      </div>

      {/* Generated Code Export */}
      <div className="builder-code-wrap">
        <Panel
          title="Exported Code"
          actions={
            <>
              <div style={{ width: 170 }}>
                <Segmented
                  id="builder-framework"
                  value={framework}
                  options={[
                    { value: 'pytorch', label: 'PyTorch' },
                    { value: 'keras', label: 'Keras' },
                  ]}
                  onChange={setFramework}
                />
              </div>
              <button type="button" className="btn btn-sm" id="builder-copy" onClick={handleCopy}>
                {copied ? <CheckIcon size={14} /> : <CopyIcon size={14} />} {copied ? 'Copied' : 'Copy'}
              </button>
              <button type="button" className="btn btn-sm btn-primary" id="builder-download" disabled={report.hasErrors} onClick={handleDownload}>
                <DownloadIcon size={14} /> Download .py
              </button>
            </>
          }
        >
          {report.hasErrors && (
            <div style={{ marginBottom: 10 }}>
              <Callout>
                <span><strong>Fix shape errors first:</strong> download pauses until every brick’s output size matches the next brick!</span>
              </Callout>
            </div>
          )}
          <pre className="code-block"><code>{highlightPython(code)}</code></pre>
        </Panel>
      </div>

      <StoryCheck
        path="/playground/builder"
        experimentTitle="Break a brick connection — then fix it!"
        experimentPrompt="Try dragging a Linear brick right after a Conv2d brick without Flatten — watch Mochi flag the shape mismatch! Slip Flatten in between to make everything click."
        liveReaction={
          report.hasErrors
            ? `Oops! At least one brick size doesn’t fit yet — check the red warning card in the stack.`
            : `All ${layers.length} bricks fit snugly (${formatParams(report.totalParams)} learnable knobs) — ready to export!`
        }
      />
      <LessonNav currentPath="/playground/builder" />
    </article>
  )
}
