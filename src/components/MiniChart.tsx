import { useMemo } from 'react'
import { ACCENT, INK_3, LINE } from '../lib/colors'

export interface ChartSeries {
  label: string
  color: string
  values: number[]
}

/**
 * Lightweight SVG line chart for loss curves, accuracy curves, inertia, etc.
 */
export function MiniChart({
  series,
  height = 116,
  yMin,
  yMax,
  yFormat = (v) => (Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(0)),
  xLabel,
  emptyText = 'No data yet',
}: {
  series: ChartSeries[]
  height?: number
  yMin?: number
  yMax?: number
  yFormat?: (v: number) => string
  xLabel?: string
  emptyText?: string
}) {
  const layout = useMemo(() => {
    const W = 320
    const H = height
    const padL = 40
    const padR = 10
    const padT = 10
    const padB = xLabel ? 22 : 12
    const iw = W - padL - padR
    const ih = H - padT - padB

    let minV = Infinity
    let maxV = -Infinity
    let maxLen = 0
    for (const s of series) {
      if (s.values.length > maxLen) maxLen = s.values.length
      for (const v of s.values) {
        if (!Number.isFinite(v)) continue
        if (v < minV) minV = v
        if (v > maxV) maxV = v
      }
    }
    if (maxLen === 0 || !Number.isFinite(minV)) {
      return { W, H, padL, padR, padT, padB, iw, ih, minV: 0, maxV: 1, maxLen: 0, paths: [] as { color: string; d: string; last?: { x: number; y: number } }[] }
    }
    const lo = yMin ?? minV
    const hi = yMax ?? maxV
    const span = hi - lo > 1e-9 ? hi - lo : 1
    const yLo = yMin !== undefined ? lo : lo - span * 0.04
    const yHi = yMax !== undefined ? hi : hi + span * 0.06
    const ySpan = yHi - yLo > 1e-9 ? yHi - yLo : 1

    const paths = series.map((s) => {
      const denom = Math.max(1, maxLen - 1)
      let d = ''
      let last: { x: number; y: number } | undefined
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i]
        if (!Number.isFinite(v)) continue
        const x = padL + (s.values.length === 1 && maxLen === 1 ? iw / 2 : (i / denom) * iw)
        const clamped = Math.max(yLo, Math.min(yHi, v))
        const y = padT + (1 - (clamped - yLo) / ySpan) * ih
        d += d ? ` L ${x.toFixed(1)} ${y.toFixed(1)}` : `M ${x.toFixed(1)} ${y.toFixed(1)}`
        last = { x, y }
      }
      return { color: s.color, d, last }
    })

    return { W, H, padL, padR, padT, padB, iw, ih, minV: yLo, maxV: yHi, maxLen, paths }
  }, [series, height, yMin, yMax, xLabel])

  const midV = (layout.minV + layout.maxV) / 2

  return (
    <div style={{ width: '100%' }}>
      <svg
        viewBox={`0 0 ${layout.W} ${layout.H}`}
        style={{ width: '100%', height: 'auto', display: 'block', background: 'var(--paper)', border: '1px solid var(--line)', borderRadius: 'var(--r-md)' }}
        role="img"
        aria-label={series.map((s) => s.label).join(', ')}
      >
        {[0, 0.5, 1].map((t) => {
          const y = layout.padT + t * layout.ih
          return (
            <line
              key={t}
              x1={layout.padL}
              x2={layout.W - layout.padR}
              y1={y}
              y2={y}
              stroke={LINE}
              strokeWidth={1}
              strokeDasharray={t === 0.5 ? '3 3' : undefined}
            />
          )
        })}
        <text x={layout.padL - 5} y={layout.padT + 4} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">
          {yFormat(layout.maxV)}
        </text>
        <text x={layout.padL - 5} y={layout.padT + layout.ih / 2 + 3} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">
          {yFormat(midV)}
        </text>
        <text x={layout.padL - 5} y={layout.padT + layout.ih + 2} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">
          {yFormat(layout.minV)}
        </text>
        {xLabel && (
          <text x={layout.padL + layout.iw / 2} y={layout.H - 5} textAnchor="middle" fontSize="9" fill={INK_3} fontFamily="Inter, sans-serif">
            {xLabel}
          </text>
        )}
        {layout.maxLen === 0 ? (
          <text x={layout.padL + layout.iw / 2} y={layout.padT + layout.ih / 2 + 4} textAnchor="middle" fontSize="11" fill={INK_3}>
            {emptyText}
          </text>
        ) : (
          layout.paths.map((p, i) => (
            <g key={i}>
              <path d={p.d} fill="none" stroke={p.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              {p.last && <circle cx={p.last.x} cy={p.last.y} r={3} fill={p.color} />}
            </g>
          ))
        )}
      </svg>
      {series.length > 1 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', marginTop: 6, fontSize: '0.76rem', color: 'var(--ink-2)' }}>
          {series.map((s) => (
            <span key={s.label} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <i style={{ width: 10, height: 3, borderRadius: 2, background: s.color, display: 'inline-block' }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

export interface BarItem {
  label: string
  value: number
  color?: string
  highlight?: boolean
  displayValue?: string
}

/**
 * Compact vertical bar chart (PCA variance, K-Means elbow curve, etc.).
 */
export function MiniBarChart({
  items,
  height = 116,
  maxValue,
  yFormat = (v) => (Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(0)),
}: {
  items: BarItem[]
  height?: number
  maxValue?: number
  yFormat?: (v: number) => string
}) {
  const W = 320
  const H = height
  const padL = 36
  const padR = 10
  const padT = 16
  const padB = 22
  const iw = W - padL - padR
  const ih = H - padT - padB
  const maxV = maxValue ?? Math.max(1e-6, ...items.map((it) => it.value))
  const slot = items.length ? iw / items.length : iw
  const barW = Math.min(44, Math.max(10, slot * 0.62))

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ width: '100%', height: 'auto', display: 'block', background: 'var(--paper)', border: '1px solid var(--line)', borderRadius: 'var(--r-md)' }}
      role="img"
      aria-label="Bar chart"
    >
      <line x1={padL} x2={W - padR} y1={padT + ih} y2={padT + ih} stroke={LINE} strokeWidth={1} />
      <line x1={padL} x2={W - padR} y1={padT} y2={padT} stroke={LINE} strokeWidth={1} strokeDasharray="3 3" />
      <text x={padL - 5} y={padT + 4} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">
        {yFormat(maxV)}
      </text>
      <text x={padL - 5} y={padT + ih + 2} textAnchor="end" fontSize="9" fill={INK_3} fontFamily="JetBrains Mono, monospace">
        0
      </text>
      {items.map((it, i) => {
        const h = Math.max(0, Math.min(1, it.value / maxV)) * ih
        const cx = padL + i * slot + slot / 2
        const x = cx - barW / 2
        const y = padT + ih - h
        const fill = it.color ?? (it.highlight ? ACCENT : '#a5b2ba')
        return (
          <g key={it.label}>
            <rect x={x} y={y} width={barW} height={h} rx={3} fill={fill} opacity={it.highlight === false ? 0.62 : 0.94} />
            <text x={cx} y={Math.max(10, y - 4)} textAnchor="middle" fontSize="8.5" fill={INK_3} fontFamily="JetBrains Mono, monospace">
              {it.displayValue ?? yFormat(it.value)}
            </text>
            <text x={cx} y={H - 7} textAnchor="middle" fontSize="9.5" fill={it.highlight ? 'var(--ink)' : INK_3} fontWeight={it.highlight ? 600 : 400} fontFamily="JetBrains Mono, monospace">
              {it.label}
            </text>
          </g>
        )
      })}
    </svg>
  )
}
