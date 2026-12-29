import type { ReactNode } from 'react'

/* Reusable form controls + surfaces. All styling lives in src/index.css. */

export function Panel({
  title,
  actions,
  children,
  className = '',
  id,
}: {
  title?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  id?: string
}) {
  return (
    <section className={`panel ${className}`} id={id}>
      {(title || actions) && (
        <div className="panel-title">
          <span>{title}</span>
          {actions && <span className="control-row">{actions}</span>}
        </div>
      )}
      {children}
    </section>
  )
}

export function Slider({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format = (v) => String(v),
  help,
}: {
  id: string
  label: ReactNode
  value: number
  min: number
  max: number
  step?: number
  onChange: (v: number) => void
  format?: (v: number) => string
  help?: ReactNode
}) {
  const fill = ((value - min) / (max - min)) * 100
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        <span>{label}</span>
        <span className="field-value">{format(value)}</span>
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ ['--fill' as string]: `${fill}%` }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {help && <div className="field-help">{help}</div>}
    </div>
  )
}

export interface Option<T extends string | number> {
  value: T
  label: string
}

export function Select<T extends string | number>({
  id,
  label,
  value,
  options,
  onChange,
  help,
}: {
  id: string
  label?: ReactNode
  value: T
  options: Option<T>[]
  onChange: (v: T) => void
  help?: ReactNode
}) {
  return (
    <div className="field">
      {label && (
        <label className="field-label" htmlFor={id}>
          <span>{label}</span>
        </label>
      )}
      <select
        id={id}
        className="select"
        value={String(value)}
        onChange={(e) => {
          const found = options.find((o) => String(o.value) === e.target.value)
          if (found) onChange(found.value)
        }}
      >
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
      {help && <div className="field-help">{help}</div>}
    </div>
  )
}

export function Segmented<T extends string | number>({
  id,
  label,
  value,
  options,
  onChange,
}: {
  id: string
  label?: ReactNode
  value: T
  options: Option<T>[]
  onChange: (v: T) => void
}) {
  return (
    <div className="field">
      {label && <span className="field-label">{label}</span>}
      <div className="segmented" role="radiogroup" id={id}>
        {options.map((o) => (
          <button
            type="button"
            key={String(o.value)}
            id={`${id}-${o.value}`}
            role="radio"
            aria-checked={o.value === value}
            className={o.value === value ? 'on' : ''}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )
}

export function Toggle({
  id,
  label,
  checked,
  onChange,
}: {
  id: string
  label: ReactNode
  checked: boolean
  onChange: (v: boolean) => void
}) {
  return (
    <label className="toggle" htmlFor={id}>
      <input id={id} type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="track" />
      <span>{label}</span>
    </label>
  )
}

export function Stat({ label, value }: { label: ReactNode; value: ReactNode }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  )
}

export function Legend({ items }: { items: { color: string; label: ReactNode; hollow?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((it, i) => (
        <span key={i}>
          <i style={it.hollow ? { border: `2px solid ${it.color}` } : { background: it.color }} />
          {it.label}
        </span>
      ))}
    </div>
  )
}

export function Callout({ children }: { children: ReactNode }) {
  return <div className="callout">{children}</div>
}
