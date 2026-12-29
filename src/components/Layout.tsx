import { useEffect, useState, type ReactNode } from 'react'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import { isTopicMastered, useProgress } from '../lib/progress'
import { CheckIcon, MenuIcon } from './icons'

export function Layout({ path, children }: { path: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const progress = useProgress()
  useEffect(() => setOpen(false), [path])

  const allRoutes = [...LEARN_ROUTES, ...PLAYGROUND_ROUTES]
  const masteredCount = allRoutes.filter((r) => isTopicMastered(progress, r.path)).length
  const pct = Math.round((masteredCount / allRoutes.length) * 100)

  const link = (to: string, label: string, num?: string) => {
    const mastered = isTopicMastered(progress, to)
    return (
      <li key={to}>
        <a
          href={href(to)}
          className={`nav-link ${path === to ? 'active' : ''} ${mastered ? 'mastered' : ''}`}
          aria-current={path === to ? 'page' : undefined}
        >
          <span className="nav-dot" />
          <span>{label}</span>
          {mastered ? (
            <span className="nav-check" aria-label="Mastered">
              <CheckIcon size={12} />
            </span>
          ) : (
            num && <span className="nav-num">{num}</span>
          )}
        </a>
      </li>
    )
  }

  return (
    <div className="app">
      <div className="mobile-bar">
        <button type="button" id="open-nav" aria-label="Open navigation" onClick={() => setOpen(true)}>
          <MenuIcon size={22} />
        </button>
        <span className="brand-name">ML Playground</span>
      </div>
      {open && <div className="scrim" onClick={() => setOpen(false)} />}

      <nav className={`sidebar ${open ? 'open' : ''}`} aria-label="Main">
        <a href={href('/')} className="brand">
          <img src="./favicon.svg" alt="" />
          <span>
            <div className="brand-name">ML Playground</div>
            <div className="brand-sub">Learn by tinkering</div>
          </span>
        </a>

        <div>
          <div className="nav-group-title">Learn</div>
          <ul className="nav-list">
            {LEARN_ROUTES.map((r, i) => link(r.path, r.title, String(i + 1).padStart(2, '0')))}
          </ul>
        </div>

        <div>
          <div className="nav-group-title">Playground</div>
          <ul className="nav-list">{PLAYGROUND_ROUTES.map((r) => link(r.path, r.title))}</ul>
        </div>

        <div className="sidebar-foot">
          <div className="sidebar-progress">
            <div className="sidebar-progress-top">
              <span>Mastery</span>
              <span className="mono">{masteredCount} / {allRoutes.length}</span>
            </div>
            <div className="sidebar-progress-track">
              <div className="sidebar-progress-fill" style={{ width: `${pct}%` }} />
            </div>
          </div>
          <div>Runs in your browser — no installs.</div>
        </div>
      </nav>

      <main className="main">{children}</main>
    </div>
  )
}
