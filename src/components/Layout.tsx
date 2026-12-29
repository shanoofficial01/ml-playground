import { useEffect, useState, type ReactNode } from 'react'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import { MenuIcon } from './icons'

export function Layout({ path, children }: { path: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  useEffect(() => setOpen(false), [path])

  const link = (to: string, label: string, num?: string) => (
    <li key={to}>
      <a href={href(to)} className={`nav-link ${path === to ? 'active' : ''}`} aria-current={path === to ? 'page' : undefined}>
        <span className="nav-dot" />
        <span>{label}</span>
        {num && <span className="nav-num">{num}</span>}
      </a>
    </li>
  )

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

        <div className="sidebar-foot">Everything runs in your browser — no server, no installs.</div>
      </nav>

      <main className="main">{children}</main>
    </div>
  )
}
