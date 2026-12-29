import { useEffect, useState, type ReactNode } from 'react'
import { LEARN_ROUTES, PLAYGROUND_ROUTES } from '../routes'
import { href } from '../lib/router'
import { GlossaryModal } from './GlossaryModal'
import { MenuIcon } from './icons'

export function Layout({ path, children }: { path: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const [glossaryOpen, setGlossaryOpen] = useState(false)

  useEffect(() => setOpen(false), [path])

  useEffect(() => {
    const onOpen = () => setGlossaryOpen(true)
    window.addEventListener('open-glossary', onOpen)
    return () => window.removeEventListener('open-glossary', onOpen)
  }, [])

  const link = (to: string, label: string, num?: string) => (
    <li key={to}>
      <a
        href={href(to)}
        className={`nav-link ${path === to ? 'active' : ''}`}
        aria-current={path === to ? 'page' : undefined}
      >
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
            <div className="brand-sub">Learn with Mochi the Cat</div>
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
          <button
            type="button"
            id="sidebar-glossary-btn"
            className="btn btn-sm"
            style={{ width: '100%', background: 'var(--sidebar-2)', color: 'var(--on-dark)', borderColor: 'hsl(210 18% 30%)' }}
            onClick={() => setGlossaryOpen(true)}
          >
            📖 Plain-English Word Guide
          </button>
          <div>No scores, no pressure — just explore & play!</div>
        </div>
      </nav>

      <main className="main">{children}</main>
      <GlossaryModal open={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
    </div>
  )
}
