import { useEffect, useState } from 'react'

/**
 * Minimal hash router. Hash routing keeps the app fully static so it works
 * on GitHub Pages or any file host without server rewrites.
 */
export function currentPath(): string {
  const h = window.location.hash.replace(/^#/, '')
  return h.startsWith('/') ? h : '/'
}

export function useHashPath(): string {
  const [path, setPath] = useState(currentPath)
  useEffect(() => {
    const on = () => {
      setPath(currentPath())
      window.scrollTo({ top: 0 })
    }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return path
}

export function navigate(path: string) {
  window.location.hash = path
}

export function href(path: string): string {
  return '#' + path
}
