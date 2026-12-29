import { Suspense, useEffect } from 'react'
import { Layout } from './components/Layout'
import { ROUTES } from './routes'
import { href, useHashPath } from './lib/router'

function NotFound() {
  return (
    <div className="page">
      <div className="page-head">
        <div className="eyebrow">404</div>
        <h1>That page wandered off</h1>
        <p className="lede">
          Head back to the <a href={href('/')}>home page</a> and pick a lesson.
        </p>
      </div>
    </div>
  )
}

export default function App() {
  const path = useHashPath()
  const route = ROUTES.find((r) => r.path === path)

  useEffect(() => {
    document.title = route && route.path !== '/' ? `${route.title} · ML Playground` : 'ML Playground — Learn machine learning by playing with it'
  }, [route])

  const Page = route?.component
  return (
    <Layout path={path}>
      <Suspense fallback={<div className="page muted">Loading…</div>}>{Page ? <Page key={path} /> : <NotFound />}</Suspense>
    </Layout>
  )
}
