import katex from 'katex'
import { useMemo } from 'react'

/** Render a LaTeX formula with KaTeX. `block` = display mode in a framed box. */
export function Formula({ tex, block = true, caption }: { tex: string; block?: boolean; caption?: string }) {
  const html = useMemo(
    () => katex.renderToString(tex, { displayMode: block, throwOnError: false, strict: false }),
    [tex, block],
  )
  if (!block) return <span dangerouslySetInnerHTML={{ __html: html }} />
  return (
    <>
      <div className="formula" dangerouslySetInnerHTML={{ __html: html }} />
      {caption && <p className="formula-caption">{caption}</p>}
    </>
  )
}

/** Inline math shorthand: <M>{'\\sigma(z)'}</M> */
export function M({ children }: { children: string }) {
  return <Formula tex={children} block={false} />
}
