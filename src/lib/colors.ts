/**
 * Shared colour palette for every visualisation.
 * Keep in sync with the CSS custom properties in src/index.css.
 */

export type RGB = [number, number, number]

/** Class colours: index 0 = orange, 1 = blue, 2 = green, 3 = rose, then extras. */
export const CLASS_RGB: RGB[] = [
  [237, 132, 62], // orange  (--class-a)
  [43, 133, 196], // blue    (--class-b)
  [59, 156, 112], // green   (--class-c)
  [210, 70, 105], // rose    (--class-d)
  [140, 110, 200], // lavender
  [200, 160, 40], // mustard
]

export const CLASS_HEX = CLASS_RGB.map(rgbToHex)

export const INK = '#1d2836'
export const INK_2 = '#525e6b'
export const INK_3 = '#7f8993'
export const PAPER = '#f7f4ee'
export const LINE = '#ddd6ca'
export const ACCENT = '#30876f'
export const ACCENT_RGB: RGB = [48, 135, 111]

export function rgbToHex([r, g, b]: RGB): string {
  return '#' + [r, g, b].map((v) => Math.round(v).toString(16).padStart(2, '0')).join('')
}

export function rgba([r, g, b]: RGB, a: number): string {
  return `rgba(${r}, ${g}, ${b}, ${a})`
}

export function mix(a: RGB, b: RGB, t: number): RGB {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

const PAPER_RGB: RGB = [247, 244, 238]

/**
 * Diverging map for a value in [-1, 1] (or a probability mapped to it):
 * -1 → orange, 0 → paper, +1 → blue. `strength` controls saturation of the
 * background so data points drawn on top stay readable.
 */
export function divergingColor(v: number, strength = 0.55): RGB {
  const t = Math.max(-1, Math.min(1, v))
  if (t < 0) return mix(PAPER_RGB, CLASS_RGB[0], -t * strength)
  return mix(PAPER_RGB, CLASS_RGB[1], t * strength)
}

/** Light tint of a class colour, used for region shading in multi-class plots. */
export function classTint(k: number, strength = 0.35): RGB {
  return mix(PAPER_RGB, CLASS_RGB[k % CLASS_RGB.length], strength)
}
