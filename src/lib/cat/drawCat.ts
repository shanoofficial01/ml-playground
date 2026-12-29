/**
 * Hand-crafted 2-D vector cartoon helpers for Mochi the Cat and story props.
 * Used by CatStoryPlayer across all 14 lessons and playgrounds.
 */

export type CatMood = 'happy' | 'curious' | 'sleeping' | 'dizzy' | 'excited' | 'grumpy' | 'detective'

export interface DrawMochiOpts {
  scale?: number
  mood?: CatMood
  facing?: 1 | -1
  walkPhase?: number
  t?: number
  hat?: 'none' | 'detective' | 'hardhat'
  magnifyingGlass?: boolean
  label?: string
  fur?: string
  stripe?: string
}

export function drawMochi(ctx: CanvasRenderingContext2D, x: number, y: number, opts: DrawMochiOpts = {}) {
  const s = opts.scale ?? 1
  const mood = opts.mood ?? 'happy'
  const facing = opts.facing ?? 1
  const wp = opts.walkPhase ?? 0
  const t = opts.t ?? 0
  const fur = opts.fur ?? '#f5a962'
  const stripe = opts.stripe ?? '#d97a32'
  const cream = '#fff5e6'
  const ink = '#1d2836'

  ctx.save()
  ctx.translate(x, y)
  ctx.scale(s * facing, s)

  // Ground shadow
  ctx.fillStyle = 'rgba(29,40,54,0.12)'
  ctx.beginPath()
  ctx.ellipse(0, 26, 28, 7, 0, 0, Math.PI * 2)
  ctx.fill()

  // Swishing striped tail
  const wag = mood === 'excited' ? Math.sin(t * 10) * 14 : Math.sin(t * 3.2) * 7
  ctx.save()
  ctx.strokeStyle = fur
  ctx.lineWidth = 10
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(-22, 12)
  ctx.quadraticCurveTo(-42, 4 + wag * 0.4, -36, -16 + wag)
  ctx.stroke()
  ctx.strokeStyle = ink
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(-22, 12)
  ctx.quadraticCurveTo(-42, 4 + wag * 0.4, -36, -16 + wag)
  ctx.stroke()
  // Tail tip stripe
  ctx.fillStyle = stripe
  ctx.beginPath()
  ctx.arc(-36, -15 + wag, 4.5, 0, Math.PI * 2)
  ctx.fill()
  ctx.restore()

  // Stepping little paws
  const stepL = Math.sin(wp) * 5
  const stepR = Math.sin(wp + Math.PI) * 5
  ctx.fillStyle = cream
  ctx.strokeStyle = ink
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.ellipse(-11 + stepL * 0.7, 23 - Math.max(0, stepL) * 0.6, 8, 5.5, 0, 0, Math.PI * 2)
  ctx.fill()
  ctx.stroke()
  ctx.beginPath()
  ctx.ellipse(11 + stepR * 0.7, 23 - Math.max(0, stepR) * 0.6, 8, 5.5, 0, 0, Math.PI * 2)
  ctx.fill()
  ctx.stroke()

  // Plump cozy body
  ctx.fillStyle = fur
  ctx.strokeStyle = ink
  ctx.lineWidth = 2.2
  ctx.beginPath()
  ctx.ellipse(0, 6, 26, 19, 0, 0, Math.PI * 2)
  ctx.fill()
  ctx.stroke()

  // Cream belly patch
  ctx.fillStyle = cream
  ctx.beginPath()
  ctx.ellipse(6, 10, 13, 11, 0.1, 0, Math.PI * 2)
  ctx.fill()

  // Back tabby stripes
  ctx.strokeStyle = stripe
  ctx.lineWidth = 3
  ctx.lineCap = 'round'
  for (const sx of [-10, -2, 6]) {
    ctx.beginPath()
    ctx.moveTo(sx, -11)
    ctx.lineTo(sx - 2, -4)
    ctx.stroke()
  }

  // Head group (slight gentle bob)
  const bob = mood === 'excited' ? Math.abs(Math.sin(t * 7)) * -3 : Math.sin(t * 2.5) * 1.2
  ctx.save()
  ctx.translate(8, -14 + bob)

  // Ears
  const ear = (ex: number, tilt: number) => {
    ctx.save()
    ctx.translate(ex, -14)
    ctx.rotate(tilt)
    ctx.fillStyle = fur
    ctx.strokeStyle = ink
    ctx.lineWidth = 2.2
    ctx.beginPath()
    ctx.moveTo(-8, 6)
    ctx.lineTo(-1, -11)
    ctx.lineTo(8, 5)
    ctx.closePath()
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = '#f5a5b0'
    ctx.beginPath()
    ctx.moveTo(-4, 4)
    ctx.lineTo(-1, -6)
    ctx.lineTo(4, 3)
    ctx.closePath()
    ctx.fill()
    ctx.restore()
  }
  ear(-12, -0.25)
  ear(10, 0.25)

  // Round head
  ctx.fillStyle = fur
  ctx.strokeStyle = ink
  ctx.lineWidth = 2.2
  ctx.beginPath()
  ctx.ellipse(0, 0, 21, 18, 0, 0, Math.PI * 2)
  ctx.fill()
  ctx.stroke()

  // Forehead stripes
  ctx.strokeStyle = stripe
  ctx.lineWidth = 2.4
  ctx.beginPath()
  ctx.moveTo(-5, -14); ctx.lineTo(-4, -9)
  ctx.moveTo(0, -15); ctx.lineTo(0, -9)
  ctx.moveTo(5, -14); ctx.lineTo(4, -9)
  ctx.stroke()

  // Cream muzzle
  ctx.fillStyle = cream
  ctx.beginPath()
  ctx.ellipse(3, 7, 10, 7, 0, 0, Math.PI * 2)
  ctx.fill()

  // Rosy cheeks
  ctx.fillStyle = 'rgba(235, 118, 128, 0.35)'
  ctx.beginPath()
  ctx.ellipse(-9, 5, 4.5, 2.8, 0, 0, Math.PI * 2)
  ctx.ellipse(13, 5, 4.5, 2.8, 0, 0, Math.PI * 2)
  ctx.fill()

  // Eyes by mood
  ctx.strokeStyle = ink
  ctx.fillStyle = ink
  ctx.lineWidth = 2
  const blink = Math.sin(t * 1.9) > 0.96
  if (mood === 'sleeping' || (blink && mood !== 'dizzy')) {
    ctx.beginPath()
    ctx.arc(-5, -1, 3.6, 0.1 * Math.PI, 0.9 * Math.PI)
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(9, -1, 3.6, 0.1 * Math.PI, 0.9 * Math.PI)
    ctx.stroke()
  } else if (mood === 'happy' || mood === 'excited') {
    ctx.beginPath()
    ctx.arc(-5, 0, 3.8, Math.PI, 0)
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(9, 0, 3.8, Math.PI, 0)
    ctx.stroke()
  } else if (mood === 'dizzy') {
    for (const ex of [-5, 9]) {
      ctx.beginPath()
      ctx.moveTo(ex - 3.5, -4); ctx.lineTo(ex + 3.5, 3)
      ctx.moveTo(ex + 3.5, -4); ctx.lineTo(ex - 3.5, 3)
      ctx.stroke()
    }
  } else {
    // Curious / detective / grumpy
    for (const ex of [-5, 9]) {
      ctx.beginPath()
      ctx.arc(ex, -1, 3.5, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#fff'
      ctx.beginPath()
      ctx.arc(ex + 1, -2.2, 1.3, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = ink
    }
    if (mood === 'grumpy') {
      ctx.beginPath()
      ctx.moveTo(-10, -7); ctx.lineTo(-1, -4)
      ctx.moveTo(14, -7); ctx.lineTo(5, -4)
      ctx.stroke()
    }
  }

  // Cute nose & mouth
  ctx.fillStyle = '#e06e7d'
  ctx.beginPath()
  ctx.moveTo(0, 3); ctx.lineTo(6, 3); ctx.lineTo(3, 6.5); ctx.closePath()
  ctx.fill()
  ctx.strokeStyle = ink
  ctx.lineWidth = 1.6
  if (mood === 'grumpy') {
    ctx.beginPath(); ctx.arc(3, 11, 4, Math.PI * 1.15, Math.PI * 1.85); ctx.stroke()
  } else if (mood === 'dizzy') {
    ctx.beginPath(); ctx.arc(3, 9, 2.5, 0, Math.PI * 2); ctx.stroke()
  } else {
    ctx.beginPath()
    ctx.arc(0.5, 7, 2.8, 0.1 * Math.PI, 0.9 * Math.PI)
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(5.5, 7, 2.8, 0.1 * Math.PI, 0.9 * Math.PI)
    ctx.stroke()
  }

  // Whiskers
  ctx.strokeStyle = 'rgba(29,40,54,0.65)'
  ctx.lineWidth = 1.2
  ctx.beginPath()
  ctx.moveTo(-12, 3); ctx.lineTo(-24, 1)
  ctx.moveTo(-12, 6); ctx.lineTo(-23, 8)
  ctx.moveTo(15, 3); ctx.lineTo(27, 1)
  ctx.moveTo(15, 6); ctx.lineTo(26, 8)
  ctx.stroke()

  // Hats
  if (opts.hat === 'detective') {
    ctx.fillStyle = '#5c4b3a'
    ctx.strokeStyle = ink
    ctx.lineWidth = 1.8
    ctx.beginPath(); ctx.ellipse(0, -15, 22, 5, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
    ctx.beginPath(); ctx.roundRect(-13, -29, 26, 16, 6); ctx.fill(); ctx.stroke()
    ctx.fillStyle = '#d9a441'
    ctx.fillRect(-13, -19, 26, 4)
  } else if (opts.hat === 'hardhat') {
    ctx.fillStyle = '#f2be42'
    ctx.strokeStyle = ink
    ctx.lineWidth = 1.8
    ctx.beginPath(); ctx.arc(0, -13, 16, Math.PI, 0); ctx.closePath(); ctx.fill(); ctx.stroke()
    ctx.fillRect(-20, -15, 40, 4.5); ctx.strokeRect(-20, -15, 40, 4.5)
  }

  // Floating sleepy Zzz or dizzy stars
  if (mood === 'sleeping') {
    ctx.scale(facing, 1)
    ctx.fillStyle = '#525e6b'
    ctx.font = 'bold 12px "JetBrains Mono", monospace'
    const lift = (t * 14) % 14
    ctx.fillText('z', 14 * facing, -18 - lift * 0.6)
    ctx.fillText('Z', 22 * facing, -26 - lift)
  } else if (mood === 'dizzy') {
    for (let i = 0; i < 3; i++) {
      const a = t * 5 + (i * Math.PI * 2) / 3
      drawSpark(ctx, Math.cos(a) * 18, -26 + Math.sin(a) * 5, '#f2b134', 4.5)
    }
  } else if (mood === 'excited') {
    drawSpark(ctx, 24, -22, '#30876f', 5.5)
    drawSpark(ctx, -20, -24, '#f08a3c', 4.5)
  }

  ctx.restore() // end head

  if (opts.magnifyingGlass) {
    ctx.save()
    ctx.translate(32, -2)
    ctx.strokeStyle = '#5c4b3a'
    ctx.lineWidth = 4
    ctx.beginPath(); ctx.moveTo(-6, 8); ctx.lineTo(4, -2); ctx.stroke()
    ctx.fillStyle = 'rgba(130, 200, 240, 0.35)'
    ctx.strokeStyle = ink
    ctx.lineWidth = 2.6
    ctx.beginPath(); ctx.arc(10, -10, 12, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
    ctx.restore()
  }

  ctx.restore() // end mochi

  if (opts.label) {
    ctx.save()
    ctx.fillStyle = ink
    ctx.font = '600 11px "Inter", sans-serif'
    ctx.textAlign = 'center'
    ctx.fillText(opts.label, x, y + Math.max(42, 46 * s))
    ctx.restore()
  }
}

export function drawFishTreat(ctx: CanvasRenderingContext2D, x: number, y: number, scale = 1) {
  ctx.save()
  ctx.translate(x, y)
  ctx.scale(scale, scale)
  ctx.fillStyle = '#3b9cd9'
  ctx.strokeStyle = '#1d2836'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.ellipse(0, 0, 14, 8, 0, 0, Math.PI * 2)
  ctx.fill(); ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(12, 0); ctx.lineTo(22, -7); ctx.lineTo(22, 7); ctx.closePath()
  ctx.fill(); ctx.stroke()
  ctx.fillStyle = '#fff'
  ctx.beginPath(); ctx.arc(-6, -2, 2.2, 0, Math.PI * 2); ctx.fill()
  ctx.fillStyle = '#1d2836'
  ctx.beginPath(); ctx.arc(-6.5, -2, 1.1, 0, Math.PI * 2); ctx.fill()
  ctx.restore()
}

export function drawBroccoli(ctx: CanvasRenderingContext2D, x: number, y: number, scale = 1) {
  ctx.save()
  ctx.translate(x, y)
  ctx.scale(scale, scale)
  ctx.fillStyle = '#9ac06c'
  ctx.strokeStyle = '#1d2836'
  ctx.lineWidth = 1.6
  ctx.fillRect(-3.5, 2, 7, 10)
  ctx.strokeRect(-3.5, 2, 7, 10)
  ctx.fillStyle = '#3f8f5f'
  for (const [cx, cy, r] of [[-6, -2, 6], [6, -2, 6], [0, -7, 7]]) {
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
  }
  ctx.restore()
}

export function drawSunbeam(ctx: CanvasRenderingContext2D, x: number, y: number, r = 34) {
  const grad = ctx.createRadialGradient(x, y, 4, x, y, r)
  grad.addColorStop(0, 'rgba(255, 224, 118, 0.85)')
  grad.addColorStop(0.55, 'rgba(255, 210, 95, 0.35)')
  grad.addColorStop(1, 'rgba(255, 210, 95, 0)')
  ctx.fillStyle = grad
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill()
}

export function drawYarnBall(ctx: CanvasRenderingContext2D, x: number, y: number, r = 9, color = '#ed843e') {
  ctx.save()
  ctx.fillStyle = color
  ctx.strokeStyle = '#1d2836'
  ctx.lineWidth = 1.5
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
  ctx.strokeStyle = 'rgba(255,255,255,0.65)'
  ctx.lineWidth = 1.2
  ctx.beginPath(); ctx.arc(x - 2, y, r * 0.55, -0.7, 1.4); ctx.stroke()
  ctx.restore()
}

export function drawBasket(ctx: CanvasRenderingContext2D, x: number, y: number, color = '#2b85c4', label?: string) {
  ctx.save()
  ctx.translate(x, y)
  ctx.fillStyle = color
  ctx.globalAlpha = 0.25
  ctx.beginPath(); ctx.roundRect(-24, -10, 48, 22, 6); ctx.fill()
  ctx.globalAlpha = 1
  ctx.strokeStyle = color
  ctx.lineWidth = 2.6
  ctx.beginPath(); ctx.roundRect(-24, -10, 48, 22, 6); ctx.stroke()
  ctx.strokeStyle = '#1d2836'
  ctx.lineWidth = 1.4
  ctx.beginPath(); ctx.moveTo(-26, -10); ctx.lineTo(26, -10); ctx.stroke()
  if (label) {
    ctx.fillStyle = '#1d2836'
    ctx.font = '700 10px "Inter", sans-serif'
    ctx.textAlign = 'center'
    ctx.fillText(label, 0, 5)
  }
  ctx.restore()
}

export function drawSpark(ctx: CanvasRenderingContext2D, x: number, y: number, color = '#f2be42', r = 6) {
  ctx.save()
  ctx.translate(x, y)
  ctx.fillStyle = color
  ctx.beginPath()
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4
    const rad = i % 2 === 0 ? r : r * 0.42
    if (i === 0) ctx.moveTo(Math.cos(a) * rad, Math.sin(a) * rad)
    else ctx.lineTo(Math.cos(a) * rad, Math.sin(a) * rad)
  }
  ctx.closePath()
  ctx.fill()
  ctx.restore()
}

export function drawBubble(ctx: CanvasRenderingContext2D, x: number, y: number, text: string, bg = '#fffdf9') {
  ctx.save()
  ctx.font = '600 11.5px "Inter", sans-serif'
  const w = Math.max(48, ctx.measureText(text).width + 20)
  const bx = Math.max(8, Math.min(712 - w, x - w / 2))
  const by = Math.max(8, y - 26)
  ctx.fillStyle = bg
  ctx.strokeStyle = '#1d2836'
  ctx.lineWidth = 1.6
  ctx.beginPath()
  ctx.roundRect(bx, by, w, 25, 10)
  ctx.fill(); ctx.stroke()
  ctx.fillStyle = '#1d2836'
  ctx.textAlign = 'center'
  ctx.fillText(text, bx + w / 2, by + 16.5)
  ctx.restore()
}
