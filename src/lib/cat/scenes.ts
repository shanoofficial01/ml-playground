import { ACCENT, CLASS_HEX, INK, INK_2, INK_3, LINE } from '../colors'
import { drawBasket, drawBroccoli, drawBubble, drawFishTreat, drawMochi, drawSpark, drawSunbeam, drawYarnBall } from './drawCat'

export type StoryTopic =
  | 'gradient-descent'
  | 'linear-regression'
  | 'logistic-regression'
  | 'knn'
  | 'kmeans'
  | 'decision-tree'
  | 'svm'
  | 'naive-bayes'
  | 'pca'
  | 'backprop'
  | 'activations-conv'
  | 'neural-network'
  | 'digits'
  | 'builder'

export interface StoryChapter {
  title: string
  caption: string
  start: number
  end: number
}

export interface StoryMeta {
  title: string
  chapters: StoryChapter[]
}

export const STORY_META: Record<StoryTopic, StoryMeta> = {
  'gradient-descent': {
    title: 'Mochi Finds the Warm Sunbeam',
    chapters: [
      { title: '1. Feel the slope', start: 0, end: 0.34, caption: 'Mochi wants the warm sunbeam at the bottom of the valley. She feels which way the floor tilts under her paws (the gradient!).' },
      { title: '2. Step downhill', start: 0.34, end: 0.72, caption: 'She takes steps downhill! Small steps crawl slowly. Huge steps (high learning rate) make her leap right over the sunbeam!' },
      { title: '3. Cozy nap!', start: 0.72, end: 1, caption: 'When the floor finally feels flat (slope ≈ 0), Mochi has found the lowest error — time for a purr-fect nap in the sunbeam!' },
    ],
  },
  'linear-regression': {
    title: 'Fish Treats vs. Mochi’s Nap Time',
    chapters: [
      { title: '1. Track snacks', start: 0, end: 0.33, caption: 'Every day, Mochi records how many fish treats she ate (x) and how many hours she napped (y).' },
      { title: '2. Draw the best line', start: 0.33, end: 0.68, caption: 'We draw a straight line (or curve) so the orange "oops!" arrows between dots and line are as short as possible.' },
      { title: '3. Don’t over-wiggle!', start: 0.68, end: 1, caption: 'A super wiggly curve memorizes one weird Tuesday (overfitting). A calm curve predicts tomorrow’s nap way better!' },
    ],
  },
  'logistic-regression': {
    title: 'Mochi’s Belly-Rub Mood Meter',
    chapters: [
      { title: '1. Count clues', start: 0, end: 0.33, caption: 'More chin scratches (+) make Mochi happy; loud vacuum noises (−) make her grumpy. We add them into a raw score (logit z).' },
      { title: '2. S-curve meter', start: 0.33, end: 0.7, caption: 'The S-shaped Sigmoid squeezer turns ANY raw score into a friendly mood chance between 0% grumpy and 100% purring!' },
      { title: '3. Learn from oops!', start: 0.7, end: 1, caption: 'If Mochi expects purrs (99%) and gets vacuum noise, Cross-Entropy shouts loudly so the weights adjust super fast.' },
    ],
  },
  knn: {
    title: 'Mochi Asks the Closest Neighbors',
    chapters: [
      { title: '1. New mystery yard', start: 0, end: 0.33, caption: 'Mochi wanders into a mystery spot. Is this an Indoor-cat spot (orange) or an Outdoor-cat spot (blue)?' },
      { title: '2. Call k neighbors', start: 0.33, end: 0.7, caption: 'She draws a circle around herself and asks the k closest cat friends to raise a paw and vote!' },
      { title: '3. Majority wins', start: 0.7, end: 1, caption: 'If 1 friend is weird, k=1 gets tricked! Asking a bigger crowd (larger k) makes the neighborhood map nice and smooth.' },
    ],
  },
  kmeans: {
    title: 'Mochi Sorts Yarn Balls into Baskets',
    chapters: [
      { title: '1. Drop k baskets', start: 0, end: 0.3, caption: 'None of the yarn balls have labels! Mochi places k empty baskets (centroids) on the living room rug.' },
      { title: '2. Assign toys', start: 0.3, end: 0.65, caption: 'Step 1 (Assign): every yarn ball rolls into whichever basket is closest to it.' },
      { title: '3. Slide baskets', start: 0.65, end: 1, caption: 'Step 2 (Update): Mochi scoots each basket to the exact middle of its own toys. Repeat until nobody moves!' },
    ],
  },
  'decision-tree': {
    title: 'Mochi’s Snack-Sorting Box Game',
    chapters: [
      { title: '1. Messy pile', start: 0, end: 0.32, caption: 'Salmon treats and broccoli are all mixed in one box! High messiness = high Gini impurity.' },
      { title: '2. Ask Yes/No', start: 0.32, end: 0.68, caption: 'Mochi cuts the pile with a simple question ("x ≤ split?"). Left box vs right box — whichever question cleans it up best!' },
      { title: '3. Pure boxes!', start: 0.68, end: 1, caption: 'Keep splitting until each little box (leaf) holds mostly one snack. Pure salmon box = Gini 0.00!' },
    ],
  },
  svm: {
    title: 'The Widest Cat-vs-Dog Safety Hallway',
    chapters: [
      { title: '1. Pick a fence', start: 0, end: 0.32, caption: 'Lots of lines can separate cats from dogs — but a skinny fence makes everyone nervous!' },
      { title: '2. Widen the street', start: 0.32, end: 0.68, caption: 'SVM pushes the hallway walls as FAR apart as possible. Only the brave front-row animals (Support Vectors) hold the ropes!' },
      { title: '3. Bend with RBF', start: 0.68, end: 1, caption: 'If cats sit in a circle surrounded by dogs, the RBF kernel bends the safety rope into a smooth protective ring!' },
    ],
  },
  'naive-bayes': {
    title: 'Detective Mochi & the Mystery Bag',
    chapters: [
      { title: '1. Starting odds', start: 0, end: 0.32, caption: 'Before touching the bag, Detective Mochi checks usual odds: 50% fish treats, 50% dry kibble (the Prior).' },
      { title: '2. Gather clues', start: 0.32, end: 0.68, caption: 'Clue 1: smells super fishy! Clue 2: soft crinkle! Mochi treats each clue separately ("naive" shortcut).' },
      { title: '3. Multiply odds', start: 0.68, end: 1, caption: 'Prior × Smell × Crinkle gives the final winning guess (Posterior probability) — 94% salmon treat!' },
    ],
  },
  pca: {
    title: 'Mochi’s Yarn-Ball Shadow Flashlight',
    chapters: [
      { title: '1. 2-D cloud', start: 0, end: 0.32, caption: 'Yarn balls float across a slanted 2-D rug. We want to summarize them using just ONE line instead of two!' },
      { title: '2. Spin the lamp', start: 0.32, end: 0.68, caption: 'Mochi spins a flashlight looking for the angle where the 1-D shadows stretch the widest without overlapping.' },
      { title: '3. That’s PC1!', start: 0.68, end: 1, caption: 'The widest shadow line is PC1 — shortest orange drop-lines, least information lost when compressing!' },
    ],
  },
  backprop: {
    title: 'How Mochi Learns to Catch a Fish',
    chapters: [
      { title: '1. Forward jump', start: 0, end: 0.34, caption: 'Signals travel FORWARD: Eyes see height → brain wires multiply → Mochi jumps… Oops, she missed the fish!' },
      { title: '2. Pass the blame', start: 0.34, end: 0.7, caption: 'Orange blame sparks race BACKWARD (Chain Rule!): each wire checks "how much did I cause that miss?"' },
      { title: '3. Nudge & catch!', start: 0.7, end: 1, caption: 'Every wire adjusts a tiny bit downhill. Next jump — CHOMP! Mochi catches the yummy fish treat!' },
    ],
  },
  'activations-conv': {
    title: 'Dimmer Switches & Whisker Filters',
    chapters: [
      { title: '1. Activation hills', start: 0, end: 0.36, caption: 'Mochi rides the activation curve! On flat tails (like big Sigmoid z), slope ≈ 0 and Mochi falls asleep — vanishing gradient!' },
      { title: '2. Slide 3×3 lens', start: 0.36, end: 0.72, caption: 'In the Conv Lab, Mochi slides a tiny 3×3 whisker magnifying glass across pixels looking for bright-to-dark edges.' },
      { title: '3. Keep strongest', start: 0.72, end: 1, caption: 'When the filter matches an edge, sparks fly! MaxPool keeps the loudest spark in each 2×2 corner.' },
    ],
  },
  'neural-network': {
    title: 'Team of Specialist Kittens',
    chapters: [
      { title: '1. Simple helpers', start: 0, end: 0.34, caption: 'One neuron alone can only draw one straight fence across the yard. Not enough for a spiral!' },
      { title: '2. Team up layers', start: 0.34, end: 0.7, caption: 'Layer 1 kittens draw simple lines. Layer 2 kittens mix those lines into corners, arcs, and swirling bends!' },
      { title: '3. Master plan', start: 0.7, end: 1, caption: 'Together, the whole cat squad trains round by round until every orange and blue dot sits on its cozy side.' },
    ],
  },
  digits: {
    title: 'Mochi Reads Handwritten Numbers',
    chapters: [
      { title: '1. Center the ink', start: 0, end: 0.32, caption: 'First Mochi slides your drawing right into the middle of a 28×28 grid so every stroke lands where she expects.' },
      { title: '2. Spot patterns', start: 0.32, end: 0.68, caption: '784 tiny pixels wake up hidden template neurons searching for top bars, loops, and slanted lines.' },
      { title: '3. Softmax vote!', start: 0.68, end: 1, caption: 'All 10 digit scores turn into friendly percentages adding up to 100%, and Mochi holds up the winner!' },
    ],
  },
  builder: {
    title: 'Mochi Builds a LEGO Brain',
    chapters: [
      { title: '1. Snap bricks', start: 0, end: 0.34, caption: 'Hard-hat Mochi stacks brain bricks: Conv finds shapes, Pool shrinks maps, Linear makes the final guess!' },
      { title: '2. Check sizes', start: 0.34, end: 0.7, caption: 'Wait! You can’t plug a 3-D photo stack straight into a flat Linear brick — snap a Flatten brick in between!' },
      { title: '3. Export recipe', start: 0.7, end: 1, caption: 'Once every brick fits tightly with zero shape errors, Mochi hands you real runnable PyTorch code!' },
    ],
  },
}

const smooth = (t: number) => t * t * (3 - 2 * t)
const clamp01 = (v: number) => Math.max(0, Math.min(1, v))

export function renderCatScene(
  ctx: CanvasRenderingContext2D,
  W: number,
  H: number,
  topic: StoryTopic,
  t: number,
  live: Record<string, number | string | boolean> = {},
) {
  // Warm storybook paper backdrop
  ctx.fillStyle = '#f6f1e6'
  ctx.fillRect(0, 0, W, H)

  // Subtle floor horizon strip
  ctx.fillStyle = '#ebe3d3'
  ctx.fillRect(0, H - 56, W, 56)
  ctx.strokeStyle = '#d7ccb6'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(0, H - 56)
  ctx.lineTo(W, H - 56)
  ctx.stroke()

  switch (topic) {
    case 'gradient-descent': {
      const lr = Number(live.lr ?? 0.2)
      const loss = Number(live.loss ?? 0.5)
      const overshoot = lr > 0.65
      // Valley curve
      const vy = (x: number) => {
        const u = (x - W / 2) / 280
        return H - 64 - 135 * u * u
      }
      ctx.strokeStyle = '#2d4039'
      ctx.lineWidth = 4
      ctx.beginPath()
      for (let x = 30; x <= W - 30; x += 6) {
        if (x === 30) ctx.moveTo(x, vy(x))
        else ctx.lineTo(x, vy(x))
      }
      ctx.stroke()
      drawSunbeam(ctx, W / 2, vy(W / 2) - 8, 56)
      ctx.fillStyle = INK_3
      ctx.font = '600 11px "Inter", sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText('Lowest error (warm sunbeam!)', W / 2, H - 22)

      let cx = 120
      let mood: 'curious' | 'happy' | 'dizzy' | 'sleeping' = 'curious'
      let facing: 1 | -1 = 1
      let bubble = 'Slope goes right →'
      if (overshoot) {
        const bounce = Math.sin(t * Math.PI * 5)
        cx = W / 2 + bounce * 210
        facing = Math.cos(t * Math.PI * 5) >= 0 ? 1 : -1
        mood = 'dizzy'
        bubble = 'Whoa! Too big a step!'
      } else if (t < 0.34) {
        cx = 130 + smooth(t / 0.34) * 65
        bubble = 'Floor tilts down →'
      } else if (t < 0.72) {
        const u = smooth((t - 0.34) / 0.38)
        cx = 195 + u * (W / 2 - 195)
        bubble = 'Stepping downhill…'
      } else {
        cx = W / 2
        mood = loss < 0.08 ? 'sleeping' : 'happy'
        bubble = loss < 0.08 ? 'Purrr… found bottom!' : 'Almost cozy!'
      }
      drawMochi(ctx, cx, vy(cx) - 24, { scale: 0.9, mood, facing, walkPhase: t * 18, t })
      drawBubble(ctx, cx, vy(cx) - 66, bubble)
      break
    }

    case 'linear-regression': {
      const deg = Number(live.degree ?? 3)
      const pts = [[120, 178], [190, 152], [260, 162], [330, 128], [410, 134], [490, 96], [560, 108]]
      ctx.strokeStyle = LINE; ctx.lineWidth = 1.6
      ctx.beginPath(); ctx.moveTo(85, 200); ctx.lineTo(615, 200); ctx.moveTo(85, 42); ctx.lineTo(85, 200); ctx.stroke()
      ctx.fillStyle = INK_2; ctx.font = '600 11px "Inter", sans-serif'
      ctx.fillText('Fish treats eaten →', 310, 224)
      ctx.fillText('Nap', 42, 118); ctx.fillText('hrs', 44, 132)

      // Fit line (or wild wiggle if deg >= 6)
      const drawT = clamp01((t - 0.25) / 0.45)
      if (drawT > 0) {
        ctx.strokeStyle = deg >= 6 ? CLASS_HEX[0] : INK
        ctx.lineWidth = 3
        ctx.beginPath()
        const endX = 100 + drawT * 490
        for (let x = 100; x <= endX; x += 6) {
          const base = 186 - (x - 100) * 0.17
          const wig = deg >= 6 || t > 0.72 ? Math.sin(x * 0.085 + (t > 0.72 ? t * 4 : 0)) * (deg >= 6 ? 24 : 18 * clamp01((t - 0.72) / 0.18)) : 0
          if (x === 100) ctx.moveTo(x, base + wig)
          else ctx.lineTo(x, base + wig)
        }
        ctx.stroke()
      }
      // Residual arrows
      if (t > 0.35 && t < 0.75) {
        ctx.strokeStyle = 'rgba(237,132,62,0.85)'; ctx.lineWidth = 2
        for (const [px, py] of pts) {
          const ly = 186 - (px - 100) * 0.17
          ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px, ly); ctx.stroke()
        }
      }
      for (const [px, py] of pts) {
        ctx.fillStyle = CLASS_HEX[1]; ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke()
      }
      drawFishTreat(ctx, 622, 198, 0.9)
      const mood = deg >= 6 || t > 0.75 ? 'dizzy' : 'happy'
      drawMochi(ctx, 635, 134, { scale: 0.85, mood, facing: -1, t })
      drawBubble(ctx, 590, 68, deg >= 6 || t > 0.75 ? 'Too wiggly! Overfit!' : 'Keep orange gaps tiny!')
      break
    }

    case 'logistic-regression': {
      // S-curve across canvas
      const sx = (u: number) => 110 + u * 500
      const sy = (u: number) => 205 - (1 / (1 + Math.exp(-(u * 10 - 5)))) * 145
      ctx.strokeStyle = LINE; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.moveTo(110, 132); ctx.lineTo(610, 132); ctx.stroke(); ctx.setLineDash([])
      ctx.strokeStyle = INK; ctx.lineWidth = 3.2
      ctx.beginPath()
      for (let i = 0; i <= 60; i++) {
        const u = i / 60
        if (i === 0) ctx.moveTo(sx(u), sy(u)); else ctx.lineTo(sx(u), sy(u))
      }
      ctx.stroke()

      const u = 0.08 + smooth(Math.sin(t * Math.PI * 0.98) * 0.9 + 0.05) * 0.84
      const pct = Math.round((1 / (1 + Math.exp(-(u * 10 - 5)))) * 100)
      const mx = sx(u)
      const my = sy(u)
      ctx.fillStyle = CLASS_HEX[0]; ctx.font = '600 11px "Inter", sans-serif'
      ctx.fillText('0% Purr (Grumpy)', 82, 232)
      ctx.fillStyle = CLASS_HEX[1]
      ctx.fillText('100% Purr (Bliss!)', 535, 232)
      drawMochi(ctx, mx, Math.max(76, my - 22), {
        scale: 0.82,
        mood: pct < 40 ? 'grumpy' : pct > 65 ? 'excited' : 'curious',
        walkPhase: t * 14,
        t,
      })
      drawBubble(ctx, mx, Math.max(38, my - 66), `${pct}% purr chance`)
      break
    }

    case 'knn': {
      const kShow = Math.max(1, Math.min(5, Number(live.k ?? 3)))
      const friends = [
        { x: 265, y: 120, c: 0, d: 95 },
        { x: 440, y: 112, c: 1, d: 105 },
        { x: 320, y: 185, c: 0, d: 120 },
        { x: 480, y: 182, c: 1, d: 150 },
        { x: 205, y: 182, c: 0, d: 170 },
      ]
      const cx = W / 2
      const cy = 140
      const rad = 40 + smooth(clamp01(t / 0.55)) * 125
      ctx.save()
      ctx.strokeStyle = ACCENT; ctx.lineWidth = 2; ctx.setLineDash([6, 5])
      ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.stroke()
      ctx.fillStyle = 'rgba(48,135,111,0.08)'; ctx.fill()
      ctx.restore()

      friends.forEach((f, idx) => {
        const inside = f.d <= rad && idx < kShow + 1
        if (inside) {
          ctx.strokeStyle = 'rgba(29,40,54,0.4)'; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3])
          ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(f.x, f.y); ctx.stroke(); ctx.setLineDash([])
        }
        drawMochi(ctx, f.x, f.y, {
          scale: 0.52,
          mood: inside ? 'excited' : 'curious',
          fur: f.c === 0 ? '#f5a962' : '#5aa6d8',
          stripe: f.c === 0 ? '#d97a32' : '#2f72a3',
          t: t + idx,
        })
      })
      drawMochi(ctx, cx, cy, { scale: 0.78, mood: 'curious', t, label: 'New yard?' })
      drawBubble(ctx, cx, 42, t < 0.35 ? 'Who lives nearby?' : `Asking my ${kShow} closest friends!`)
      break
    }

    case 'kmeans': {
      const toys = [
        [150, 128, 0], [185, 165, 0], [215, 118, 0],
        [340, 88, 1], [375, 112, 1], [320, 125, 1],
        [520, 130, 2], [560, 152, 2], [505, 168, 2],
      ]
      const basketsStart = [[240, 185], [350, 175], [460, 175]]
      const basketsEnd = [[183, 140], [345, 108], [528, 152]]
      const p = smooth(clamp01((t - 0.58) / 0.35))
      const colors = [CLASS_HEX[0], CLASS_HEX[1], CLASS_HEX[2]]
      const curB = basketsStart.map((s, i) => [s[0] + (basketsEnd[i][0] - s[0]) * p, s[1] + (basketsEnd[i][1] - s[1]) * p])

      if (t > 0.28) {
        ctx.save(); ctx.setLineDash([4, 4]); ctx.lineWidth = 1.6
        for (const [tx, ty, c] of toys) {
          ctx.strokeStyle = colors[c]
          ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(curB[c][0], curB[c][1]); ctx.stroke()
        }
        ctx.restore()
      }
      for (const [tx, ty, c] of toys) {
        drawYarnBall(ctx, tx, ty, 10, t > 0.28 ? colors[c] : '#98a3aa')
      }
      curB.forEach(([bx, by], i) => drawBasket(ctx, bx, by, colors[i], `B${i + 1}`))
      const mx = 120 + smooth(t) * 440
      drawMochi(ctx, mx, 212, { scale: 0.72, mood: t > 0.65 ? 'happy' : 'curious', walkPhase: t * 18, t })
      drawBubble(ctx, mx, 50, t < 0.3 ? '1. Drop empty baskets!' : t < 0.65 ? '2. Match toys to nearest basket!' : '3. Slide baskets to center!')
      break
    }

    case 'decision-tree': {
      // Mochi sorting salmon vs broccoli through a cute Y-branch box
      ctx.strokeStyle = INK; ctx.lineWidth = 2.4
      ctx.beginPath()
      ctx.moveTo(360, 74); ctx.lineTo(205, 165)
      ctx.moveTo(360, 74); ctx.lineTo(515, 165)
      ctx.stroke()
      drawBubble(ctx, 360, 62, 'Smells fishy? (x ≤ split)')
      ctx.fillStyle = 'rgba(237,132,62,0.16)'; ctx.strokeStyle = CLASS_HEX[0]; ctx.lineWidth = 2
      ctx.beginPath(); ctx.roundRect(120, 155, 170, 60, 10); ctx.fill(); ctx.stroke()
      ctx.fillStyle = 'rgba(59,156,112,0.16)'; ctx.strokeStyle = CLASS_HEX[2]
      ctx.beginPath(); ctx.roundRect(430, 155, 170, 60, 10); ctx.fill(); ctx.stroke()
      ctx.fillStyle = INK; ctx.font = '700 11px "Inter", sans-serif'; ctx.textAlign = 'center'
      ctx.fillText('YES → Yum Box (Gini 0)', 205, 174)
      ctx.fillText('NO → Veggie Box (Gini 0)', 515, 174)

      for (const fx of [160, 205, 248]) drawFishTreat(ctx, fx, 198, 0.72)
      for (const bx of [475, 515, 555]) drawBroccoli(ctx, bx, 198, 0.85)
      // Animated snack sliding down
      const slide = (t * 2) % 1
      if (t < 0.5) drawFishTreat(ctx, 360 - slide * 155, 76 + slide * 95, 0.9)
      else drawBroccoli(ctx, 360 + slide * 155, 76 + slide * 95, 1.0)
      drawMochi(ctx, 360, 180, { scale: 0.78, mood: 'happy', t })
      break
    }

    case 'svm': {
      const rbf = live.kernel === 'rbf'
      if (rbf || t > 0.68) {
        // Protective circular safety ring
        ctx.fillStyle = 'rgba(237,132,62,0.14)'
        ctx.beginPath(); ctx.arc(W / 2, 132, 74, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = INK; ctx.lineWidth = 3
        ctx.beginPath(); ctx.arc(W / 2, 132, 74, 0, Math.PI * 2); ctx.stroke()
        ctx.strokeStyle = 'rgba(29,40,54,0.45)'; ctx.setLineDash([5, 5]); ctx.lineWidth = 1.6
        ctx.beginPath(); ctx.arc(W / 2, 132, 92, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([])
        drawMochi(ctx, W / 2, 135, { scale: 0.72, mood: 'happy', t })
        for (const [bx, by] of [[180, 96], [190, 175], [535, 96], [525, 175]]) {
          drawYarnBall(ctx, bx, by, 10, CLASS_HEX[1])
        }
        drawBubble(ctx, W / 2, 34, 'RBF kernel bends the rope into a ring!')
      } else {
        // Widest street between cats and dogs
        const halfW = 24 + smooth(clamp01((t - 0.15) / 0.45)) * 56
        ctx.fillStyle = 'rgba(48,135,111,0.12)'
        ctx.fillRect(W / 2 - halfW, 30, halfW * 2, H - 86)
        ctx.strokeStyle = INK; ctx.lineWidth = 3
        ctx.beginPath(); ctx.moveTo(W / 2, 30); ctx.lineTo(W / 2, H - 56); ctx.stroke()
        ctx.setLineDash([6, 5]); ctx.strokeStyle = 'rgba(29,40,54,0.5)'; ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(W / 2 - halfW, 30); ctx.lineTo(W / 2 - halfW, H - 56)
        ctx.moveTo(W / 2 + halfW, 30); ctx.lineTo(W / 2 + halfW, H - 56)
        ctx.stroke(); ctx.setLineDash([])
        drawMochi(ctx, W / 2 - halfW - 36, 138, { scale: 0.72, mood: 'happy', t, label: 'Support!' })
        drawMochi(ctx, 130, 145, { scale: 0.56, mood: 'sleeping', t })
        drawMochi(ctx, W / 2 + halfW + 36, 138, { scale: 0.72, mood: 'curious', facing: -1, fur: '#5aa6d8', stripe: '#2f72a3', t, label: 'Support!' })
        drawMochi(ctx, 595, 145, { scale: 0.56, mood: 'happy', facing: -1, fur: '#5aa6d8', stripe: '#2f72a3', t })
        drawBubble(ctx, W / 2, 36, 'Push walls wide — front row holds the rope!')
      }
      break
    }

    case 'naive-bayes': {
      // Mystery bag + Detective Mochi multiplying clues
      ctx.fillStyle = '#c89b6e'; ctx.strokeStyle = INK; ctx.lineWidth = 2.2
      ctx.beginPath(); ctx.roundRect(140, 112, 92, 96, 14); ctx.fill(); ctx.stroke()
      ctx.fillStyle = '#fff'; ctx.font = '700 32px "Fraunces", serif'; ctx.textAlign = 'center'
      ctx.fillText('?', 186, 172)

      drawMochi(ctx, 310, 165, { scale: 0.9, mood: 'detective', facing: -1, hat: 'detective', magnifyingGlass: true, t })

      const cards = [
        { x: 430, label: 'Prior', val: '50%', c: CLASS_HEX[0] },
        { x: 525, label: 'Smell', val: 'Fishy!', c: CLASS_HEX[1] },
        { x: 620, label: 'Result', val: '94%!', c: ACCENT },
      ]
      cards.forEach((cd, i) => {
        if (t < i * 0.25) return
        ctx.fillStyle = '#fffdf9'; ctx.strokeStyle = cd.c; ctx.lineWidth = 2.2
        ctx.beginPath(); ctx.roundRect(cd.x - 38, 108, 76, 62, 10); ctx.fill(); ctx.stroke()
        ctx.fillStyle = INK_3; ctx.font = '600 10px "Inter", sans-serif'
        ctx.fillText(cd.label, cd.x, 128)
        ctx.fillStyle = INK; ctx.font = '700 14px "JetBrains Mono", monospace'
        ctx.fillText(cd.val, cd.x, 152)
        if (i < 2) {
          ctx.fillStyle = INK_2; ctx.font = '700 18px sans-serif'
          ctx.fillText(i === 0 ? '×' : '=', cd.x + 48, 146)
        }
      })
      drawFishTreat(ctx, 620, 200, 0.85)
      drawBubble(ctx, 360, 52, 'Multiply starting odds × each clue!')
      break
    }

    case 'pca': {
      const ang = -0.35 + (t < 0.65 ? Math.sin(t * Math.PI * 2.2) * 0.45 : 0)
      const cx = 365; const cy = 126
      const dx = Math.cos(ang); const dy = Math.sin(ang)
      ctx.strokeStyle = ACCENT; ctx.lineWidth = 3.2
      ctx.beginPath(); ctx.moveTo(cx - dx * 200, cy - dy * 200); ctx.lineTo(cx + dx * 200, cy + dy * 200); ctx.stroke()
      const balls = [[-110, 42], [-65, 16], [-18, 22], [30, -14], [78, -28], [120, -45]]
      for (const [bx, by] of balls) {
        const x = cx + bx; const y = cy + by
        const dot = bx * dx + by * dy
        const px = cx + dot * dx; const py = cy + dot * dy
        ctx.strokeStyle = 'rgba(237,132,62,0.75)'; ctx.lineWidth = 1.6
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(px, py); ctx.stroke()
        drawYarnBall(ctx, x, y, 7, CLASS_HEX[1])
        ctx.fillStyle = ACCENT; ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill()
      }
      drawMochi(ctx, 110, 174, { scale: 0.8, mood: 'curious', t })
      drawBubble(ctx, 360, 40, t > 0.65 ? 'PC1: widest shadow, shortest drop lines!' : 'Spinning the flashlight for best shadows…')
      break
    }

    case 'backprop': {
      const loss = Number(live.loss ?? 0.15)
      const bwd = t >= 0.34 && t < 0.72
      const caught = t >= 0.72 || loss < 0.015
      // Wire network between Mochi and fish
      const xs = [190, 355, 515]
      ctx.strokeStyle = bwd ? CLASS_HEX[0] : CLASS_HEX[1]
      ctx.lineWidth = 2.8
      ctx.setLineDash(bwd ? [6, 5] : [])
      ctx.beginPath()
      ctx.moveTo(xs[0], 145); ctx.lineTo(xs[1], 102); ctx.lineTo(xs[2], 145)
      ctx.moveTo(xs[0], 145); ctx.lineTo(xs[1], 188); ctx.lineTo(xs[2], 145)
      ctx.stroke(); ctx.setLineDash([])
      // Traveling signal pulse
      const u = bwd ? 1 - ((t - 0.34) / 0.38) : (t / 0.34) % 1
      if (!caught) {
        const px = xs[0] + u * (xs[2] - xs[0])
        ctx.fillStyle = bwd ? CLASS_HEX[0] : CLASS_HEX[1]
        ctx.beginPath(); ctx.arc(px, 145 + Math.sin(u * Math.PI) * -43, 7, 0, Math.PI * 2); ctx.fill()
      }
      for (const [nx, ny, lbl] of [[xs[1], 102, 'h₁'], [xs[1], 188, 'h₂'], [xs[2], 145, 'ŷ']] as const) {
        ctx.fillStyle = '#fffdf9'; ctx.strokeStyle = INK; ctx.lineWidth = 2
        ctx.beginPath(); ctx.arc(nx, ny, 19, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
        ctx.fillStyle = INK; ctx.font = '700 11px "JetBrains Mono", monospace'; ctx.textAlign = 'center'
        ctx.fillText(lbl, nx, ny + 4)
      }
      // Dangling fish
      const fishX = 615
      const fishY = caught ? 148 : 88
      ctx.strokeStyle = INK_3; ctx.lineWidth = 1.6
      ctx.beginPath(); ctx.moveTo(fishX, 20); ctx.lineTo(fishX, fishY); ctx.stroke()
      drawFishTreat(ctx, fishX, fishY, 1.15)
      if (caught) drawSpark(ctx, fishX - 18, fishY - 18, '#f2be42', 8)
      drawMochi(ctx, caught ? 558 : 115, caught ? 156 : 165, {
        scale: 0.88,
        mood: caught ? 'excited' : bwd ? 'curious' : 'happy',
        t,
      })
      drawBubble(ctx, 355, 40, caught ? 'Wires adjusted — CHOMP! Caught fish!' : bwd ? '← Sending blame sparks backward!' : 'Forward signal → jump height guess…')
      break
    }

    case 'activations-conv': {
      const convMode = live.tab === 'conv' || t >= 0.36
      if (convMode) {
        // Giant pixel grid + Mochi sliding 3×3 magnifying glass
        const ox = 155; const oy = 48; const sz = 30
        const grid = [
          [0, 1, 1, 1, 0],
          [0, 0, 0, 1, 0],
          [0, 0, 1, 0, 0],
          [0, 1, 0, 0, 0],
          [0, 1, 0, 0, 0],
        ]
        for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
          ctx.fillStyle = grid[r][c] ? INK : '#fffdf9'
          ctx.fillRect(ox + c * sz, oy + r * sz, sz - 2, sz - 2)
          ctx.strokeStyle = '#ddd6ca'; ctx.strokeRect(ox + c * sz, oy + r * sz, sz - 2, sz - 2)
        }
        const scan = Math.floor(t * 9) % 9
        const wr = Math.floor(scan / 3); const wc = scan % 3
        ctx.strokeStyle = CLASS_HEX[0]; ctx.lineWidth = 3.5
        ctx.strokeRect(ox + wc * sz - 1, oy + wr * sz - 1, sz * 3, sz * 3)
        drawMochi(ctx, 430, 152, { scale: 0.9, mood: 'detective', facing: -1, magnifyingGlass: true, t })
        drawSpark(ctx, ox + (wc + 1.5) * sz, oy + (wr + 1.5) * sz, '#f2be42', 9)
        drawBubble(ctx, 465, 58, '3×3 whisker lens hunting edges!')
      } else {
        // Riding sigmoid hill
        const sx = (u: number) => 110 + u * 500
        const sy = (u: number) => 196 - (1 / (1 + Math.exp(-(u * 10 - 5)))) * 124
        ctx.strokeStyle = CLASS_HEX[1]; ctx.lineWidth = 3
        ctx.beginPath()
        for (let i = 0; i <= 60; i++) {
          const u = i / 60
          if (i === 0) ctx.moveTo(sx(u), sy(u)); else ctx.lineTo(sx(u), sy(u))
        }
        ctx.stroke()
        const u = clamp01(t / 0.36)
        const mx = sx(u); const my = sy(u)
        const flat = u < 0.2 || u > 0.8
        drawMochi(ctx, mx, my - 24, { scale: 0.78, mood: flat ? 'sleeping' : 'excited', t })
        drawBubble(ctx, 360, 44, flat ? 'Flat tail = sleepy zero slope!' : 'Steep middle = fast learning!')
      }
      break
    }

    case 'neural-network': {
      const acc = Number(live.acc ?? 0.82)
      const kittens = [
        { x: 145, y: 155, fur: '#f5a962', lbl: 'Line 1' },
        { x: 265, y: 155, fur: '#5aa6d8', lbl: 'Line 2' },
        { x: 385, y: 155, fur: '#5cb58c', lbl: 'Curve!' },
      ]
      kittens.forEach((k, i) => {
        ctx.strokeStyle = 'rgba(29,40,54,0.22)'; ctx.lineWidth = 2
        ctx.beginPath(); ctx.moveTo(k.x + 28, k.y); ctx.lineTo(540, 145); ctx.stroke()
        drawMochi(ctx, k.x, k.y, { scale: 0.62, mood: 'happy', fur: k.fur, stripe: '#1d2836', t: t + i, label: k.lbl })
      })
      drawMochi(ctx, 560, 145, { scale: 0.92, mood: acc >= 0.88 ? 'excited' : 'curious', t, label: 'Boss Mochi' })
      drawBubble(ctx, 360, 42, 'Helper kittens combine simple lines into spirals!')
      break
    }

    case 'digits': {
      const digit = String(live.digit ?? '7')
      // Black drawing box
      ctx.fillStyle = '#11161d'; ctx.beginPath(); ctx.roundRect(120, 62, 130, 130, 12); ctx.fill()
      ctx.fillStyle = '#fff'; ctx.font = '700 84px "Fraunces", serif'; ctx.textAlign = 'center'
      ctx.fillText(digit, 185, 155)
      // Arrows through brain layers
      ctx.strokeStyle = ACCENT; ctx.lineWidth = 3; ctx.setLineDash([6, 4])
      ctx.beginPath(); ctx.moveTo(265, 127); ctx.lineTo(395, 127); ctx.stroke(); ctx.setLineDash([])
      ctx.fillStyle = '#fffdf9'; ctx.strokeStyle = INK; ctx.lineWidth = 2
      ctx.beginPath(); ctx.roundRect(300, 96, 72, 62, 10); ctx.fill(); ctx.stroke()
      ctx.fillStyle = INK; ctx.font = '700 11px "Inter", sans-serif'
      ctx.fillText('784 px', 336, 124); ctx.fillText('→ 10 odds', 336, 140)
      drawMochi(ctx, 470, 156, { scale: 0.92, mood: 'excited', t })
      // Winner sign
      ctx.fillStyle = ACCENT; ctx.beginPath(); ctx.roundRect(545, 76, 74, 62, 10); ctx.fill()
      ctx.fillStyle = '#fff'; ctx.font = '700 32px "JetBrains Mono", monospace'
      ctx.fillText(digit, 582, 118)
      drawBubble(ctx, 475, 44, `Aha! That looks like a ${digit}!`)
      break
    }

    case 'builder': {
      const hasErr = Boolean(live.hasErrors)
      const bricks = [
        { x: 140, w: 66, h: 52, c: '#d4ddd9', lbl: 'Photo' },
        { x: 230, w: 66, h: 56, c: CLASS_HEX[1], lbl: 'Conv' },
        { x: 320, w: 66, h: 42, c: ACCENT, lbl: 'Pool' },
        { x: 410, w: 66, h: 36, c: '#f2be42', lbl: 'Flat' },
        { x: 500, w: 66, h: 30, c: CLASS_HEX[0], lbl: 'Linear' },
      ]
      // Conveyor line
      ctx.strokeStyle = INK_3; ctx.lineWidth = 3
      ctx.beginPath(); ctx.moveTo(90, 184); ctx.lineTo(630, 184); ctx.stroke()
      bricks.forEach((b, i) => {
        const drop = clamp01((t - i * 0.14) / 0.18)
        const by = 184 - b.h - (1 - drop) * 70
        ctx.fillStyle = hasErr && i === 4 ? '#d9483b' : b.c
        ctx.strokeStyle = INK; ctx.lineWidth = 2
        ctx.beginPath(); ctx.roundRect(b.x, by, b.w, b.h, 7); ctx.fill(); ctx.stroke()
        ctx.fillStyle = i === 0 || i === 3 ? INK : '#fff'
        ctx.font = '700 11px "Inter", sans-serif'; ctx.textAlign = 'center'
        ctx.fillText(b.lbl, b.x + b.w / 2, by + b.h / 2 + 4)
      })
      drawMochi(ctx, 632, 152, { scale: 0.85, mood: hasErr ? 'dizzy' : 'happy', facing: -1, hat: 'hardhat', t })
      drawBubble(ctx, 360, 44, hasErr ? 'Bonk! Shape mismatch — add Flatten!' : 'Every brick fits → PyTorch code ready!')
      break
    }
  }
}
