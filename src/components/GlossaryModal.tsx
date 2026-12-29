import { useMemo, useState } from 'react'
import './GlossaryModal.css'

type GlCat = 'All' | 'Basics' | 'Math Symbols' | 'Neural Nets'

interface GlossaryEntry {
  term: string
  cat: Exclude<GlCat, 'All'>
  plain: string
  mochi: string
}

const ENTRIES: GlossaryEntry[] = [
  { term: 'Loss / Error (L or J)', cat: 'Basics', plain: 'A score for how wrong the model’s guess is. Smaller means better!', mochi: 'How many centimeters Mochi missed the dangling fish treat.' },
  { term: 'Gradient (∇f or ∂L/∂w)', cat: 'Math Symbols', plain: 'Which way the hill goes UP, and how steep it is. We walk the opposite way to go DOWN.', mochi: 'The tilt under Mochi’s paws telling her which way rolls toward the sunbeam.' },
  { term: 'Learning Rate (η)', cat: 'Basics', plain: 'How big a step the model takes each time it adjusts itself.', mochi: 'Mochi’s paw step size — too small = snail crawl, too big = cartoon overshoot!' },
  { term: 'Overfitting', cat: 'Basics', plain: 'Memorizing weird noise in practice examples instead of learning the real pattern.', mochi: 'Thinking every cat snack arrives at 3:14 PM just because it happened once on Tuesday.' },
  { term: 'Underfitting', cat: 'Basics', plain: 'A rule that is way too simple to match the real pattern.', mochi: 'Drawing a single straight line through a curvy rollercoaster of fish snacks.' },
  { term: 'Regularization (L1 / L2 / C)', cat: 'Basics', plain: 'A gentle leash that keeps the model from making extreme, wiggly guesses.', mochi: 'Reminding Mochi to keep her curve calm instead of chasing every stray crumb.' },
  { term: 'Train vs Test Data', cat: 'Basics', plain: 'Study flashcards (train) vs the surprise quiz (test) to check if learning was real.', mochi: 'Practicing in the backyard before visiting a brand-new park.' },
  { term: 'Epoch', cat: 'Basics', plain: 'One full lap through all the practice examples.', mochi: 'One complete round of sniffing every snack in the treat jar.' },
  { term: 'Batch Size', cat: 'Basics', plain: 'How many examples the model looks at before tweaking its weights once.', mochi: 'Checking 20 snacks at a time before updating Mochi’s taste rules.' },
  { term: 'Weight (w) & Bias (b)', cat: 'Math Symbols', plain: 'Weight decides how much a clue matters. Bias shifts the starting score up or down.', mochi: 'How strongly Mochi trusts "fish smell" (weight), plus her natural hunger (bias).' },
  { term: 'Sigmoid (σ)', cat: 'Math Symbols', plain: 'An S-shaped squeezer that turns ANY score from −∞ to +∞ into a chance between 0% and 100%.', mochi: 'A mood meter going smoothly from 0% grumpy to 100% purring.' },
  { term: 'Logit (z)', cat: 'Math Symbols', plain: 'The raw, un-squeezed score before turning it into a percentage.', mochi: 'Mochi’s raw excitement number before checking the 0–100% mood meter.' },
  { term: 'Cross-Entropy', cat: 'Basics', plain: 'An "oops!" score that punishes you extra loudly when you’re 99% sure and wrong.', mochi: 'Mochi gasping in shock when a "guaranteed fish" turns out to be broccoli.' },
  { term: 'Residuals', cat: 'Math Symbols', plain: 'The vertical gap between a real data dot and your guessed line.', mochi: 'The little orange error arrow showing how far Mochi’s guess missed today’s nap.' },
  { term: 'R² (R-squared)', cat: 'Math Symbols', plain: 'Score from 0 to 1 showing how much better your line is than just guessing the average.', mochi: '1.0 = Mochi predicted every single nap to the minute!' },
  { term: 'Centroid (μ)', cat: 'Math Symbols', plain: 'The middle point (average spot) of a group of dots.', mochi: 'The cozy center of each toy basket in K-Means.' },
  { term: 'Inertia / WCSS', cat: 'Math Symbols', plain: 'Total squared distance from every dot to its group’s middle point.', mochi: 'How messy the living room is — lower means toys sit tightly near their baskets!' },
  { term: 'Gini Impurity / Entropy', cat: 'Basics', plain: 'How mixed-up a box is. 0 = totally pure (one label only). High = mixed salad!', mochi: 'A box with 100% salmon treats has Gini = 0. Half broccoli = messy!' },
  { term: 'Support Vectors', cat: 'Basics', plain: 'The few closest points sitting right on the edge that actually hold up the border.', mochi: 'The brave front-row cats holding the safety hallway ropes.' },
  { term: 'Kernel / RBF (γ)', cat: 'Basics', plain: 'A similarity trick that lets straight-line math wrap around circles and moons.', mochi: 'Measuring how cozy-close two yard spots feel so ropes can bend into rings.' },
  { term: 'Prior & Posterior', cat: 'Math Symbols', plain: 'Prior = starting odds before clues. Posterior = updated odds AFTER seeing clues.', mochi: 'Before sniffing the bag (prior) vs after smelling fish (posterior)!' },
  { term: 'Variance & Covariance (Σ)', cat: 'Math Symbols', plain: 'Variance = how spread out dots are. Covariance = whether two clues wiggle together.', mochi: 'Whether bigger fish meals and longer naps rise together.' },
  { term: 'Eigenvalue (λ)', cat: 'Math Symbols', plain: 'How much spread lives along one of PCA’s tilted shadow directions.', mochi: 'How wide the yarn-ball shadow stretches on the wall!' },
  { term: 'Backpropagation', cat: 'Neural Nets', plain: 'Passing blame backward from the final mistake so every wire knows how to improve.', mochi: 'After missing a fish, tracing backward through Mochi’s brain wires to tune her jump.' },
  { term: 'Chain Rule (∂L/∂w)', cat: 'Math Symbols', plain: 'Multiply the blame arriving from ahead by this step’s own tiny slope.', mochi: 'If wire A made neuron B wiggle 2× and B caused 3× error, A gets 2×3 = 6× blame!' },
  { term: 'Activation (ReLU, Tanh, GELU)', cat: 'Neural Nets', plain: 'A curve inside each neuron that lets networks bend lines into spirals and faces.', mochi: 'A dimmer switch deciding how loudly each tiny brain helper speaks up.' },
  { term: 'Dead ReLU & Vanishing Gradient', cat: 'Neural Nets', plain: 'When a neuron’s slope becomes 0 (or near 0), blame can’t slip back — learning freezes!', mochi: 'A sleepy neuron ignoring the blame phone call so earlier wires never hear the news.' },
  { term: 'Softmax', cat: 'Neural Nets', plain: 'Turns a bunch of raw scores into nice percentages that add up to 100%.', mochi: 'Mochi turning 10 raw digit vibes into "88% sure it’s a 7!"' },
  { term: 'Convolution Kernel (CNN)', cat: 'Neural Nets', plain: 'A tiny 3×3 pattern-spotting grid slid across an image to detect edges and corners.', mochi: 'Mochi sliding a whisker magnifying glass pixel-by-pixel looking for stripes!' },
  { term: 'Max Pooling', cat: 'Neural Nets', plain: 'Shrinks a picture by keeping only the strongest signal inside each small 2×2 patch.', mochi: 'Asking each 2×2 room corner: "Did ANYONE spot a fish edge here? Keep the loudest!"' },
  { term: 'Tensor Shape [N, C, H, W]', cat: 'Neural Nets', plain: 'The dimensions of a data box: batch size N, channels C, height H, width W.', mochi: 'A stack of N photos, each with C color sheets that are H tall and W wide.' },
  { term: 'Dropout', cat: 'Neural Nets', plain: 'Randomly napping a few neurons during practice so no single neuron gets lazy.', mochi: 'Asking random helper kittens to close their eyes so everyone learns the job!' },
]

export function GlossaryModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [query, setQuery] = useState('')
  const [cat, setCat] = useState<GlCat>('All')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return ENTRIES.filter((e) => {
      if (cat !== 'All' && e.cat !== cat) return false
      if (!q) return true
      return (
        e.term.toLowerCase().includes(q) ||
        e.plain.toLowerCase().includes(q) ||
        e.mochi.toLowerCase().includes(q)
      )
    })
  }, [query, cat])

  if (!open) return null

  return (
    <div className="gl-backdrop" role="dialog" aria-modal="true" aria-label="Plain-English ML Word Guide" onClick={onClose}>
      <div className="gl-modal" onClick={(e) => e.stopPropagation()}>
        <div className="gl-head">
          <div>
            <h2>📖 Plain-English ML Word Guide</h2>
            <p className="muted" style={{ margin: '2px 0 0', fontSize: '0.84rem' }}>
              Every scary math & AI word translated into everyday English with a Mochi example.
            </p>
          </div>
          <button type="button" className="btn btn-sm" id="glossary-close" onClick={onClose}>
            Close
          </button>
        </div>

        <div className="gl-search-bar">
          <input
            type="search"
            id="glossary-search"
            className="gl-input"
            placeholder="Search a word (e.g. gradient, sigmoid, epoch, tensor…)"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
          />
          <div className="control-row">
            {(['All', 'Basics', 'Math Symbols', 'Neural Nets'] as GlCat[]).map((c) => (
              <button
                key={c}
                type="button"
                className={`btn btn-sm ${cat === c ? 'btn-primary' : ''}`}
                onClick={() => setCat(c)}
              >
                {c}
              </button>
            ))}
          </div>
        </div>

        <div className="gl-list">
          {filtered.map((e) => (
            <div key={e.term} className="gl-card">
              <div className="gl-term-row">
                <span className="gl-term">{e.term}</span>
                <span className="gl-cat">{e.cat}</span>
              </div>
              <p className="gl-plain">{e.plain}</p>
              <div className="gl-cat-ex">🐱 {e.mochi}</div>
            </div>
          ))}
          {filtered.length === 0 && (
            <p className="muted" style={{ gridColumn: '1 / -1', textAlign: 'center', padding: 24 }}>
              No word matched “{query}”. Try searching for <em>gradient</em>, <em>loss</em>, or <em>kernel</em>.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}
