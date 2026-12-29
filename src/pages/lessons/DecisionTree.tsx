import { useEffect, useMemo, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula, M } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { CatStoryPlayer } from '../../components/CatStoryPlayer'
import { LessonNav, StoryCheck } from '../../components/StoryCheck'
import { Callout, Legend, Panel, Segmented, Select, Slider, Stat } from '../../components/ui'
import { PlayIcon, ShuffleIcon } from '../../components/icons'
import { CLASS_HEX, INK, INK_2, INK_3, LINE, classTint, mix, type RGB } from '../../lib/colors'
import { DATASET_LABELS, makeClassification, trainTestSplit, type ClassificationDataset } from '../../lib/datasets'
import {
  buildDecisionTree,
  countLeaves,
  predictLeaf,
  treeAccuracy,
  treeDepth,
  type SplitCriterion,
  type TreeNode,
} from '../../lib/models/decisionTree'
import { randomSeed } from '../../lib/rng'
import './DecisionTree.css'

interface PlacedNode {
  node: TreeNode
  x: number
  y: number
  parent?: { x: number; y: number; side: 'L' | 'R' }
}

function layoutTree(root: TreeNode): { nodes: PlacedNode[]; width: number; height: number } {
  const leafCount = countLeaves(root)
  const depth = treeDepth(root)
  const nodeW = 104
  const xGap = Math.max(116, Math.min(148, 860 / Math.max(1, leafCount)))
  const yGap = 86
  const padX = 64
  const padY = 44

  let nextLeaf = 0
  const placed: PlacedNode[] = []

  function place(node: TreeNode, parent?: { x: number; y: number; side: 'L' | 'R' }): number {
    const y = padY + node.depth * yGap
    let x: number
    if (!node.left || !node.right) {
      x = padX + nextLeaf * xGap
      nextLeaf++
    } else {
      const lx = place(node.left, { x: 0, y, side: 'L' })
      const rx = place(node.right, { x: 0, y, side: 'R' })
      x = 0.5 * (lx + rx)
    }
    placed.push({ node, x, y, parent })
    return x
  }

  place(root)
  // Fill in actual parent coordinates now that all nodes are placed.
  const byId = new Map<number, PlacedNode>()
  for (const p of placed) byId.set(p.node.id, p)
  const withEdges: PlacedNode[] = []
  function collect(node: TreeNode, parentNode?: PlacedNode, side?: 'L' | 'R') {
    const cur = byId.get(node.id)!
    withEdges.push({
      node,
      x: cur.x,
      y: cur.y,
      parent: parentNode && side ? { x: parentNode.x, y: parentNode.y, side } : undefined,
    })
    if (node.left) collect(node.left, cur, 'L')
    if (node.right) collect(node.right, cur, 'R')
  }
  collect(root)

  const width = Math.max(680, padX * 2 + Math.max(0, leafCount - 1) * xGap + nodeW * 0.4)
  const height = Math.max(170, padY * 2 + depth * yGap + 34)
  return { nodes: withEdges, width, height }
}

function collectNodesById(root: TreeNode): Map<number, TreeNode> {
  const m = new Map<number, TreeNode>()
  const walk = (n: TreeNode) => {
    m.set(n.id, n)
    if (n.left) walk(n.left)
    if (n.right) walk(n.right)
  }
  walk(root)
  return m
}

function collectSplits(node: TreeNode, out: TreeNode[] = []): TreeNode[] {
  if (node.feature && node.threshold !== undefined) {
    out.push(node)
    if (node.left) collectSplits(node.left, out)
    if (node.right) collectSplits(node.right, out)
  }
  return out
}

export default function DecisionTree() {
  const [dataset, setDataset] = useState<ClassificationDataset>('moons')
  const [noise, setNoise] = useState(0.22)
  const [seed, setSeed] = useState(8)
  const [maxDepth, setMaxDepth] = useState(3)
  const [minLeaf, setMinLeaf] = useState(4)
  const [criterion, setCriterion] = useState<SplitCriterion>('gini')
  const [hoveredId, setHoveredId] = useState<number | null>(null)
  const [growing, setGrowing] = useState(false)

  useEffect(() => {
    if (!growing) return
    const timer = window.setInterval(() => {
      setMaxDepth((d) => {
        if (d >= 6) {
          setGrowing(false)
          return d
        }
        return d + 1
      })
    }, 650)
    return () => window.clearInterval(timer)
  }, [growing])

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 220, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const nClasses = dataset === 'gaussian3' ? 3 : 2

  const tree = useMemo(
    () => buildDecisionTree(train, { criterion, maxDepth, minSamplesLeaf: minLeaf, nClasses, domain: [-6, 6] }),
    [train, criterion, maxDepth, minLeaf, nClasses],
  )
  const nodeMap = useMemo(() => collectNodesById(tree), [tree])
  const splits = useMemo(() => collectSplits(tree), [tree])
  const diagram = useMemo(() => layoutTree(tree), [tree])
  const hoveredNode = hoveredId !== null ? nodeMap.get(hoveredId) ?? null : null

  const trainAcc = useMemo(() => treeAccuracy(tree, train), [tree, train])
  const testAcc = useMemo(() => treeAccuracy(tree, test), [tree, test])
  const leaves = useMemo(() => countLeaves(tree), [tree])
  const actualDepth = useMemo(() => treeDepth(tree), [tree])

  const background = useMemo(
    () => (x: number, y: number): RGB => {
      const leaf = predictLeaf(tree, x, y)
      const strength = 0.2 + 0.35 * Math.max(0, (leaf.confidence - 1 / nClasses) / (1 - 1 / nClasses))
      return mix([247, 244, 238], classTint(leaf.prediction, 0.65), strength)
    },
    [tree, nClasses],
  )

  return (
    <LessonLayout
      title="Decision Trees"
      lede="Mochi sorts salmon treats from broccoli by playing twenty questions! Each Yes/No cut slices the board into cleaner, purer snack boxes."
      story={
        <CatStoryPlayer
          topic="decision-tree"
          live={{ depth: actualDepth, leaves }}
          liveBadge={`${actualDepth} question layers · ${leaves} snack boxes`}
        />
      }
      visual={
        <>
          <Plot2D
            id="tree-plot"
            points={[...train, ...test]}
            background={background}
            backgroundResolution={84}
            smoothBackground={false}
            pointStyle={(_p, i) => (i >= train.length ? { hollow: true, radius: 4 } : {})}
            draw={(ctx, v) => {
              ctx.save()
              ctx.strokeStyle = 'rgba(29, 40, 54, 0.55)'
              ctx.lineWidth = 1.6
              ctx.beginPath()
              for (const s of splits) {
                if (s.feature === 'x' && s.threshold !== undefined) {
                  ctx.moveTo(v.px(s.threshold), v.py(s.bounds.yMin))
                  ctx.lineTo(v.px(s.threshold), v.py(s.bounds.yMax))
                } else if (s.feature === 'y' && s.threshold !== undefined) {
                  ctx.moveTo(v.px(s.bounds.xMin), v.py(s.threshold))
                  ctx.lineTo(v.px(s.bounds.xMax), v.py(s.threshold))
                }
              }
              ctx.stroke()
              ctx.restore()
            }}
            drawOver={(ctx, v) => {
              if (!hoveredNode) return
              const b = hoveredNode.bounds
              const x = v.px(b.xMin)
              const y = v.py(b.yMax)
              const w = v.px(b.xMax) - x
              const h = v.py(b.yMin) - y
              ctx.save()
              ctx.fillStyle = 'rgba(48, 135, 111, 0.14)'
              ctx.fillRect(x, y, w, h)
              ctx.strokeStyle = INK
              ctx.lineWidth = 2.6
              ctx.setLineDash([6, 4])
              ctx.strokeRect(x, y, w, h)
              ctx.restore()
            }}
            hint="Hover a node in the tree diagram below to highlight its box"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class A (train)' },
              { color: CLASS_HEX[1], label: 'Class B (train)' },
              ...(nClasses > 2 ? [{ color: CLASS_HEX[2], label: 'Class C (train)' }] : []),
              { color: '#7f8993', label: 'Test points (hollow)', hollow: true },
            ]}
          />
          {(() => {
            const focus = hoveredNode ?? tree
            const gain = focus.left && focus.right
              ? focus.impurity - (focus.left.total / focus.total) * focus.left.impurity - (focus.right.total / focus.total) * focus.right.impurity
              : null
            return (
              <div style={{ marginTop: 10, padding: '10px 12px', borderRadius: 'var(--r-md)', background: 'var(--paper)', border: '1px solid var(--line)', fontSize: '0.8rem' }}>
                <div className="field-label" style={{ marginBottom: 4 }}>
                  <span>{hoveredNode ? `Inspecting node #${focus.id}` : 'Root split summary'}</span>
                  <span className="mono">{criterion === 'gini' ? 'Gini' : 'Entropy'} = {focus.impurity.toFixed(3)}</span>
                </div>
                {focus.left && focus.right && focus.feature ? (
                  <div className="muted mono" style={{ fontSize: '0.75rem' }}>
                    {focus.feature} ≤ {focus.threshold?.toFixed(2)} → Left (n={focus.left.total}, I={focus.left.impurity.toFixed(2)}) · Right (n={focus.right.total}, I={focus.right.impurity.toFixed(2)}) · ΔGain = {(gain ?? 0).toFixed(3)}
                  </div>
                ) : (
                  <div className="muted mono" style={{ fontSize: '0.75rem' }}>
                    Leaf node · Class {'ABC'[focus.prediction]} · n = {focus.total} ({(focus.confidence * 100).toFixed(0)}% pure)
                  </div>
                )}
              </div>
            )
          })()}
        </>
      }
      controls={
        <>
          <Select
            id="tree-dataset"
            label="Dataset"
            value={dataset}
            options={(Object.keys(DATASET_LABELS) as ClassificationDataset[]).map((d) => ({ value: d, label: DATASET_LABELS[d] }))}
            onChange={(d) => {
              setDataset(d)
              setHoveredId(null)
            }}
          />
          <Slider id="tree-noise" label="Noise" value={noise} min={0} max={0.75} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Slider
            id="tree-depth"
            label="Max depth"
            value={maxDepth}
            min={1}
            max={6}
            step={1}
            onChange={(d) => {
              setGrowing(false)
              setMaxDepth(d)
            }}
            help="Higher depth creates finer rectangles and risks over-fitting."
          />
          <Slider id="tree-minleaf" label="Min samples / leaf" value={minLeaf} min={1} max={20} step={1} onChange={setMinLeaf} />
          <Segmented
            id="tree-criterion"
            label="Impurity criterion"
            value={criterion}
            options={[
              { value: 'gini', label: 'Gini' },
              { value: 'entropy', label: 'Entropy' },
            ]}
            onChange={setCriterion}
          />
          <div className="control-row">
            <button
              type="button"
              className="btn btn-primary"
              id="tree-grow"
              onClick={() => {
                setMaxDepth(1)
                setGrowing(true)
              }}
              disabled={growing}
            >
              <PlayIcon /> {growing ? 'Growing…' : 'Grow level by level'}
            </button>
            <button type="button" className="btn btn-ghost" id="tree-shuffle" onClick={() => setSeed(randomSeed())}>
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Train acc." value={`${(trainAcc * 100).toFixed(1)}%`} />
            <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
            <Stat label="Leaves" value={leaves} />
            <Stat label="Depth" value={actualDepth} />
          </div>
        </>
      }
      how={
        <>
          <p>
            A Decision Tree builds rules like a game of twenty questions. At each snack box, it tests every vertical cut (
            <code>x ≤ t</code>) and horizontal cut (<code>y ≤ t</code>), keeping whichever cut drops the <strong>messiness</strong>{' '}
            (impurity) the most.
          </p>
          <p>
            When a box stops splitting, it becomes a <strong>leaf</strong> that simply guesses the majority snack inside. Trees
            don’t care about feature scale and are super easy to read — just watch out: too many cuts carve tiny boxes around
            single weird snacks (overfitting)!
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> switch to <em>Spiral</em> or <em>Moons</em> and press <code>Grow level by level</code>.
              Watch training score climb toward 100% while test score peaks around depth 3–4 and slips once boxes memorize noise!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <p>How messy a snack box is (class mix <M>{'p_c'}</M>; 0 = totally pure salmon!):</p>
          <Formula tex={criterion === 'gini' ? 'G = 1 - \\sum_c p_c^2 \\qquad\\text{(Gini messiness)}' : 'H = -\\sum_c p_c \\log_2 p_c \\qquad\\text{(Entropy messiness)}'} />
          {(() => {
            const f = hoveredNode ?? tree
            const gain = f.left && f.right
              ? f.impurity - (f.left.total / f.total) * f.left.impurity - (f.right.total / f.total) * f.right.impurity
              : 0
            return (
              <InteractiveFormula
                title={`How much cleaner that question made the box (${hoveredNode ? 'hovered box' : 'top box'})`}
                tokens={[
                  { id: 'di', story: 'Cleanup score', tex: '\\Delta I', label: 'How much messiness vanished after splitting', mlTerm: 'Information gain (ΔI)', meaning: 'Mochi always picks the Yes/No cut with the biggest cleanup score!', value: gain.toFixed(3), tone: 'c' },
                  { id: 'eq', story: '=', tex: '=', interactive: false },
                  { id: 'is', story: 'Mess before', tex: 'I(S)', label: 'Mixedness of the whole box before cutting', mlTerm: 'Parent impurity I(S)', meaning: `Before the cut: ${f.total} snacks mixed together.`, value: f.impurity.toFixed(3), tone: 'a' },
                  { id: 'ml', story: '−', tex: '-', interactive: false },
                  { id: 'l', story: 'Left box mess', tex: '\\frac{|S_L|}{|S|}I(S_L)', label: 'Weighted messiness of snacks going Left', mlTerm: 'Left child impurity', meaning: f.left ? `${f.left.total} snacks went left (messiness ${f.left.impurity.toFixed(2)}).` : 'Already a leaf box — no cut!', value: f.left ? `${((f.left.total / f.total) * f.left.impurity).toFixed(3)}` : '0', tone: 'b' },
                  { id: 'mr', story: '−', tex: '-', interactive: false },
                  { id: 'r', story: 'Right box mess', tex: '\\frac{|S_R|}{|S|}I(S_R)', label: 'Weighted messiness of snacks going Right', mlTerm: 'Right child impurity', meaning: f.right ? `${f.right.total} snacks went right (messiness ${f.right.impurity.toFixed(2)}).` : 'Already a leaf box — no cut!', value: f.right ? `${((f.right.total / f.total) * f.right.impurity).toFixed(3)}` : '0', tone: 'd' },
                ]}
                substitutedTex={f.left && f.right ? `${gain.toFixed(3)} = ${f.impurity.toFixed(3)} - \\frac{${f.left.total}}{${f.total}}(${f.left.impurity.toFixed(2)}) - \\frac{${f.right.total}}{${f.total}}(${f.right.impurity.toFixed(2)})` : undefined}
              />
            )
          })()}
        </>
      }
      footer={
        <div style={{ marginTop: 18 }}>
          <Panel
            title="Tree diagram — hover any box to light up its cut on the plot"
            actions={hoveredNode ? <span className="badge">Box n={hoveredNode.total} · {criterion === 'gini' ? 'G' : 'H'}={hoveredNode.impurity.toFixed(2)}</span> : undefined}
          >
            <div className="tree-scroll">
              <svg className="tree-svg" width={diagram.width} height={diagram.height} viewBox={`0 0 ${diagram.width} ${diagram.height}`}>
                {diagram.nodes.map((pn) => {
                  if (!pn.parent) return null
                  return (
                    <g key={`e-${pn.node.id}`}>
                      <path
                        d={`M ${pn.parent.x} ${pn.parent.y + 24} C ${pn.parent.x} ${(pn.parent.y + pn.y) / 2}, ${pn.x} ${(pn.parent.y + pn.y) / 2}, ${pn.x} ${pn.y - 24}`}
                        fill="none"
                        stroke={LINE}
                        strokeWidth={1.8}
                      />
                    </g>
                  )
                })}
                {diagram.nodes.map((pn) => {
                  const n = pn.node
                  const isLeaf = !n.left || !n.right
                  const isActive = hoveredId === n.id
                  const color = CLASS_HEX[n.prediction % CLASS_HEX.length]
                  return (
                    <g
                      key={n.id}
                      className={`tree-node ${isActive ? 'active' : ''}`}
                      transform={`translate(${pn.x}, ${pn.y})`}
                      onMouseEnter={() => setHoveredId(n.id)}
                      onMouseLeave={() => setHoveredId(null)}
                    >
                      <rect className="node-box" x={-48} y={-24} width={96} height={48} rx={8} />
                      <circle cx={-34} cy={-8} r={4.5} fill={color} />
                      {isLeaf ? (
                        <text x={-23} y={-4} fontSize="11" fontWeight="600" fill={INK}>
                          Class {'ABC'[n.prediction]}
                        </text>
                      ) : (
                        <text x={-23} y={-4} fontSize="10.5" fontWeight="600" fill={INK} fontFamily="JetBrains Mono, monospace">
                          {n.feature} ≤ {n.threshold?.toFixed(2)}
                        </text>
                      )}
                      <text x={0} y={13} textAnchor="middle" fontSize="9.5" fill={INK_2} fontFamily="JetBrains Mono, monospace">
                        n={n.total} · {criterion === 'gini' ? 'G' : 'H'}={n.impurity.toFixed(2)}
                      </text>
                      {pn.parent && (
                        <text x={0} y={-30} textAnchor="middle" fontSize="9" fill={INK_3} fontFamily="Inter, sans-serif">
                          {pn.parent.side === 'L' ? 'yes' : 'no'}
                        </text>
                      )}
                    </g>
                  )
                })}
              </svg>
            </div>
          </Panel>
          <StoryCheck
            path="/learn/decision-tree"
            experimentTitle="Catch Mochi splitting snacks!"
            experimentPrompt="Hover any box in the tree diagram below to highlight its exact slice of the board — then click Grow level by level and watch test score peak and dip."
            liveReaction={
              hoveredNode
                ? `Looking at box #${hoveredNode.id}: ${hoveredNode.total} snacks, messiness ${hoveredNode.impurity.toFixed(2)}.`
                : `Right now: ${actualDepth} question layers, ${leaves} snack boxes, ${(testAcc * 100).toFixed(0)}% test accuracy.`
            }
          />
          <LessonNav currentPath="/learn/decision-tree" />
        </div>
      }
    />
  )
}
