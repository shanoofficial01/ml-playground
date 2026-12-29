import type { Point } from '../datasets'

export type SplitCriterion = 'gini' | 'entropy'

export interface Bounds {
  xMin: number
  xMax: number
  yMin: number
  yMax: number
}

export interface TreeNode {
  id: number
  depth: number
  bounds: Bounds
  counts: number[]
  total: number
  impurity: number
  prediction: number
  confidence: number
  feature?: 'x' | 'y'
  threshold?: number
  left?: TreeNode
  right?: TreeNode
}

export interface TreeOptions {
  criterion: SplitCriterion
  maxDepth: number
  minSamplesLeaf: number
  nClasses: number
  domain?: [number, number]
}

export function nodeImpurity(counts: number[], total: number, criterion: SplitCriterion): number {
  if (total <= 0) return 0
  if (criterion === 'gini') {
    let sumSq = 0
    for (let i = 0; i < counts.length; i++) {
      const p = counts[i] / total
      sumSq += p * p
    }
    return 1 - sumSq
  }
  let h = 0
  for (let i = 0; i < counts.length; i++) {
    const p = counts[i] / total
    if (p > 0) h -= p * Math.log2(p)
  }
  return h
}

function classCounts(points: Point[], nClasses: number): number[] {
  const counts = new Array<number>(nClasses).fill(0)
  for (const p of points) {
    if (p.label >= 0 && p.label < nClasses) counts[p.label]++
  }
  return counts
}

function argmax(arr: number[]): number {
  let best = 0
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i
  }
  return best
}

export function buildDecisionTree(points: Point[], opts: TreeOptions): TreeNode {
  const [lo, hi] = opts.domain ?? [-6, 6]
  let nextId = 0

  function build(subset: Point[], depth: number, bounds: Bounds): TreeNode {
    const counts = classCounts(subset, opts.nClasses)
    const total = subset.length
    const impurity = nodeImpurity(counts, total, opts.criterion)
    const prediction = argmax(counts)
    const confidence = total > 0 ? counts[prediction] / total : 0
    const id = nextId++

    const node: TreeNode = {
      id,
      depth,
      bounds,
      counts,
      total,
      impurity,
      prediction,
      confidence,
    }

    if (depth >= opts.maxDepth || impurity <= 1e-9 || total < opts.minSamplesLeaf * 2) {
      return node
    }

    let bestGain = 1e-7
    let bestFeature: 'x' | 'y' | null = null
    let bestThreshold = 0

    for (const feature of ['x', 'y'] as const) {
      const sorted = [...subset].sort((a, b) => a[feature] - b[feature])
      const leftCounts = new Array<number>(opts.nClasses).fill(0)
      const rightCounts = [...counts]

      for (let i = 0; i < sorted.length - 1; i++) {
        const lbl = sorted[i].label
        leftCounts[lbl]++
        rightCounts[lbl]--
        const nLeft = i + 1
        const nRight = total - nLeft
        if (nLeft < opts.minSamplesLeaf) continue
        if (nRight < opts.minSamplesLeaf) break
        const val = sorted[i][feature]
        const nextVal = sorted[i + 1][feature]
        if (Math.abs(nextVal - val) < 1e-9) continue

        const impL = nodeImpurity(leftCounts, nLeft, opts.criterion)
        const impR = nodeImpurity(rightCounts, nRight, opts.criterion)
        const gain = impurity - (nLeft / total) * impL - (nRight / total) * impR
        if (gain > bestGain) {
          bestGain = gain
          bestFeature = feature
          bestThreshold = 0.5 * (val + nextVal)
        }
      }
    }

    if (!bestFeature) return node

    const leftPts: Point[] = []
    const rightPts: Point[] = []
    for (const p of subset) {
      if (p[bestFeature] <= bestThreshold) leftPts.push(p)
      else rightPts.push(p)
    }

    const leftBounds: Bounds =
      bestFeature === 'x'
        ? { ...bounds, xMax: bestThreshold }
        : { ...bounds, yMax: bestThreshold }
    const rightBounds: Bounds =
      bestFeature === 'x'
        ? { ...bounds, xMin: bestThreshold }
        : { ...bounds, yMin: bestThreshold }

    node.feature = bestFeature
    node.threshold = bestThreshold
    node.left = build(leftPts, depth + 1, leftBounds)
    node.right = build(rightPts, depth + 1, rightBounds)
    return node
  }

  return build(points, 0, { xMin: lo, xMax: hi, yMin: lo, yMax: hi })
}

export function predictLeaf(root: TreeNode, x: number, y: number): TreeNode {
  let cur = root
  while (cur.left && cur.right && cur.feature !== undefined && cur.threshold !== undefined) {
    const val = cur.feature === 'x' ? x : y
    cur = val <= cur.threshold ? cur.left : cur.right
  }
  return cur
}

export function treeAccuracy(root: TreeNode, points: Point[]): number {
  if (!points.length) return 0
  let ok = 0
  for (const p of points) {
    if (predictLeaf(root, p.x, p.y).prediction === p.label) ok++
  }
  return ok / points.length
}

export function countLeaves(node: TreeNode): number {
  if (!node.left || !node.right) return 1
  return countLeaves(node.left) + countLeaves(node.right)
}

export function treeDepth(node: TreeNode): number {
  if (!node.left || !node.right) return node.depth
  return Math.max(treeDepth(node.left), treeDepth(node.right))
}
