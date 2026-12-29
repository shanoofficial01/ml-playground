/**
 * Bundled MNIST loader and center-of-mass drawing preprocessor.
 *
 * Files live in public/mnist/ (relative URLs so GitHub Pages works too):
 *   - images.png     : 784 × 6000 grayscale sprite (5,000 train + 1,000 test)
 *   - labels.bin     : 6,000 single-byte class labels (0..9)
 *   - pretrained.bin : Float32 weights for [784, 64, 10] ReLU + Softmax
 */

export const MNIST_SIZE = 28
export const MNIST_PIXELS = 784
export const MNIST_TRAIN_N = 5000
export const MNIST_TEST_N = 1000
export const PRETRAINED_SIZES: [number, number, number] = [784, 64, 10]

export interface MnistData {
  trainX: Float32Array
  trainY: Uint8Array
  testX: Float32Array
  testY: Uint8Array
  nTrain: number
  nTest: number
}

let cachedDataPromise: Promise<MnistData> | null = null

export function loadMnist(): Promise<MnistData> {
  if (cachedDataPromise) return cachedDataPromise
  cachedDataPromise = (async () => {
    const [imgBlob, labelBuf] = await Promise.all([
      fetch('./mnist/images.png').then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch MNIST images (${r.status})`)
        return r.blob()
      }),
      fetch('./mnist/labels.bin').then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch MNIST labels (${r.status})`)
        return r.arrayBuffer()
      }),
    ])

    const bitmap = await createImageBitmap(imgBlob)
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!
    ctx.drawImage(bitmap, 0, 0)
    const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data

    const labels = new Uint8Array(labelBuf)
    const trainX = new Float32Array(MNIST_TRAIN_N * MNIST_PIXELS)
    const testX = new Float32Array(MNIST_TEST_N * MNIST_PIXELS)

    for (let i = 0; i < MNIST_TRAIN_N * MNIST_PIXELS; i++) {
      trainX[i] = rgba[i * 4] / 255
    }
    const offset = MNIST_TRAIN_N * MNIST_PIXELS
    for (let i = 0; i < MNIST_TEST_N * MNIST_PIXELS; i++) {
      testX[i] = rgba[(offset + i) * 4] / 255
    }
    bitmap.close?.()

    return {
      trainX,
      trainY: labels.slice(0, MNIST_TRAIN_N),
      testX,
      testY: labels.slice(MNIST_TRAIN_N, MNIST_TRAIN_N + MNIST_TEST_N),
      nTrain: MNIST_TRAIN_N,
      nTest: MNIST_TEST_N,
    }
  })()
  return cachedDataPromise
}

export async function loadPretrainedWeights(): Promise<{
  sizes: [number, number, number]
  W: [Float32Array, Float32Array]
  b: [Float32Array, Float32Array]
}> {
  const buf = await fetch('./mnist/pretrained.bin').then((r) => {
    if (!r.ok) throw new Error(`Failed to fetch pretrained weights (${r.status})`)
    return r.arrayBuffer()
  })
  const f = new Float32Array(buf)
  const [n0, n1, n2] = PRETRAINED_SIZES
  let off = 0
  const W0 = f.slice(off, (off += n1 * n0))
  const b0 = f.slice(off, (off += n1))
  const W1 = f.slice(off, (off += n2 * n1))
  const b1 = f.slice(off, (off += n2))
  return { sizes: PRETRAINED_SIZES, W: [W0, W1], b: [b0, b1] }
}

/**
 * Standard MNIST digit preprocessing:
 * 1. Find bounding box of ink strokes.
 * 2. Scale proportionally to fit inside 20×20.
 * 3. Compute center of mass and place centered inside a 28×28 black image.
 */
export function preprocessDrawnCanvas(source: HTMLCanvasElement): Float32Array {
  const out = new Float32Array(MNIST_PIXELS)
  const W = source.width
  const H = source.height
  const ctx = source.getContext('2d', { willReadFrequently: true })
  if (!ctx) return out
  const data = ctx.getImageData(0, 0, W, H).data

  let minX = W
  let minY = H
  let maxX = -1
  let maxY = -1
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = data[(y * W + x) * 4] // grayscale white-on-black
      if (v > 18) {
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }
  if (maxX < minX || maxY < minY) return out

  const bw = maxX - minX + 1
  const bh = maxY - minY + 1
  const scale = 20 / Math.max(bw, bh)
  const tw = Math.max(1, Math.round(bw * scale))
  const th = Math.max(1, Math.round(bh * scale))

  // Draw scaled crop onto a 20×20 offscreen canvas
  const tmp = document.createElement('canvas')
  tmp.width = 20
  tmp.height = 20
  const tctx = tmp.getContext('2d', { willReadFrequently: true })!
  tctx.fillStyle = '#000'
  tctx.fillRect(0, 0, 20, 20)
  tctx.imageSmoothingEnabled = true
  tctx.imageSmoothingQuality = 'high'
  tctx.drawImage(source, minX, minY, bw, bh, (20 - tw) / 2, (20 - th) / 2, tw, th)
  const sd = tctx.getImageData(0, 0, 20, 20).data

  // Compute center of mass in the 20×20 image
  let sum = 0
  let sumX = 0
  let sumY = 0
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const val = sd[(y * 20 + x) * 4] / 255
      sum += val
      sumX += x * val
      sumY += y * val
    }
  }
  const comX = sum > 1e-6 ? sumX / sum : 9.5
  const comY = sum > 1e-6 ? sumY / sum : 9.5
  const shiftX = Math.round(13.5 - comX)
  const shiftY = Math.round(13.5 - comY)

  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const dx = x + shiftX
      const dy = y + shiftY
      if (dx >= 0 && dx < 28 && dy >= 0 && dy < 28) {
        out[dy * 28 + dx] = sd[(y * 20 + x) * 4] / 255
      }
    }
  }
  return out
}

/** Paint a 28×28 Float32 grayscale digit onto a canvas. */
export function paintDigit(canvas: HTMLCanvasElement, pixels: ArrayLike<number>, offset = 0) {
  if (canvas.width !== 28 || canvas.height !== 28) {
    canvas.width = 28
    canvas.height = 28
  }
  const ctx = canvas.getContext('2d')!
  const img = ctx.createImageData(28, 28)
  for (let i = 0; i < 784; i++) {
    const v = Math.max(0, Math.min(255, Math.round(pixels[offset + i] * 255)))
    img.data[i * 4] = v
    img.data[i * 4 + 1] = v
    img.data[i * 4 + 2] = v
    img.data[i * 4 + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
}
