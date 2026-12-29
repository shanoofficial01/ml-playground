import { useMemo, useState } from 'react'
import { LessonLayout } from '../../components/LessonLayout'
import { Plot2D } from '../../components/Plot2D'
import { Formula } from '../../components/Formula'
import { InteractiveFormula } from '../../components/InteractiveFormula'
import { LessonNav, MasteryCard } from '../../components/MasteryCard'
import { Callout, Legend, Panel, Segmented, Select, Slider, Stat, Toggle } from '../../components/ui'
import { ShuffleIcon } from '../../components/icons'
import { CLASS_HEX, INK, classTint, mix, type RGB } from '../../lib/colors'
import { DATASET_LABELS, makeClassification, trainTestSplit, type ClassificationDataset } from '../../lib/datasets'
import {
  bayesAccuracy,
  covarianceEllipse,
  fitGaussianBayes,
  predictBayesClass,
  predictBayesDetails,
} from '../../lib/models/naiveBayes'
import { randomSeed } from '../../lib/rng'
import './NaiveBayes.css'

export default function NaiveBayes() {
  const [dataset, setDataset] = useState<ClassificationDataset>('gaussian3')
  const [noise, setNoise] = useState(0.28)
  const [seed, setSeed] = useState(14)
  const [mode, setMode] = useState<'nb' | 'qda'>('nb')
  const [comparedQda, setComparedQda] = useState(false)
  const [showEllipses, setShowEllipses] = useState(true)
  const [probe, setProbe] = useState<{ x: number; y: number }>({ x: 0.4, y: 0.3 })

  const { train, test } = useMemo(() => {
    const data = makeClassification(dataset, { n: 220, noise, seed })
    return trainTestSplit(data, 0.25)
  }, [dataset, noise, seed])
  const nClasses = dataset === 'gaussian3' ? 3 : 2

  const model = useMemo(() => fitGaussianBayes(train, nClasses, mode), [train, nClasses, mode])
  const trainAcc = useMemo(() => bayesAccuracy(model, train), [model, train])
  const testAcc = useMemo(() => bayesAccuracy(model, test), [model, test])
  const details = useMemo(() => predictBayesDetails(model, probe.x, probe.y), [model, probe])
  const winner = details.reduce((a, b) => (b.posterior > a.posterior ? b : a), details[0])

  const background = useMemo(
    () => (x: number, y: number): RGB => {
      const { label, confidence } = predictBayesClass(model, x, y)
      const strength = Math.max(0, (confidence - 1 / nClasses) / (1 - 1 / nClasses)) * 0.78 + 0.16
      return mix([247, 244, 238], classTint(label, 0.6), strength)
    },
    [model, nClasses],
  )

  return (
    <LessonLayout
      title="Naive Bayes"
      lede="Model each class as a bell curve, assume features are independent, and apply Bayes’ rule to ask: which class most likely generated this point?"
      visual={
        <>
          <Plot2D
            id="nb-plot"
            points={[...train, ...test]}
            background={background}
            backgroundResolution={72}
            pointStyle={(_p, i) => (i >= train.length ? { hollow: true, radius: 4 } : {})}
            onPointerDown={(w) => setProbe(w)}
            draw={(ctx, v) => {
              if (!showEllipses) return
              for (const g of model.classes) {
                const { rx, ry, angle } = covarianceEllipse(g)
                const cx = v.px(g.meanX)
                const cy = v.py(g.meanY)
                const color = CLASS_HEX[g.classLabel % CLASS_HEX.length]
                // Canvas y points down, so negate the math angle.
                ctx.save()
                ctx.translate(cx, cy)
                ctx.rotate(-angle)
                // 2σ ellipse (dashed)
                ctx.beginPath()
                ctx.ellipse(0, 0, rx * 2 * v.scale, ry * 2 * v.scale, 0, 0, Math.PI * 2)
                ctx.strokeStyle = color
                ctx.globalAlpha = 0.62
                ctx.lineWidth = 1.6
                ctx.setLineDash([5, 5])
                ctx.stroke()
                // 1σ ellipse (solid)
                ctx.beginPath()
                ctx.ellipse(0, 0, rx * v.scale, ry * v.scale, 0, 0, Math.PI * 2)
                ctx.globalAlpha = 0.92
                ctx.lineWidth = 2.1
                ctx.setLineDash([])
                ctx.stroke()
                ctx.restore()

                // Mean marker
                ctx.save()
                ctx.strokeStyle = INK
                ctx.lineWidth = 2
                ctx.beginPath()
                ctx.moveTo(cx - 5, cy)
                ctx.lineTo(cx + 5, cy)
                ctx.moveTo(cx, cy - 5)
                ctx.lineTo(cx, cy + 5)
                ctx.stroke()
                ctx.restore()
              }
            }}
            drawOver={(ctx, v) => {
              const px = v.px(probe.x)
              const py = v.py(probe.y)
              ctx.save()
              ctx.beginPath()
              ctx.arc(px, py, 8.5, 0, Math.PI * 2)
              ctx.fillStyle = CLASS_HEX[winner.classLabel % CLASS_HEX.length]
              ctx.fill()
              ctx.lineWidth = 3
              ctx.strokeStyle = INK
              ctx.stroke()
              ctx.restore()
            }}
            hint="Click anywhere to move the probe point"
          />
          <Legend
            items={[
              { color: CLASS_HEX[0], label: 'Class A' },
              { color: CLASS_HEX[1], label: 'Class B' },
              ...(nClasses > 2 ? [{ color: CLASS_HEX[2], label: 'Class C' }] : []),
              { color: '#7f8993', label: '1σ (solid) & 2σ (dashed) contours' },
            ]}
          />
        </>
      }
      controls={
        <>
          <Select
            id="nb-dataset"
            label="Dataset"
            value={dataset}
            options={(Object.keys(DATASET_LABELS) as ClassificationDataset[]).map((d) => ({ value: d, label: DATASET_LABELS[d] }))}
            onChange={setDataset}
          />
          <Slider id="nb-noise" label="Noise" value={noise} min={0.05} max={0.75} step={0.05} onChange={setNoise} format={(v) => v.toFixed(2)} />
          <Segmented
            id="nb-mode"
            label="Covariance assumption"
            value={mode}
            options={[
              { value: 'nb', label: 'Naive Bayes' },
              { value: 'qda', label: 'Full Cov (QDA)' },
            ]}
            onChange={(m) => { setMode(m); if (m === 'qda') setComparedQda(true) }}
          />
          <Toggle id="nb-ellipses" label="Show 1σ & 2σ ellipses" checked={showEllipses} onChange={setShowEllipses} />
          <div className="control-row">
            <button type="button" className="btn btn-ghost" id="nb-shuffle" onClick={() => setSeed(randomSeed())}>
              <ShuffleIcon /> New data
            </button>
          </div>
          <hr className="divider" />
          <div className="stats">
            <Stat label="Train acc." value={`${(trainAcc * 100).toFixed(1)}%`} />
            <Stat label="Test acc." value={`${(testAcc * 100).toFixed(1)}%`} />
            <Stat label="Probe" value={`Class ${'ABC'[winner.classLabel]}`} />
          </div>
        </>
      }
      how={
        <>
          <p>
            Gaussian Naive Bayes summarizes every class by a mean and two separate variances (one along x, one along y). Because
            it assumes x and y are independent given the class, its bell-curve ellipses are always <strong>axis-aligned</strong>.
          </p>
          <p>
            Switching to <strong>Full Covariance (QDA)</strong> removes that independence assumption, allowing tilted ellipses
            that hug diagonal clusters. Despite its "naive" assumption, Naive Bayes is fast, needs very little data, and is
            surprisingly strong on high-dimensional tasks like spam filtering.
          </p>
          <Callout>
            <span>
              <strong>Try it:</strong> select <em>Two blobs</em> or <em>Moons</em> and toggle between <em>Naive Bayes</em> and{' '}
              <em>Full Cov (QDA)</em>. Watch the Gaussian ellipses rotate to match the correlation inside each class!
            </span>
          </Callout>
        </>
      }
      math={
        <>
          <InteractiveFormula
            title={`Bayes’ rule for winning Class ${'ABC'[winner.classLabel]} at probe`}
            tokens={[
              { id: 'post', tex: 'P(c \\mid \\mathbf{x})', label: 'Posterior probability', meaning: 'Normalized probability that the probe belongs to this class.', value: `${(winner.posterior * 100).toFixed(1)}%`, tone: 'c' },
              { id: 'eq', tex: '=', interactive: false },
              { id: 'prior', tex: 'P(c)', label: 'Prior probability', meaning: 'Share of training examples belonging to class c before seeing x.', value: winner.prior.toFixed(3), tone: 'a' },
              { id: 'lik', tex: mode === 'nb' ? 'P(x_1\\mid c)P(x_2\\mid c)' : 'P(\\mathbf{x}\\mid c)', label: mode === 'nb' ? 'Factored likelihood (naive)' : 'Joint 2-D Gaussian likelihood', meaning: mode === 'nb' ? 'Multiplies two independent 1-D bell curves.' : 'Uses full 2×2 covariance so diagonal correlation tilts the ellipse.', value: winner.jointLik.toExponential(2), tone: 'b' },
              { id: 'ev', tex: '/\\, P(\\mathbf{x})', label: 'Evidence (normalizer)', meaning: 'Sum of prior × likelihood over all classes so posteriors sum to 1.', value: details.reduce((s, d) => s + d.unnorm, 0).toExponential(2), tone: 'ink' },
            ]}
            substitutedTex={`P(${'ABC'[winner.classLabel]} \\mid \\mathbf{x}) = \\frac{${winner.prior.toFixed(2)} \\times ${winner.jointLik.toExponential(1)}}{${details.reduce((s, d) => s + d.unnorm, 0).toExponential(1)}} = ${(winner.posterior * 100).toFixed(1)}\\%`}
          />
          <Formula tex={'\\mathcal{N}(x_j \\mid \\mu_{cj}, \\sigma_{cj}^2)'} caption="Each 1-D Naive Bayes feature likelihood is a Gaussian bell curve." />
        </>
      }
      footer={
        <div style={{ marginTop: 18 }}>
          <Panel
            title={`Step-by-step Bayes calculation at probe (${probe.x.toFixed(2)}, ${probe.y.toFixed(2)})`}
            actions={<span className="badge">{mode === 'nb' ? 'Diagonal covariance' : 'Full 2×2 covariance (QDA)'}</span>}
          >
            <div className="bayes-table-wrap">
              <table className="bayes-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Prior P(c)</th>
                    {mode === 'nb' ? (
                      <>
                        <th>P(x₁ | c)</th>
                        <th>P(x₂ | c)</th>
                      </>
                    ) : (
                      <th>Joint P(x | c)</th>
                    )}
                    <th>P(c) · P(x | c)</th>
                    <th>Posterior P(c | x)</th>
                  </tr>
                </thead>
                <tbody>
                  {details.map((d) => {
                    const color = CLASS_HEX[d.classLabel % CLASS_HEX.length]
                    return (
                      <tr key={d.classLabel}>
                        <td>
                          <span className="bayes-class-chip">
                            <i style={{ background: color }} />
                            Class {'ABC'[d.classLabel]}
                          </span>
                        </td>
                        <td className="mono">{d.prior.toFixed(3)}</td>
                        {mode === 'nb' ? (
                          <>
                            <td className="mono">{d.likX?.toFixed(4)}</td>
                            <td className="mono">{d.likY?.toFixed(4)}</td>
                          </>
                        ) : (
                          <td className="mono">{d.jointLik.toExponential(2)}</td>
                        )}
                        <td className="mono">{d.unnorm.toExponential(2)}</td>
                        <td>
                          <div className="bayes-bar">
                            <div className="bayes-bar-track">
                              <div className="bayes-bar-fill" style={{ width: `${(d.posterior * 100).toFixed(1)}%`, background: color }} />
                            </div>
                            <span className="mono" style={{ fontWeight: d.classLabel === winner.classLabel ? 600 : 400 }}>
                              {(d.posterior * 100).toFixed(1)}%
                            </span>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Panel>
          <MasteryCard
            path="/learn/naive-bayes"
            missionTitle="Test the independence assumption"
            missionGoal="Toggle from Naive Bayes to Full Cov (QDA) to see the ellipses rotate and compare accuracy."
            missionDone={comparedQda}
            missionStatus={comparedQda ? 'Compared Naive Bayes & QDA ✓' : 'Click “Full Cov (QDA)” to compare'}
          />
          <LessonNav currentPath="/learn/naive-bayes" />
        </div>
      }
    />
  )
}
