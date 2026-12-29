# ML Playground

An interactive visual lab for learning machine learning algorithms and deep learning through **Mochi the Cat** stories — **100% client-side in TypeScript**, with zero ML framework dependencies and zero backend required.

## What's Inside (14 Interactive Modules)

### Story-First Learning Across Every Module
- **Interactive Animated Mochi Videos** — Every lesson and playground opens with a live animated cartoon story player featuring Mochi the Cat (Play/Pause, Replay, chapter jump buttons, timeline scrubber, speed toggle, narrator subtitles, and live slider reactivity).
- **Story → Math → Live Numbers Formula Decoder** — Every interactive equation opens in plain-English `🐱 Story` mode (e.g. `Mochi’s next spot = Spot right now − Paw step size × Floor slope`) and flips cleanly to `∑ Math` (real KaTeX symbols with `ML word:` badges) or `Live numbers` plugged straight from your running model.
- **Plain-English Word Guide** — A searchable glossary (32 terms across Basics, Math Symbols, and Neural Nets) accessible anytime from the sidebar and Home page, translating scary ML words into everyday English plus a Mochi example.
- **No Pressure, No Progress Tracker** — No completion badges, checkmarks, or forced checklists — just optional bite-sized `StoryCheck` experiments with live cat reactions and 2 optional intuition quiz questions per topic.

### 9 Interactive Algorithm Lessons
1. **Gradient Descent** — 4 loss surfaces (bowl, elongated valley, Rosenbrock, waves & saddle), SGD / Momentum / RMSProp / Adam side-by-side comparison, contour plots, and live loss chart.
2. **Linear & Polynomial Regression** — Draggable points, degree 1–9 polynomial fits, L2 Ridge regularization, residual lines, closed-form normal equations, and animated gradient descent.
3. **Logistic Regression** — Linear/quadratic/sinusoidal feature expansion, cross-entropy training, marching-squares boundary, and live sigmoid/logit scatter plot.
4. **K-Nearest Neighbors** — Euclidean/Manhattan distances, inverse-distance weighting, clickable probe neighborhood, and train/test accuracy.
5. **K-Means Clustering** — Separate **Assign** / **Update** phase stepping, K-Means++ vs random seeding, Voronoi shading, centroid trails, inertia chart, and `k = 1…8` elbow curve.
6. **Decision Trees** — CART classifier with Gini/entropy criterion, split-gain breakdown card, level-by-level growth animation, and an interactive SVG tree diagram linked to plot regions.
7. **Support Vector Machines** — Simplified SMO solver supporting linear and RBF kernels, `C` and `γ` controls, ±1 margin contours, and ringed support vectors.
8. **Naive Bayes** — Gaussian Naive Bayes vs full-covariance QDA, 1σ/2σ ellipses, and a step-by-step Bayes posterior breakdown table.
9. **PCA** — Correlated 2-D data generator, draggable points, standardization toggle, animated collapse onto PC1, reconstruction MSE, and explained variance bars.

### 5 Deep Learning Playgrounds
- **Backprop Microscope** — Zoom into a `2 → 2 → 1` computation graph, step through Forward → Backward → Weight Update, click any node or weight to see its exact Story & chain-rule blame numbers, and inspect scenarios like *Vanishing Sigmoid* and *Dead ReLU*.
- **Activations & Conv Filters** — Drag a probe across `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, and `SiLU` with derivative overlays and sleepy-neuron alerts; compare loss tangent slopes (`Cross-Entropy`, `MSE`, `Huber`, `Hinge`); and paint on a `12×12` grid to inspect an editable `3×3` CNN whisker lens sliding into a feature map and `2×2` MaxPool with its exact 9-term dot product.
- **Neural Network Playground** — Stack 0–5 hidden layers with 1-click experiment presets, toggle nonlinear features, hover the output plot to trace live probabilities, and watch per-neuron activation heatmaps and Bézier weight lines train live.
- **MNIST Digit Recognizer** — Draw a handwritten digit with center-of-mass preprocessing and test against a genuine bundled MNIST subset (`5,000` train / `1,000` test), pre-trained `[784, 64, 10]` weights (~92.9% test acc.), live browser training, sample inspection, and first-layer weight templates.
- **Layer Builder** — Drag-and-drop (plus click and `Alt+Arrow` keyboard reorder) composer with live tensor shape inference, parameter counts, activation memory estimates, live substituted spatial/parameter formulas, error checks, 5 presets (LeNet-5, MNIST MLP, CIFAR-10 CNN, Tiny VGG, LSTM text classifier), `localStorage` persistence for your custom stack, and runnable PyTorch/Keras `.py` export.

## Local Development

```bash
git clone https://github.com/shanoofficial01/ml-playground.git
cd ml-playground
npm install
npm run dev
```

*(On Windows PowerShell, if `npm.ps1` is blocked, run `npm.cmd install` and `npm.cmd run dev`.)*

## Production Build

```bash
npm run build
npm run preview
```

`vite.config.ts` uses `base: './'` and hash routing, so the compiled `dist/` bundle deploys cleanly to GitHub Pages or any static host.
