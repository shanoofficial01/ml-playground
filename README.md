# ML Playground

An interactive web app for learning machine learning algorithms visually and experimenting with neural networks — **100% client-side in TypeScript**, with zero ML framework dependencies and zero backend required.

## What's Inside

### 9 Interactive Algorithm Lessons
1. **Gradient Descent** — 4 analytic 2-D loss surfaces (bowl, elongated valley, Rosenbrock, waves & saddle), SGD / Momentum / RMSProp / Adam side-by-side comparison, contour plots, and live loss curve.
2. **Linear & Polynomial Regression** — Draggable points, degree 1–9 polynomial fits, L2 Ridge regularization, residual lines, closed-form normal equations, and animated gradient descent.
3. **Logistic Regression** — Feature expansion (linear, quadratic, sinusoidal), binary cross-entropy training, marching-squares decision boundary, and a live sigmoid/logit scatter plot.
4. **K-Nearest Neighbors** — Euclidean/Manhattan distances, inverse-distance weighting, clickable probe neighborhood, and train/test accuracy.
5. **K-Means Clustering** — Separate **Assign** and **Update** phase stepping, K-Means++ vs random seeding, Voronoi shading, centroid trails, inertia curve, and `k = 1…8` elbow chart.
6. **Decision Trees** — CART classifier with Gini/entropy criterion, axis-aligned split lines, level-by-level growth animation, and an interactive SVG tree diagram linked to plot regions.
7. **Support Vector Machines** — Simplified SMO solver supporting linear and RBF kernels, `C` and `γ` controls, margin lines, and highlighted support vectors.
8. **Naive Bayes** — Gaussian Naive Bayes vs full-covariance QDA, 1σ/2σ ellipses, and a step-by-step Bayes rule posterior table at any clicked probe point.
9. **PCA** — Correlated 2-D data generator, draggable points, standardization toggle, animated projection onto PC1, reconstruction MSE, and explained variance bars.

### 3 Deep Learning Playgrounds
- **Neural Network Playground** — Stack 0–5 hidden layers with 1–8 neurons, toggle nonlinear input features, train live with Adam / Momentum / SGD and L1/L2 regularization, inspect live per-neuron activation heatmaps and SVG weight curves.
- **MNIST Digit Recognizer** — Draw a handwritten digit with center-of-mass preprocessing and test against a bundled genuine MNIST subset (`5,000` train / `1,000` test), pre-trained `[784, 64, 10]` weights (~92.9% test acc.), live browser training, sample inspection, and first-layer weight templates.
- **Layer Builder** — Drag-and-drop (plus click/keyboard) neural network composer with live PyTorch tensor shape inference, parameter counts, error checks, 5 presets (LeNet-5, MNIST MLP, CIFAR-10 CNN, Tiny VGG, LSTM text classifier), `localStorage` persistence, and runnable PyTorch/Keras `.py` export.

## Local Development

```bash
npm install
npm run dev
```

## Production Build

```bash
npm run build
npm run preview
```

`vite.config.ts` uses `base: './'` and hash routing, so the compiled `dist/` bundle deploys cleanly to GitHub Pages or any static host.
