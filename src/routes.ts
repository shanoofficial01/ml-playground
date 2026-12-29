import { lazy, type ComponentType, type LazyExoticComponent } from 'react'

export type RouteGroup = 'home' | 'learn' | 'playground'

export interface RouteDef {
  path: string
  title: string
  group: RouteGroup
  /** One-sentence description for cards on the home page. */
  blurb: string
  tags: string[]
  component: LazyExoticComponent<ComponentType>
}

/**
 * Single source of truth for navigation. Each page file default-exports a
 * component; pages are lazy-loaded so each lesson ships as its own chunk.
 */
export const ROUTES: RouteDef[] = [
  {
    path: '/',
    title: 'Home',
    group: 'home',
    blurb: '',
    tags: [],
    component: lazy(() => import('./pages/Home')),
  },
  // ---------------------------------------------------------------- Learn
  {
    path: '/learn/gradient-descent',
    title: 'Gradient Descent',
    group: 'learn',
    blurb: 'Watch an optimizer roll downhill on a loss surface, and see how learning rate and momentum change its path.',
    tags: ['Optimization', 'Foundations'],
    component: lazy(() => import('./pages/lessons/GradientDescent')),
  },
  {
    path: '/learn/linear-regression',
    title: 'Linear Regression',
    group: 'learn',
    blurb: 'Fit a line, or a polynomial, by minimizing squared error. Drag points around and watch the fit react.',
    tags: ['Supervised', 'Regression'],
    component: lazy(() => import('./pages/lessons/LinearRegression')),
  },
  {
    path: '/learn/logistic-regression',
    title: 'Logistic Regression',
    group: 'learn',
    blurb: 'Turn a linear score into a probability with the sigmoid, then learn a decision boundary with cross-entropy.',
    tags: ['Supervised', 'Classification'],
    component: lazy(() => import('./pages/lessons/LogisticRegression')),
  },
  {
    path: '/learn/knn',
    title: 'K-Nearest Neighbors',
    group: 'learn',
    blurb: 'Classify by majority vote of nearby points. See how k smooths or sharpens the decision regions.',
    tags: ['Supervised', 'Instance-based'],
    component: lazy(() => import('./pages/lessons/KNN')),
  },
  {
    path: '/learn/kmeans',
    title: 'K-Means Clustering',
    group: 'learn',
    blurb: 'Group unlabelled points by alternating between assigning points and moving centroids, one step at a time.',
    tags: ['Unsupervised', 'Clustering'],
    component: lazy(() => import('./pages/lessons/KMeans')),
  },
  {
    path: '/learn/decision-tree',
    title: 'Decision Trees',
    group: 'learn',
    blurb: 'Recursively split the plane with axis-aligned cuts chosen by Gini impurity or entropy.',
    tags: ['Supervised', 'Trees'],
    component: lazy(() => import('./pages/lessons/DecisionTree')),
  },
  {
    path: '/learn/svm',
    title: 'Support Vector Machines',
    group: 'learn',
    blurb: 'Find the widest margin between classes, and bend it with the RBF kernel trick.',
    tags: ['Supervised', 'Kernels'],
    component: lazy(() => import('./pages/lessons/SVM')),
  },
  {
    path: '/learn/naive-bayes',
    title: 'Naive Bayes',
    group: 'learn',
    blurb: 'Apply Bayes’ rule with an independence assumption. Visualize the per-class Gaussians behind each prediction.',
    tags: ['Supervised', 'Probabilistic'],
    component: lazy(() => import('./pages/lessons/NaiveBayes')),
  },
  {
    path: '/learn/pca',
    title: 'PCA',
    group: 'learn',
    blurb: 'Find the directions of greatest variance and project data onto them to reduce dimensions.',
    tags: ['Unsupervised', 'Dimensionality'],
    component: lazy(() => import('./pages/lessons/PCA')),
  },
  // ----------------------------------------------------------- Playground
  {
    path: '/playground/backprop',
    title: 'Backprop Microscope',
    group: 'playground',
    blurb: 'Step through forward values and exact chain-rule gradients inside a tiny 2→2→1 computation graph.',
    tags: ['Chain rule', 'Gradients'],
    component: lazy(() => import('./pages/playground/BackpropLab')),
  },
  {
    path: '/playground/activations-conv',
    title: 'Activations & Conv',
    group: 'playground',
    blurb: 'Probe activation slopes, loss tangents, and an editable 3×3 CNN kernel sliding over pixels.',
    tags: ['Activations', 'CNN filters'],
    component: lazy(() => import('./pages/playground/ActivationsConvLab')),
  },
  {
    path: '/playground/neural-network',
    title: 'Neural Network Playground',
    group: 'playground',
    blurb: 'Stack layers, pick activations, and train a network live on spirals, circles and XOR.',
    tags: ['Deep learning', 'Live training'],
    component: lazy(() => import('./pages/playground/NeuralPlayground')),
  },
  {
    path: '/playground/digits',
    title: 'Digit Recognizer',
    group: 'playground',
    blurb: 'Train a network on real MNIST handwritten digits in your browser, then draw your own and test it.',
    tags: ['MNIST', 'Images'],
    component: lazy(() => import('./pages/playground/DigitsLab')),
  },
  {
    path: '/playground/builder',
    title: 'Layer Builder',
    group: 'playground',
    blurb: 'Drag and drop layers into an architecture, check tensor shapes, and export ready-to-run PyTorch code.',
    tags: ['Architecture', 'PyTorch'],
    component: lazy(() => import('./pages/playground/LayerBuilder')),
  },
]

export const LEARN_ROUTES = ROUTES.filter((r) => r.group === 'learn')
export const PLAYGROUND_ROUTES = ROUTES.filter((r) => r.group === 'playground')
