import { lazy, type ComponentType, type LazyExoticComponent } from 'react'

export type RouteGroup = 'home' | 'learn' | 'playground'

export interface RouteDef {
  path: string
  title: string
  group: RouteGroup
  /** One-sentence plain-English description with Mochi for cards on the home page. */
  blurb: string
  tags: string[]
  component: LazyExoticComponent<ComponentType>
}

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
    blurb: 'Watch Mochi feel the slope under her paws and walk downhill to find her cozy warm sunbeam.',
    tags: ['Walking downhill', 'Story video'],
    component: lazy(() => import('./pages/lessons/GradientDescent')),
  },
  {
    path: '/learn/linear-regression',
    title: 'Linear Regression',
    group: 'learn',
    blurb: 'Guess Mochi’s nap hours from fish treats by fitting a line — and see why super wiggly lines fool you.',
    tags: ['Guessing numbers', 'Story video'],
    component: lazy(() => import('./pages/lessons/LinearRegression')),
  },
  {
    path: '/learn/logistic-regression',
    title: 'Logistic Regression',
    group: 'learn',
    blurb: 'Turn clues into a 0%–100% purr mood meter using the smooth S-shaped Sigmoid curve.',
    tags: ['Yes / No odds', 'Story video'],
    component: lazy(() => import('./pages/lessons/LogisticRegression')),
  },
  {
    path: '/learn/knn',
    title: 'K-Nearest Neighbors',
    group: 'learn',
    blurb: 'Stand in a new yard, ask the k closest cat friends to vote, and see why big crowds beat one weird neighbor.',
    tags: ['Neighbor voting', 'Story video'],
    component: lazy(() => import('./pages/lessons/KNN')),
  },
  {
    path: '/learn/kmeans',
    title: 'K-Means Clustering',
    group: 'learn',
    blurb: 'Sort mystery yarn balls into cozy baskets — roll toys in, slide baskets to the middle, repeat!',
    tags: ['Sorting groups', 'Story video'],
    component: lazy(() => import('./pages/lessons/KMeans')),
  },
  {
    path: '/learn/decision-tree',
    title: 'Decision Trees',
    group: 'learn',
    blurb: 'Play 20 questions with Mochi to sort salmon treats and broccoli into clean, pure boxes.',
    tags: ['Yes / No boxes', 'Story video'],
    component: lazy(() => import('./pages/lessons/DecisionTree')),
  },
  {
    path: '/learn/svm',
    title: 'Support Vector Machines',
    group: 'learn',
    blurb: 'Build the widest safety hallway between cats and dogs, then bend the rope into a ring with RBF!',
    tags: ['Widest fence', 'Story video'],
    component: lazy(() => import('./pages/lessons/SVM')),
  },
  {
    path: '/learn/naive-bayes',
    title: 'Naive Bayes',
    group: 'learn',
    blurb: 'Join Detective Mochi as she sniffs a mystery bag and multiplies starting odds by each clue.',
    tags: ['Clue odds', 'Story video'],
    component: lazy(() => import('./pages/lessons/NaiveBayes')),
  },
  {
    path: '/learn/pca',
    title: 'PCA',
    group: 'learn',
    blurb: 'Spin Mochi’s flashlight to cast the sharpest 1-D shadow of floating yarn balls onto one simple line.',
    tags: ['Best shadow', 'Story video'],
    component: lazy(() => import('./pages/lessons/PCA')),
  },
  // ----------------------------------------------------------- Playground
  {
    path: '/playground/backprop',
    title: 'Backprop Microscope',
    group: 'playground',
    blurb: 'Watch blame sparks bounce backward through Mochi’s tiny brain wires so she catches the dangling fish!',
    tags: ['Chain rule', 'Story video'],
    component: lazy(() => import('./pages/playground/BackpropLab')),
  },
  {
    path: '/playground/activations-conv',
    title: 'Activations & Conv',
    group: 'playground',
    blurb: 'Ride the activation hills and slide Mochi’s 3×3 whisker magnifying glass across glowing pixels.',
    tags: ['Dimmer curves', 'CNN lens'],
    component: lazy(() => import('./pages/playground/ActivationsConvLab')),
  },
  {
    path: '/playground/neural-network',
    title: 'Neural Network Playground',
    group: 'playground',
    blurb: 'Team up helper kittens into brain layers and watch them bend straight lines around crazy spirals!',
    tags: ['Live brain', 'Story video'],
    component: lazy(() => import('./pages/playground/NeuralPlayground')),
  },
  {
    path: '/playground/digits',
    title: 'Digit Recognizer',
    group: 'playground',
    blurb: 'Draw any number 0–9 and watch Mochi center your ink and turn 784 pixels into 10 confident guesses.',
    tags: ['Draw digits', 'MNIST'],
    component: lazy(() => import('./pages/playground/DigitsLab')),
  },
  {
    path: '/playground/builder',
    title: 'Layer Builder',
    group: 'playground',
    blurb: 'Snap colored LEGO brain bricks together with hard-hat Mochi and export real runnable PyTorch code.',
    tags: ['LEGO bricks', 'PyTorch'],
    component: lazy(() => import('./pages/playground/LayerBuilder')),
  },
]

export const LEARN_ROUTES = ROUTES.filter((r) => r.group === 'learn')
export const PLAYGROUND_ROUTES = ROUTES.filter((r) => r.group === 'playground')
