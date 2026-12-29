export interface QuizQuestion {
  prompt: string
  options: string[]
  answer: number
  explanation: string
}

/** Two high-signal intuition questions per topic (all 14 modules). */
export const TOPIC_QUIZZES: Record<string, QuizQuestion[]> = {
  '/learn/gradient-descent': [
    {
      prompt: 'Why does plain SGD zig-zag across a steep, elongated valley?',
      options: [
        'Its gradient points mostly toward the steep walls rather than along the flat floor',
        'It forgets to divide by the batch size',
        'It always uses a negative learning rate on the y-axis',
      ],
      answer: 0,
      explanation: 'The gradient is perpendicular to the contour lines, so in a narrow valley it bounces sharply across the steep direction while creeping slowly along the valley floor.',
    },
    {
      prompt: 'What does Momentum add to a gradient descent update?',
      options: [
        'It randomly flips the sign of gradients to escape valleys',
        'A running velocity that cancels oscillations and accelerates consistent directions',
        'It freezes the learning rate at exactly 1.0',
      ],
      answer: 1,
      explanation: 'Averaging past gradients causes opposing wall bounces to cancel out while steady downhill components add up.',
    },
  ],
  '/learn/linear-regression': [
    {
      prompt: 'Why is a degree-9 polynomial on 12 noisy points usually a bad model?',
      options: [
        'It cannot pass through the data points',
        'It over-fits noise and swings wildly between points (high variance)',
        'Polynomial features break the closed-form normal equation',
      ],
      answer: 1,
      explanation: 'With nearly as many parameters as points, the curve chases random noise rather than the true underlying trend.',
    },
    {
      prompt: 'In Ridge (L2) regression, why do we skip penalizing the intercept w₀?',
      options: [
        'Penalizing w₀ would arbitrarily pull predictions toward zero instead of simplifying slope wiggle',
        'The intercept is always equal to 1',
        'Intercept gradients do not exist',
      ],
      answer: 0,
      explanation: 'Shifting a curve up or down does not increase its complexity; only large feature weights create wild oscillations.',
    },
  ],
  '/learn/logistic-regression': [
    {
      prompt: 'How can logistic regression separate nested circles without becoming a neural network?',
      options: [
        'By raising the learning rate above 10',
        'By adding non-linear features like x₁² and x₂² so the circle becomes linear in feature space',
        'By removing the sigmoid function',
      ],
      answer: 1,
      explanation: 'A circle satisfies x₁² + x₂² = r², which is a straight linear threshold once x₁² and x₂² are inputs.',
    },
    {
      prompt: 'What happens to the gradient (p̂ − y) when a model is very confident and wrong?',
      options: [
        'It becomes large, pushing weights strongly in the right direction',
        'It shrinks to zero immediately',
        'It stays permanently negative',
      ],
      answer: 0,
      explanation: 'Cross-entropy cancels the flat tail derivative of sigmoid, leaving a clean gradient proportional to the prediction error (p̂ − y).',
    },
  ],
  '/learn/knn': [
    {
      prompt: 'What typically happens when you change k from 1 to 25 on noisy data?',
      options: [
        'The boundary becomes much more jagged and memorizes outliers',
        'The boundary becomes smoother, reducing variance (over-fitting) but potentially increasing bias',
        'Training takes 25× longer because KNN solves an optimization loop',
      ],
      answer: 1,
      explanation: 'Larger k averages more neighbors together, smoothing out isolated noisy points at the cost of blurring tight corners.',
    },
    {
      prompt: 'Why is feature scaling crucial before running KNN?',
      options: [
        'Otherwise a feature measured in thousands dominates the distance calculation',
        'Distances cannot be computed on negative numbers',
        'KNN only works when values are between 0 and 1',
      ],
      answer: 0,
      explanation: 'Euclidean distance adds squared differences directly; a wide-scale column drowns out smaller-scale but informative columns.',
    },
  ],
  '/learn/kmeans': [
    {
      prompt: 'Why is K-Means guaranteed to stop after a finite number of steps?',
      options: [
        'It always stops at exactly 10 iterations',
        'Both Assign and Update can only lower (never raise) WCSS inertia across finite partitions',
        'Centroids move at constant speed until they hit zero',
      ],
      answer: 1,
      explanation: 'Each phase monotonically reduces or preserves the total squared distance to assigned centroids.',
    },
    {
      prompt: 'What problem does K-Means++ solve compared to random centroid initialization?',
      options: [
        'It automatically finds the exact number of clusters k',
        'It spreads starting centroids far apart to avoid poor local minima',
        'It lets K-Means handle non-spherical spirals',
      ],
      answer: 1,
      explanation: 'Random picks can place two centroids inside one blob and starve another; K-Means++ favors well-separated seeds.',
    },
  ],
  '/learn/decision-tree': [
    {
      prompt: 'What does a Gini impurity of 0.0 inside a leaf node mean?',
      options: [
        'Classes are split 50/50 inside the leaf',
        'The leaf is completely pure — every training point in it belongs to one class',
        'The tree could not find any valid split',
      ],
      answer: 1,
      explanation: 'When one class has proportion p = 1, G = 1 − 1² = 0.',
    },
    {
      prompt: 'Why do decision trees create staircase-shaped diagonal boundaries?',
      options: [
        'Each node splits on a single coordinate (x ≤ t or y ≤ t), making axis-aligned rectangles',
        'They cannot handle continuous numbers',
        'Entropy always prefers diagonal angles',
      ],
      answer: 0,
      explanation: 'Approximating a diagonal or curved boundary requires stacking many horizontal and vertical box cuts.',
    },
  ],
  '/learn/svm': [
    {
      prompt: 'Which training points actually control the position of an SVM boundary?',
      options: [
        'Every single point equally',
        'Only the support vectors (points on or inside the margin with αᵢ > 0)',
        'Only the points farthest from the boundary',
      ],
      answer: 1,
      explanation: 'Deleting a non-support vector far from the street does not change the learned SVM boundary at all.',
    },
    {
      prompt: 'With an RBF kernel, what happens if you crank γ (gamma) very high?',
      options: [
        'Each point influences only a tiny neighborhood, creating over-fit islands',
        'The boundary flattens into a straight line',
        'Training ignores the C penalty completely',
      ],
      answer: 0,
      explanation: 'Large γ makes exp(−γ‖a−b‖²) decay rapidly with distance, turning the decision surface overly wiggly.',
    },
  ],
  '/learn/naive-bayes': [
    {
      prompt: 'What makes Gaussian Naive Bayes "naive"?',
      options: [
        'It assumes every class has the exact same mean',
        'It assumes features are conditionally independent given the class (axis-aligned ellipses)',
        'It ignores class prior probabilities',
      ],
      answer: 1,
      explanation: 'Factoring P(x₁, x₂ | c) = P(x₁ | c)·P(x₂ | c) sets off-diagonal covariance to zero, forcing ellipses to align with the axes.',
    },
    {
      prompt: 'What advantage does Full Covariance (QDA) gain over Naive Bayes?',
      options: [
        'It can tilt its ellipses to capture correlation between x₁ and x₂ within each class',
        'It needs fewer parameters per class',
        'It never assumes a Gaussian shape',
      ],
      answer: 0,
      explanation: 'Modeling the full 2×2 covariance matrix lets each class ellipse rotate to hug diagonal clusters.',
    },
  ],
  '/learn/pca': [
    {
      prompt: 'What geometric property defines the first principal component (PC1)?',
      options: [
        'It maximizes variance of projected points and simultaneously minimizes perpendicular reconstruction error',
        'It always passes through the origin (0, 0) regardless of data mean',
        'It separates orange and blue class labels maximally',
      ],
      answer: 0,
      explanation: 'By the Pythagorean theorem, maximizing variance along PC1 is equivalent to minimizing squared residual distance to the PC1 line.',
    },
    {
      prompt: 'Why might you standardize features before running PCA?',
      options: [
        'To turn non-linear spirals into straight lines',
        'So a feature measured in larger units does not dominate PC1 purely because of scale',
        'Because covariance matrices require integer values',
      ],
      answer: 1,
      explanation: 'PCA maximizes raw variance unless you z-score features first to give every column variance 1.',
    },
  ],
  '/playground/backprop': [
    {
      prompt: 'What is the core rule backpropagation uses to compute every weight gradient?',
      options: [
        'The chain rule — multiplying the upstream gradient by the node’s local derivative',
        'Guessing random tweaks and checking if loss drops',
        'Inverting the entire network weight matrix at once',
      ],
      answer: 0,
      explanation: 'Each node only needs the gradient arriving from ahead and its own simple local slope.',
    },
    {
      prompt: 'Why does a dead ReLU neuron (z < 0) stop learning completely?',
      options: [
        'Its forward value explodes to infinity',
        'Its local derivative is 0, so the chain rule multiplies every incoming gradient by 0',
        'ReLU cannot be used with squared error loss',
      ],
      answer: 1,
      explanation: 'When z < 0, slope d(ReLU)/dz = 0, which blocks gradient flow back into that neuron’s weights.',
    },
  ],
  '/playground/activations-conv': [
    {
      prompt: 'Why do deep networks with Sigmoid activations suffer from vanishing gradients?',
      options: [
        'Sigmoid’s peak derivative is only 0.25 and shrinks near 0 when |z| is large',
        'Sigmoid outputs negative numbers too often',
        'Sigmoid is discontinuous at z = 0',
      ],
      answer: 0,
      explanation: 'Multiplying many derivatives ≤ 0.25 across layers rapidly shrinks gradients toward zero.',
    },
    {
      prompt: 'What does a vertical-edge 3×3 convolution kernel output over a flat uniform region?',
      options: [
        'Very large positive values',
        'Near zero, because positive and negative weights cancel out on equal pixels',
        'The maximum pixel intensity',
      ],
      answer: 1,
      explanation: 'Edge detectors sum to zero (e.g. −1, 0, +1), firing strongly only where brightness changes across the window.',
    },
  ],
  '/playground/neural-network': [
    {
      prompt: 'What happens if you stack 5 hidden layers with Linear activations on the Spiral dataset?',
      options: [
        'It learns the spiral 5× faster',
        'The whole network collapses into one single straight line',
        'It automatically switches to ReLU',
      ],
      answer: 1,
      explanation: 'A composition of linear matrix multiplications is still just a single linear transformation — non-linearity is what bends space.',
    },
    {
      prompt: 'What does L2 regularization (weight decay) encourage during training?',
      options: [
        'Smaller, smoother weights that resist memorizing noisy outliers',
        'Setting the learning rate to zero after epoch 10',
        'Adding extra hidden layers automatically',
      ],
      answer: 0,
      explanation: 'Penalizing large squared weights keeps decision boundaries smoother and often narrows the train/test loss gap.',
    },
  ],
  '/playground/digits': [
    {
      prompt: 'Why does the drawing pad center your stroke by center-of-mass inside 28×28?',
      options: [
        'To make the canvas look prettier',
        'Because dense pixel weights expect digits centered in the same frame as real MNIST samples',
        'To invert black and white pixels',
      ],
      answer: 1,
      explanation: 'A plain MLP is not translation-invariant; shifting a digit off-center feeds pixels into completely different weights.',
    },
    {
      prompt: 'What is the role of the Softmax layer on the 10 digit outputs?',
      options: [
        'It turns 10 raw scores (logits) into positive probabilities that sum to 1',
        'It deletes the smallest 9 weights',
        'It converts 28×28 images into 14×14 thumbnails',
      ],
      answer: 0,
      explanation: 'Exponentiating and normalizing makes output probabilities interpretable and pairs cleanly with cross-entropy loss.',
    },
  ],
  '/playground/builder': [
    {
      prompt: 'Why must you insert a Flatten (or Global Average Pool) layer between Conv2d and Linear?',
      options: [
        'Conv2d outputs a 4-D tensor [N, C, H, W], whereas a classifier head expects a 2-D vector [N, F]',
        'Linear layers cannot hold bias parameters after Conv2d',
        'Flatten cuts the number of classes in half',
      ],
      answer: 0,
      explanation: 'Flattening collapses channels, height, and width into one feature vector per sample in the batch.',
    },
    {
      prompt: 'If a 32×32 image enters Conv2d(kernel=5, stride=1, padding=0), what is the output height?',
      options: ['32', '28', '16'],
      answer: 1,
      explanation: 'Using H_out = ⌊(32 + 2·0 − 5) / 1⌋ + 1 = 27 + 1 = 28.',
    },
  ],
}
