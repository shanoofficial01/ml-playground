export interface QuizQuestion {
  prompt: string
  options: string[]
  answer: number
  explanation: string
}

/** Two vivid, 10th-grade-friendly Mochi-story intuition questions per topic. */
export const TOPIC_QUIZZES: Record<string, QuizQuestion[]> = {
  '/learn/gradient-descent': [
    {
      prompt: 'Mochi is walking down a steep, skinny canyon toward her sunbeam. Why does she bounce left-and-right across the walls?',
      options: [
        'Because the steepest slope points straight toward the canyon walls instead of down the flat middle',
        'Because Mochi forgot which direction is south',
        'Because her paws only move diagonally',
      ],
      answer: 0,
      explanation: 'In math terms, the gradient always points straight uphill at the steepest angle — so in a skinny canyon it aims mostly at the side walls!',
    },
    {
      prompt: 'What happens if Mochi wears rocket boots (huge Learning Rate η)?',
      options: [
        'She curls up gently inside the sunbeam every single time',
        'She takes giant leaps right past the sunbeam and bounces higher and higher',
        'She stops moving completely',
      ],
      answer: 1,
      explanation: 'Learning rate controls step size. Too big makes you overshoot the bottom; too small makes the walk painfully slow.',
    },
  ],
  '/learn/linear-regression': [
    {
      prompt: 'Mochi guesses nap time from 12 days of fish snacks using a wild degree-9 wiggly line. Why is that usually a bad guess for tomorrow?',
      options: [
        'It memorized every weird noisy Tuesday instead of learning the real everyday pattern',
        'A curvy line is always illegal in math',
        'It ignores the fish count completely',
      ],
      answer: 0,
      explanation: 'That is called overfitting! A super bendy line chases random bumps instead of the simple true rule.',
    },
    {
      prompt: 'What does the Ridge (L2) "calm-down" slider do to Mochi’s wild wavy line?',
      options: [
        'It erases half the dots from the chart',
        'It punishes huge steep weights so the curve relaxes back into a smooth, trustworthy line',
        'It makes the line zigzag even harder',
      ],
      answer: 1,
      explanation: 'L2 regularization acts like a gentle leash on the slopes — keeping the curve smooth without throwing away data.',
    },
  ],
  '/learn/logistic-regression': [
    {
      prompt: 'Why can’t a plain straight stick separate treats inside a circle from broccoli outside the circle?',
      options: [
        'Because broccoli only grows in triangles',
        'No straight line can go all the way around a ring — unless we first measure distance from the center (x₁² + x₂²)!',
        'Because the S-curve flips upside down',
      ],
      answer: 1,
      explanation: 'Once you add x₁² and x₂² as clues, the ring becomes a simple straight rule: "is distance from center small?"',
    },
    {
      prompt: 'Mochi is 99% sure a broccoli floret is a yummy fish treat! What happens next when we check her mistake?',
      options: [
        'Nothing — confidence protects her from learning',
        'Cross-Entropy gives a HUGE loud oops signal so her brain adjusts fast',
        'Her prediction drops to −10',
      ],
      answer: 1,
      explanation: 'Being confidently wrong gets punished hard by Cross-Entropy loss, giving a strong push back toward the truth.',
    },
  ],
  '/learn/knn': [
    {
      prompt: 'Mochi asks ONLY k = 1 closest cat whether a yard is safe, and that one cat happens to be grumpy. What happens when she asks k = 15 cats instead?',
      options: [
        'One weird neighbor stops tricking her, so the map becomes much smoother',
        'The map splits into tiny polka dots everywhere',
        'Mochi forgets where every house is',
      ],
      answer: 0,
      explanation: 'Bigger k means a bigger group vote — noisy weirdos get outvoted, making the boundary smoother and calmer.',
    },
    {
      prompt: 'Suppose Clue 1 is "distance in meters (1–5)" and Clue 2 is "cat hair count (1,000–5,000)". What goes wrong if we don’t rescale them?',
      options: [
        'Hair count is so huge it completely drowns out distance',
        'Distance turns negative',
        'KNN refuses to run',
      ],
      answer: 0,
      explanation: 'KNN just measures ruler distance — bigger numbers dominate unless every clue uses a similar scale!',
    },
  ],
  '/learn/kmeans': [
    {
      prompt: 'Mochi drops balls into the nearest basket, then slides each basket to the middle of its balls. Why does this loop ALWAYS stop eventually?',
      options: [
        'Because Mochi gets sleepy after 5 turns',
        'Every single turn makes balls closer to their baskets (lower WCSS), and you can’t keep shrinking forever',
        'Baskets always end up in the exact same corner',
      ],
      answer: 1,
      explanation: 'Both steps only lower (never increase) the total squared distance from toys to baskets — so the game always settles down.',
    },
    {
      prompt: 'Why is the "K-Means++" starting trick better than plopping baskets down blindly at random?',
      options: [
        'It spreads starting baskets far apart so two don’t fight over the same toy pile',
        'It turns circles into squares',
        'It counts the exact number of baskets automatically',
      ],
      answer: 0,
      explanation: 'Smart spread-out starting spots prevent two baskets from getting stuck inside one clump while ignoring another.',
    },
  ],
  '/learn/decision-tree': [
    {
      prompt: 'If a snack box has 10 salmon treats and 0 broccoli florets, what is its "messiness" (Gini impurity)?',
      options: [
        '0.50 (super messy)',
        '0.00 (100% pure — every snack is the same!)',
        '1.00 (broken box)',
      ],
      answer: 1,
      explanation: 'Gini = 0 means zero surprise! Pull any snack out without looking and you already know what it is.',
    },
    {
      prompt: 'Why do Decision Tree maps look like blocky Minecraft staircases instead of smooth curves?',
      options: [
        'Each Yes/No question only checks one clue at a time (left/right OR up/down)',
        'Computers cannot draw diagonal lines',
        'Every leaf holds exactly 1 snack',
      ],
      answer: 0,
      explanation: 'Every split is a straight vertical or horizontal cut, so copying a diagonal line takes lots of little stair steps.',
    },
  ],
  '/learn/svm': [
    {
      prompt: 'Mochi builds the widest possible safety hallway between cats and dogs. Which animals ACTUALLY hold up the hallway ropes?',
      options: [
        'Every animal in the whole park',
        'Only the closest front-row animals touching or inside the hallway (the Support Vectors!)',
        'Only the sleepy animals in the very back',
      ],
      answer: 1,
      explanation: 'Move or delete a cat way in the back — the hallway doesn’t budge a millimeter! Only support vectors matter.',
    },
    {
      prompt: 'What happens in RBF (curved) mode when you turn γ (sharpness) way up?',
      options: [
        'Every single animal gets its own tiny tight bubble — classic overfitting!',
        'The rope turns completely straight',
        'All cats and dogs turn the same color',
      ],
      answer: 0,
      explanation: 'High γ makes each point’s bubble shrink so small that the boundary memorizes individual dots instead of the big pattern.',
    },
  ],
  '/learn/naive-bayes': [
    {
      prompt: 'Detective Mochi assumes "smells fishy" and "makes a crinkle sound" are totally unrelated clues. Why do people call that "naive"?',
      options: [
        'Because Mochi forgot to check the bag color',
        'In real life, clues often go together — treating them as independent is a simple shortcut (which still works great!)',
        'Because Bayes’ rule only works on coins',
      ],
      answer: 1,
      explanation: 'Assuming clues are independent keeps the math super fast and forces the bell-curve ovals to stay straight up-and-down.',
    },
    {
      prompt: 'What changes when we switch from Naive Bayes to "Full Cov (QDA)"?',
      options: [
        'The class ovals can now tilt sideways to hug slanted clusters',
        'The algorithm deletes half the training points',
        'It stops using probability altogether',
      ],
      answer: 0,
      explanation: 'Allowing covariance between x₁ and x₂ lets Detective Mochi notice when two clues rise and fall together.',
    },
  ],
  '/learn/pca': [
    {
      prompt: 'Mochi shines a flashlight onto a flat wall to cast 1-D shadows of floating yarn balls. Which angle is PC1?',
      options: [
        'The angle where the shadows spread out the widest with the least squishing error',
        'Always straight up at 90 degrees',
        'The angle that squishes every yarn ball onto the exact same spot',
      ],
      answer: 0,
      explanation: 'Maximum spread and shortest perpendicular drop lines are two sides of the exact same coin — that’s PC1!',
    },
    {
      prompt: 'Suppose one clue is measured in tiny millimeters (1–1000) and another in meters (0.1–2). Why should we standardize first?',
      options: [
        'Otherwise millimeters look 1000× more dramatic just because of the ruler we picked!',
        'PCA crashes on decimals',
        'Standardizing turns ovals into triangles',
      ],
      answer: 0,
      explanation: 'Putting both clues on the same fair scale (z-scores) keeps big units from hogging PC1.',
    },
  ],
  '/playground/backprop': [
    {
      prompt: 'Mochi misses a dangling fish treat. How does her brain know which wire to tweak?',
      options: [
        'It traces the blame backward step-by-step using the Chain Rule: (blame ahead) × (local slope)',
        'It cuts every wire at random until she gets lucky',
        'It only ever changes the very last wire',
      ],
      answer: 0,
      explanation: 'Every neuron simply multiplies the blame arriving from the right by its own local sensitivity — that’s backpropagation!',
    },
    {
      prompt: 'In the "Dead ReLU" scenario, neuron h₁ has slope 0. Why can’t w₁₁ learn a single thing?',
      options: [
        'Because multiplying ANY blame by 0 equals 0 — the blame message dies right at h₁!',
        'Because ReLU deletes the fish treat',
        'Because the learning rate becomes negative',
      ],
      answer: 0,
      explanation: 'If a neuron’s local gate is shut (derivative = 0), zero gradient slips back to its incoming wires.',
    },
  ],
  '/playground/activations-conv': [
    {
      prompt: 'Why does Sigmoid make deep neural networks super sleepy ("vanishing gradient") when z is big like +5?',
      options: [
        'On the flat ends of the S-curve, the slope is practically 0 — so blame shrinks to nothing as it travels back!',
        'Sigmoid always outputs −100',
        'It forgets the target label',
      ],
      answer: 0,
      explanation: 'Even at its steepest middle point, Sigmoid’s slope is only 0.25. On the flat tails it drops near 0.01!',
    },
    {
      prompt: 'When Mochi slides a "Vertical Edge" magnifying glass across a blank solid-white wall, what number does she get?',
      options: [
        'Zero! The −1 and +1 sides completely cancel out when every pixel is the same',
        'A giant glowing +99 spike',
        'The width of the whole picture',
      ],
      answer: 0,
      explanation: 'Edge filters only wake up when one side is brighter than the other!',
    },
  ],
  '/playground/neural-network': [
    {
      prompt: 'What happens if you stack 5 brain layers using ONLY "Linear" (no bending) on the Spiral yard?',
      options: [
        'It solves the spiral instantly',
        'All 5 layers mash together into one boring straight fence!',
        'The dots turn into a circle',
      ],
      answer: 1,
      explanation: 'Straight line + straight line = still a straight line! Non-linear activations like tanh and ReLU let networks bend.',
    },
    {
      prompt: 'What does turning on L2 (weight decay) do for Mochi’s fence?',
      options: [
        'Keeps fence weights gentler and smoother so she doesn’t build weird spikes around single noisy dots',
        'Adds 10 extra hidden layers',
        'Freezes the loss curve flat',
      ],
      answer: 0,
      explanation: 'Gentle weights generalize way better to brand-new test dots the network has never seen.',
    },
  ],
  '/playground/digits': [
    {
      prompt: 'Why do we slide Mochi’s drawn digit right into the center of the 28×28 box before checking it?',
      options: [
        'Because this simple network compares exact pixel spots — an off-center 7 hits totally different wires!',
        'Because black ink only works in the middle',
        'To erase curves from numbers',
      ],
      answer: 0,
      explanation: 'A basic flat MLP isn’t shift-proof yet — centering matches how real MNIST training digits sit in the box.',
    },
    {
      prompt: 'What does the Softmax step do to the 10 raw digit scores?',
      options: [
        'Turns them into friendly percentages that always add up to 100%',
        'Deletes 9 digits from memory',
        'Blurs the drawn picture',
      ],
      answer: 0,
      explanation: 'Softmax amplifies the winning score and scales all 10 bars so you can read them like real confidence odds.',
    },
  ],
  '/playground/builder': [
    {
      prompt: 'Why does the builder complain if you plug a Linear brick straight after a Conv2d brick?',
      options: [
        'Conv2d hands over a 3-D stack of photo sheets [C, H, W], while Linear wants one flat list of numbers [F]!',
        'Linear bricks don’t like blue blocks',
        'You always need Dropout first',
      ],
      answer: 0,
      explanation: 'A Flatten brick unrolls those 2-D photo sheets into one straight line of numbers so Linear can read them.',
    },
    {
      prompt: 'A 32×32 photo goes through a 5×5 sliding window with no padding (padding=0, stride=1). How wide is the output?',
      options: ['32', '28', '16'],
      answer: 1,
      explanation: 'A 5-wide window trims 2 pixels from each edge: (32 − 5)/1 + 1 = 28!',
    },
  ],
}
