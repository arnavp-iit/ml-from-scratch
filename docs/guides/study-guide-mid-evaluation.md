# Mid Evaluation Prep (online, 3rd week of December)

This checklist is a best guess at the standard topics. **The club's topics PDF is what counts.** Keep that PDF
on your laptop and don't commit it: it's the club's material, not yours.

Each section links to the matching page in this repo's docs:
[foundations](../foundations/math-for-ml.md) · [metrics](../algorithms/00-metrics.md) ·
[linear](../algorithms/01-linear-regression.md) · [logistic](../algorithms/02-logistic-regression.md) ·
[KNN](../algorithms/03-knn.md) · [K-Means](../algorithms/04-kmeans.md) · [trees](../algorithms/05-decision-tree.md) ·
[neural nets](../algorithms/06-neural-network.md) · [optimizers](../algorithms/07-optimizers.md)

Good free resources:
- Andrew Ng, *Machine Learning Specialization* (Coursera, free to audit): regression, logistic regression, neural nets
- StatQuest (YouTube): decision trees, KNN, K-means, metrics. Very clear.
- 3Blue1Brown, *Neural Networks* series (YouTube): backpropagation intuition
- *Mathematics for Machine Learning* (free PDF at mml-book.github.io)

## Checklist

### Foundations
- [ ] Vectors, matrices, matrix multiplication, transpose; shapes `(n_samples, n_features)`
- [ ] Derivatives, partial derivatives, chain rule, gradient
- [ ] Gradient descent: update rule `w ← w − α·∂L/∂w`, effect of learning rate α
- [ ] Batch vs mini-batch vs stochastic gradient descent
- [ ] Train / validation / test split; overfitting vs underfitting; bias–variance
- [ ] Feature scaling (standardisation) and why gradient descent needs it
- [ ] NumPy: broadcasting, vectorisation (no Python loops over samples)

### Linear & polynomial regression
- [ ] Model `ŷ = Xw + b`; MSE loss; gradient of MSE w.r.t. w and b
- [ ] Normal equation `w = (XᵀX)⁻¹Xᵀy` vs gradient descent
- [ ] Polynomial features; high degree → overfitting; L2 regularisation (ridge)

### Logistic regression
- [ ] Sigmoid; output as a probability; decision threshold
- [ ] Binary cross-entropy loss and its gradient (it's `Xᵀ(ŷ − y)/n`, same form as linear!)
- [ ] Multi-class: one-vs-rest or softmax

### Neural networks
- [ ] Layers, weights, biases, activations (ReLU, sigmoid, tanh, softmax)
- [ ] Forward pass; backpropagation (chain rule layer by layer)
- [ ] Weight initialisation (why not all zeros? He/Xavier)
- [ ] Vanishing gradients

### Decision trees
- [ ] Gini impurity, entropy, information gain
- [ ] Choosing the best split; stopping criteria (max depth, min samples)
- [ ] Regression trees (variance reduction)

### KNN & K-Means
- [ ] Euclidean / Manhattan distance; choosing k; why scaling matters
- [ ] K-Means steps (assign → update → repeat); inertia; elbow method; k-means++ init

### Metrics
- [ ] MAE, MSE, RMSE, R²
- [ ] Confusion matrix, accuracy, precision, recall, F1, balanced accuracy
- [ ] Why accuracy misleads on imbalanced data

### Optimizers (optional section)
- [ ] Momentum, RMSProp, Adam update equations
- [ ] Batch normalisation, dropout: what problem each solves
