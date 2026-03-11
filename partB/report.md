# Part B Report: Locally Linear Support Vector Machines

**Paper:** Locally Linear Support Vector Machines  
**Authors:** L. Ladicky, P.H.S. Torr  
**Venue:** ICML 2011  
**Student Roll Number:** 230087

---

## 1. Paper Summary

The paper addresses a fundamental trade-off in classification: linear SVMs are fast (trainable via SGD in O(n) time) but cannot capture nonlinear decision boundaries, while kernel SVMs (e.g. RBF) can model nonlinearity but suffer from a growing support vector set—experimentally shown to grow linearly with the training set—making training super-linear and prediction cost O(s*d) per sample, where s is the number of support vectors.

Locally Linear SVM (LL-SVM) bridges this gap by combining ideas from manifold learning with max-margin classification. The key insight is that if the decision boundary is smooth with bounded curvature, then in any sufficiently small region the boundary is approximately linear. The method proceeds in three stages:

1. **Anchor Point Selection:** A set of m anchor points is obtained via k-means clustering on the training data (Section 2). These anchors represent the data manifold.

2. **Local Coding:** For each point x, a sparse weight vector gamma(x) is computed using inverse Euclidean distance to the k nearest anchors, normalized so that the weights sum to 1 (Eq. 1). This encoding captures the local neighborhood structure.

3. **Locally Linear Classifier:** Instead of a single weight vector w, the classifier uses position-dependent weights: H(x) = gamma(x)^T W x + gamma(x)^T b (Eq. 8), where W is an m x n matrix (one weight vector per anchor) and b is an m-dimensional bias. This is trained via SGD with hinge loss and periodic weight decay regularization (Algorithm 1, Eq. 11-13).

On MNIST, LL-SVM achieves 1.85% error (close to LibSVM's 1.36%) while training in 81.7 seconds versus 17,500 seconds for LibSVM—a 200x speedup—and predicting in 470 microseconds versus 46 milliseconds per sample (Table 1). The complexity grows linearly with the training set size, enabling application to much larger datasets.

---

## 2. Reproduction Setup

**Dataset:** We used sklearn's `make_moons` (600 samples, 2 features, noise=0.20), which generates two interleaving half-circles that are clearly non-linearly separable. This directly mimics the "banana function" dataset shown in the paper's Figure 1. Data was split 75/25 into 450 training and 150 test samples, with stratified sampling. Features were standardized to zero mean and unit variance via `StandardScaler`, which is important because the local coding uses Euclidean distances. Labels were converted to {-1, +1} for the SVM hinge loss convention.

**Implementation:** We implemented the full LL-SVM pipeline from scratch in NumPy:
- Anchor selection via `sklearn.cluster.KMeans` (Section 2)
- Inverse-distance local coding with k nearest anchors (Eq. 1)
- The locally linear classifier H(x) = gamma(x)^T W x + gamma(x)^T b (Eq. 8)
- Stochastic gradient descent with hinge loss updates (Eq. 11-12) and periodic weight decay regularization (Eq. 13), following Algorithm 1

**Hyperparameters (defined centrally):**

| Parameter | Value | Paper Reference |
|-----------|-------|-----------------|
| Anchors (m) | 15 | Section 4: 100 on MNIST |
| Neighbors (k) | 5 | Section 4: 8 on MNIST |
| Lambda | 0.001 | Eq. 9: regularization |
| t0 | 10.0 | After Eq. 12: LR offset |
| Epochs | 20 | Section 4: 10 passes |
| Skip | 100 | Eq. 13: reg. frequency |

**Baselines:** Linear SVM (sklearn `LinearSVC`) and RBF kernel SVM (sklearn `SVC` with default parameters) were trained on the same data for comparison.

**Reproducibility:** All random operations use seed=42. The code runs top-to-bottom with no external dependencies beyond scikit-learn.

---

## 3. Reproduction Result vs Paper

### Our Results (make_moons, 450 train, 150 test)

| Method | Test Accuracy | Test Error | Precision | Recall | F1 |
|--------|--------------|------------|-----------|--------|-----|
| Linear SVM | 86.67% | 13.33% | — | — | — |
| **LL-SVM (ours)** | **96.00%** | **4.00%** | 0.96 | 0.96 | 0.96 |
| RBF SVM | 94.67% | 5.33% | — | — | — |

Training time for LL-SVM: 0.071 seconds. The model learned W with shape (15, 2) and b with shape (15,).

### Paper's Results (MNIST, 40k train, 10k test, Table 1)

| Method | Error | Training Time |
|--------|-------|---------------|
| Linear SVM | 12.00% | 1.5 s |
| LL-SVM (100 anchors) | 1.85% | 81.7 s |
| LibSVM RBF | 1.36% | 17,500 s |

### Analysis of Differences

The relative ranking is identical: Linear SVM performs worst, LL-SVM provides a dramatic improvement, and RBF kernel SVM is slightly stronger. On our data, LL-SVM actually outperforms RBF SVM (96.0% vs 94.7%), likely because the moons structure is well-suited to smooth local-linear boundaries and our anchors cover the manifold well. The absolute error numbers differ because: (1) our dataset is 2D with a simple 1D manifold, while MNIST is 784-dimensional with complex manifold structure, (2) we use only 15 anchors where the paper uses 100, (3) our noise level produces moderate overlap while MNIST has more varied difficulty across digit classes. The decision boundary visualization we produced closely resembles the paper's Figure 1, with a smooth nonlinear curve separating the two crescents and anchor points (black stars) distributed along the data manifold.

---

## 4. Ablation Findings

### Ablation 1: Number of Anchor Points (m)

The number of anchors controls the model's expressive capacity. With m=1, gamma(x) = [1] everywhere and the classifier reduces to a single global linear SVM (Section 3.1 of the paper). With increasing m, the boundary can become more complex.

| m (anchors) | Test Accuracy | Error Rate |
|-------------|--------------|------------|
| 1 | 86.67% | 13.33% |
| 3 | 90.00% | 10.00% |
| 5 | 93.33% | 6.67% |
| 10 | **96.67%** | **3.33%** |
| 15 | 96.00% | 4.00% |
| 25 | 95.33% | 4.67% |
| 40 | 96.67% | 3.33% |

At m=1, the accuracy is exactly the same as the linear SVM baseline (86.67%), confirming that the model correctly degenerates to a linear classifier. Accuracy rises steeply from m=1 to m=10, then saturates. This closely matches the paper's Figure 2, which shows performance on MNIST saturating around 100 anchors. The saturation point is lower for our data (m ~ 10) because our 2D manifold is much simpler than MNIST's 784-dimensional manifold. Beyond m=25, there is slight degradation, suggesting the onset of over-parameterization for this dataset size—consistent with Assumption 3 (sufficient data relative to model complexity).

### Ablation 2: Local Coding Scheme

The local coding gamma(x) determines how nearby anchors influence the prediction at x (Section 2, Eq. 1).

| Coding Scheme | Test Accuracy | Error Rate |
|---------------|--------------|------------|
| Inverse-distance (paper's choice) | **96.00%** | **4.00%** |
| Uniform (equal weights to k-NN) | 92.67% | 7.33% |

Inverse-distance coding outperforms uniform coding by 3.33 percentage points. This is because inverse-distance assigns higher weight to the closest anchor, so the decision at each point is dominated by the most relevant local model, producing smoother transitions between local classifiers. Uniform coding blends all k nearest anchors equally regardless of distance, which can blur the boundary in regions equidistant from anchors with conflicting local classifiers. The result supports the paper's choice of distance-based weighting and connects to the theoretical discussion in Section 2 about approximation quality of Lipschitz functions under different local codings.

---

## 5. Failure Mode

**Scenario:** Very small dataset (80 samples, noise=0.45) with too many anchors (25) relative to the training set size (56 training points after the split).

| Dataset | Linear SVM | LL-SVM | RBF SVM |
|---------|-----------|--------|---------|
| Normal (600 pts, noise=0.20) | 86.67% | **96.00%** | 94.67% |
| Failure (80 pts, noise=0.45) | **83.33%** | 75.00% | 79.17% |

On the failure dataset, LL-SVM drops from 96.0% to 75.0%—a 21 percentage-point collapse—and falls **below** the linear SVM (83.3%). This demonstrates a clear failure: the method that was best on normal data is now worst.

**Connection to assumptions (Task 1.2):**
- **Assumption 1 violated:** High noise (sigma=0.45) destroys the crescent manifold structure. Points from both classes overlap substantially, and there is no clean low-dimensional manifold for the local codings to approximate.
- **Assumption 2 violated:** With heavy class overlap, the Bayes-optimal decision boundary becomes irregular and hard to approximate with smooth local-linear pieces.
- **Assumption 3 violated:** With 25 anchors and only 56 training points, each anchor has on average just ~2 nearby training samples. The W matrix has 25 x 2 = 50 parameters plus 25 biases = 75 total parameters for only 56 training points, leading to severe overfitting. The k-means anchors are also poorly estimated with so little data.

The paper's own Table 2 acknowledges this weakness: on smaller datasets (USPS: 7,291 train, LETTER: 16,000 train), LL-SVM achieves 5.78% and 5.32% error versus 4.24% and 2.42% for competing methods, with the authors noting "LL-SVM requires more data to compete with the state-of-the-art."

**Suggested improvement:** Adaptively select m based on training set size (e.g. m <= sqrt(n_train)) and jointly tune m, k, and lambda via cross-validation, rather than fixing them a priori.

---

## 6. Reflection

**What was difficult:**
The most challenging part was getting the SGD update dimensions correct. The paper writes the update as x_t gamma(x_t)^T (Eq. 11), but since W is m x n, the gradient is actually outer(gamma_t, x_t) — shape (m, n). Getting this wrong (using outer(x_t, gamma_t) which gives n x m) produces nonsensical results without an obvious error message, since the dimensions of matrices get swapped silently in NumPy. Tuning the hyperparameters (lambda, t0, skip, number of epochs) for a small 2D problem was also non-trivial because the paper's values are tuned for MNIST with 40,000 samples and 784 dimensions. I had to experiment with different lambda and t0 values to get good convergence on the toy data.

**What surprised me:**
The ablation on anchor count was remarkably clean. Going from m=1 (86.7%) to m=10 (96.7%) shows a near-perfect monotonic improvement, and the m=1 result exactly matches the linear SVM, confirming that the implementation correctly degenerates. The 2D visualization of the decision boundary was also very satisfying — being able to see the smooth nonlinear curve with anchor points distributed along the manifold makes the paper's idea tangible in a way that MNIST error rates cannot. I was also surprised that LL-SVM slightly outperformed RBF SVM on our data (96.0% vs 94.7%), which shows that the method can be competitive even on very simple problems.

**What I would do with more time:**
First, I would run the implementation on actual MNIST with 100 anchors and 8 nearest neighbors to directly compare error rates against Table 1 (targeting the reported 1.85%). Second, I would implement the finite-dimensional kernel extension from Section 3.2, which combines local coding with kernel feature maps like the intersection kernel approximation (Eq. 16-17), and test it on bag-of-words features. Third, I would explore learned local codings — the paper mentions that reconstruction-error-minimizing codings (Roweis & Saul, 2000; Yu et al., 2009) exist as alternatives to inverse-distance weighting. Finally, I would implement the multi-class extension via one-vs-all and test on the full 10-class MNIST problem.
