# Data Directory

## Datasets Used

All datasets are generated programmatically using scikit-learn utilities:

1. **make_moons** — Two interleaving half-circles (Task 2, Task 3).  
   Non-linearly separable, mimics the "banana function" dataset from the paper (Figure 1).
2. **make_classification** — Multi-cluster synthetic data (Task 3.2 failure mode).

No external files need to be downloaded. Every notebook generates its own data in-code.

## Preprocessing

- Features are standardized to zero mean and unit variance (`StandardScaler`).
- Labels are converted to {-1, +1} for SVM convention (paper Eq. 4).
