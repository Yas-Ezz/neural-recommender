# Feature-Augmented Matrix Factorization Recommender

This repository contains the source code and error analysis for a hybrid recommender system trained on the MovieLens 100K dataset. It features a custom SGD-based Matrix Factorization algorithm that integrates TF-IDF title and genre features to mitigate item cold-start problems.

- `notebooks/`: Contains EDA, baseline comparisons (User/Item CF, SVD, NMF), and specific Error Analysis on Cold vs. Warm users.
- `src/`: Core training loops for the Feature-Augmented MF.