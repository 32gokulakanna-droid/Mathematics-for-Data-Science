import numpy as np
import pandas as pd
from scipy import stats

# TASK 1 – LINEAR ALGEBRA
print("--- TASK 1 ---")
va, vb = np.array([2, 4, 6]), np.array([1, 3, 5])
ma = np.array([[2, 1, 3], [1, 0, 2], [4, 1, 1]])
mb = np.array([[1, 2, 0], [3, 1, 4], [2, 5, 1]])

print("Vec Add:", va + vb, "\nVec Sub:", va - vb, "\nDot Product:", np.dot(va, vb))
print("Mat Add:\n", ma + mb, "\nMat Mult:\n", ma @ mb)

det_a = np.linalg.det(ma)
print(f"Determinant: {det_a:.4f}")
print("Inverse:\n", np.linalg.inv(ma) if not np.isclose(det_a, 0) else "Singular")

evals, evecs = np.linalg.eig(ma)
print("Eigenvalues:", evals, "\nEigenvectors:\n", evecs)

# TASK 2 – PROBABILITY
print("\n--- TASK 2 ---")
print("Prob of Success:", 0.65)
print("P(Purchase | Premium):", 0.80)

# Bayes' Theorem
P_A, P_B, P_B_given_A = 0.40, 0.62, 0.80
print(f"Bayes P(Premium | Purchase): {(P_B_given_A * P_A) / P_B:.4f}")

# Simulations & Distributions
print("Binomial (10 samples):", np.random.binomial(20, 0.65, 1000)[:10])
print("Normal (5 samples):", np.random.normal(50, 10, 1000)[:5])
print("Uniform (5 samples):", np.random.uniform(0, 1, 1000)[:5])

# TASK 3 – DESCRIPTIVE STATISTICS
print("\n--- TASK 3 ---")
data = [120, 135, 150, 145, 160, 155, 170, 165, 180, 175, 190, 200, 210, 195, 185, 175, 165, 155, 145, 135]

print(f"Mean: {np.mean(data)} | Median: {np.median(data)} | Mode: {stats.mode(data, keepdims=True).mode[0]}")
print(f"Range: {np.ptp(data)} | Variance: {np.var(data):.4f} | Std Dev: {np.std(data):.4f}")

skew, kurt = stats.skew(data), stats.kurtosis(data)
print(f"Skewness: {skew:.4f} | Kurtosis: {kurt:.4f}")
print("Shape: " + ("Symmetric" if np.isclose(skew, 0, atol=0.1) else "Positively Skewed" if skew > 0 else "Negatively Skewed"))