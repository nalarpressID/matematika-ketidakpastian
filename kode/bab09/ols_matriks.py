import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(92)
n = 200
x1 = rng.normal(10, 3, n)
x2 = 0.6 * x1 + rng.normal(0, 2, n)               # x2 berkorelasi dengan x1
y = 5 + 1.5 * x1 - 2.0 * x2 + rng.normal(0, 3, n)

X = np.column_stack([np.ones(n), x1, x2])          # matriks desain n x 3  #<1>
XtX = X.T @ X
beta = np.linalg.solve(XtX, X.T @ y)               # (X'X)^{-1} X'y  #<2>
e = y - X @ beta
s2 = e @ e / (n - X.shape[1])                      # pembagi n - p  #<3>
se = np.sqrt(np.diag(s2 * np.linalg.inv(XtX)))     # galat baku dari s^2 (X'X)^{-1}
print("beta dari rumus :", beta.round(3), " se:", se.round(3))

m = sm.OLS(y, X).fit()                             #<4>
print("beta statsmodels:", m.params.round(3), " se:", m.bse.round(3))

H = X @ np.linalg.inv(XtX) @ X.T                   # matriks topi  #<5>
print(f"jejak matriks topi = {np.trace(H):.3f} (= banyak parameter)")
print(f"X' e = {(X.T @ e).round(10)}")
