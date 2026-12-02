import numpy as np
import statsmodels.api as sm
from data_kelulusan import buat_data

df = buat_data()
X = sm.add_constant(df[["ipk1", "kerja", "beasiswa", "jarak"]]).to_numpy()
y = df["lulus"].to_numpy()

beta = np.zeros(X.shape[1])                        # mulai dari nol  #<1>
for it in range(1, 26):
    eta = X @ beta
    mu = 1 / (1 + np.exp(-eta))                    # rerata dari prediktor linear
    w = mu * (1 - mu)                              # bobot = varians Bernoulli  #<2>
    z = eta + (y - mu) / w                    # respons kerja (working response)  #<3>
    beta_baru = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))  # OLS berbobot
    ubah = np.max(np.abs(beta_baru - beta))
    beta = beta_baru
    ll = np.sum(y * eta - np.log1p(np.exp(eta)))
    print(f"iterasi {it}: log-lik (sebelum update) = {ll:9.3f}, perubahan maks = {ubah:.2e}")
    if ubah < 1e-8:                                #<4>
        break

se = np.sqrt(np.diag(np.linalg.inv(X.T @ (w[:, None] * X))))  # dari informasi Fisher  #<5>
glm = sm.GLM(y, X, family=sm.families.Binomial()).fit()
print("IRLS sendiri:", beta.round(4), "\n   statsmodels:", glm.params.round(4))
print("se sendiri  :", se.round(4), "\n   statsmodels:", glm.bse.round(4))
