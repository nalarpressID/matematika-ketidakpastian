import numpy as np
import statsmodels.formula.api as smf
from data_kelulusan import buat_data

df = buat_data()                                                 # 800 mahasiswa  #<1>
lpm = smf.ols("lulus ~ ipk1", data=df).fit()              # regresi linear biasa  #<2>
logit = smf.logit("lulus ~ ipk1", data=df).fit(disp=0)        # regresi logistik  #<3>

print(f"model peluang linear: lulus = {lpm.params['Intercept']:.3f} + {lpm.params['ipk1']:.3f} ipk1")
print(f"regresi logistik    : logit = {logit.params['Intercept']:.3f} + {logit.params['ipk1']:.3f} ipk1")
for ipk in [1.8, 2.5, 3.0, 3.5, 4.0]:                                             #<4>
    p_lpm = lpm.params["Intercept"] + lpm.params["ipk1"] * ipk
    p_log = logit.predict({"ipk1": [ipk]})[0]
    print(f"  IPK {ipk:.1f}: linear {p_lpm:6.3f}   logistik {p_log:.3f}")
print(f"prediksi linear di luar [0, 1]: {np.mean((lpm.fittedvalues < 0) | (lpm.fittedvalues > 1)):.1%}")
