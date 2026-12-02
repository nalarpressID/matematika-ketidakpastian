import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rng = np.random.default_rng(90)
n = 1000
kemampuan = rng.normal(0, 1, n)                          # kemampuan awal (baku)  #<1>
p_les = 1 / (1 + np.exp(-(-0.3 + 1.2 * kemampuan)))  # yang mampu lebih sering ikut les
les = (rng.random(n) < p_les).astype(int)
nilai = 70 + 2.0 * les + 6.0 * kemampuan + rng.normal(0, 5, n)  # efek les SEBENARNYA = 2  #<2>
df = pd.DataFrame({"les": les, "kemampuan": kemampuan, "nilai": nilai})

print(df.groupby("les")[["kemampuan", "nilai"]].mean().round(2))       #<3>
m1 = smf.ols("nilai ~ les", data=df).fit()
m2 = smf.ols("nilai ~ les + kemampuan", data=df).fit()                 #<4>
for nama, m in [("nilai ~ les", m1), ("nilai ~ les + kemampuan", m2)]:
    lo, hi = m.conf_int().loc["les"]
    print(f"{nama:<24}: koef les = {m.params['les']:.2f}  IK95% [{lo:.2f}, {hi:.2f}]")
