import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(91)
n = 20_000
def koef_x(y, *kolom):                          # koefisien X dari regresi OLS  #<1>
    return sm.OLS(y, sm.add_constant(np.column_stack(kolom))).fit().params[1]

# (a) konfonder: Z -> X, Z -> Y, X -> Y (efek 1)  #<2>
z = rng.normal(size=n); x = z + rng.normal(size=n); y = 1.0 * x + 2 * z + rng.normal(size=n)
print(f"konfonder : tanpa Z {koef_x(y, x):.2f} | dengan Z {koef_x(y, x, z):.2f} | efek total 1")

# (b) mediator: X -> M -> Y dan X -> Y  #<3>
x = rng.normal(size=n); m = 0.8 * x + rng.normal(size=n); y = 0.5 * x + 1.0 * m + rng.normal(size=n)
print(f"mediator  : tanpa M {koef_x(y, x):.2f} | dengan M {koef_x(y, x, m):.2f} | efek total 1,3")

# (c) collider: X -> C <- Y, dan X TIDAK memengaruhi Y  #<4>
x = rng.normal(size=n); y = rng.normal(size=n); c = x + y + rng.normal(size=n)
print(f"collider  : tanpa C {koef_x(y, x):.2f} | dengan C {koef_x(y, x, c):.2f} | efek total 0")
terpilih = c > 1.5                               # seleksi pada collider  #<5>
print(f"            korelasi X,Y seluruh data {np.corrcoef(x, y)[0, 1]:.2f} | "
      f"hanya C > 1,5 {np.corrcoef(x[terpilih], y[terpilih])[0, 1]:.2f}")
