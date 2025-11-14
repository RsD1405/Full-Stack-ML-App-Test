"""
Here we generate a synthetic regression dataset that isn't just a straight line.
It has multiple features, noise, and non-uniform distributions.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# 3-feature regression dataset
n = 1000
X1 = rng.normal(0, 1, n)
X2 = rng.uniform(-3, 3, n)
X3 = rng.normal(5, 2, n)

# true function
y = 4.2*X1 - 1.7*X2 + 0.3*X3 + rng.normal(0, 0.5, n)

df = pd.DataFrame({"x1":X1, "x2":X2, "x3":X3, "y":y})
df.to_csv("dataset.csv", index=False)

# Run: python data_gen.py -> you have a legit CSV dataset