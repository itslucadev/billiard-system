import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm

# Your points (trajectory)
points = np.array(
    [
        [100, 200],
        [110, 210],
        [120, 215],
        [130, 220],
        [140, 218],
        [150, 216],
        [160, 214],
        [170, 213],
    ],
    dtype=np.float32,
)

x = points[:, 0]
y = points[:, 1]

# LOWESS smoothing (fraction controls the smoothing span: 0 < frac < 1)
lowess = sm.nonparametric.lowess
smoothed = lowess(y, x, frac=0.5)  # y first, then x

# Extract smoothed x and y
x_smooth = smoothed[:, 0]
y_smooth = smoothed[:, 1]

# Plot
plt.plot(x, y, "bo", label="Original Points")
plt.plot(x_smooth, y_smooth, "r-", label="LOESS Smoothed Curve")
plt.gca().invert_yaxis()
plt.legend()
plt.title("LOESS (LOWESS) Curve Fitting")
plt.show()
