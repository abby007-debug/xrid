import json, numpy as np
with open(r"C:\Users\DELL\Downloads\opxrd\USC\pattern_169.json") as f:
    d = json.load(f)
x, y = np.array(d['two_theta_values']), np.array(d['intensities'])
print("Range:", x.min(), "–", x.max())
print("Max intensity at 2θ =", x[np.argmax(y)], "| value =", y.max())
# Show all peaks above 5% of max
thresh = y.max() * 0.05
mask = y > thresh
print("Points above 5% threshold:", np.sum(mask))
print("2θ positions:", x[mask])