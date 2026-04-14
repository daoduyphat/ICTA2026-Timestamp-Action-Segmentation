import os
import numpy as np

feat_dir = "data/gtea/features"
dims = {}

for f in os.listdir(feat_dir):
    if f.endswith(".npy"):
        d = np.load(os.path.join(feat_dir, f)).shape[1]
        dims.setdefault(d, 0)
        dims[d] += 1

print(dims)