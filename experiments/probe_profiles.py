import sys, numpy as np, zarr, time
p = sys.argv[1]
a = zarr.open_array(p + "/2", mode="r")
t = time.time(); v = a[:]; print("loaded", v.shape, f"{time.time()-t:.1f}s")
Z, H, W = v.shape
T = 64
nty, ntx = H // T, W // T
prof = v[:, :nty*T, :ntx*T].reshape(Z, nty, T, ntx, T).astype(np.float32)
valid = (prof > 0).mean(axis=(2, 4))  # fraction nonzero per tile per z
prof = prof.mean(axis=(2, 4))  # Z, nty, ntx
okt = valid.min(axis=0) > 0.9
print("valid tiles", okt.sum(), "of", okt.size)
mp = prof[:, okt].mean(axis=1)
print("mean profile (every 4th slice):", np.round(mp[::4]).astype(int).tolist())
from scipy.ndimage import gaussian_filter1d
sp = gaussian_filter1d(prof, 2, axis=0)
peak = sp.argmax(axis=0).astype(float)
grad = np.gradient(sp, axis=0)
rise = grad.argmax(axis=0).astype(float)  # steepest rise (low->high depth)
fall = grad.argmin(axis=0).astype(float)
for name, m in [("peak", peak), ("rise", rise), ("fall", fall)]:
    x = m[okt]
    print(f"{name}: median {np.median(x):.1f}  p10 {np.percentile(x,10):.1f}  p90 {np.percentile(x,90):.1f}  std {x.std():.2f} (2.4um slices)")
np.save(p.rstrip('/').split('/')[-1] + "_peak.npy", np.where(okt, peak, np.nan))
