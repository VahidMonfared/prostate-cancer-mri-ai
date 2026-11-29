"""Re-run the exact and perceptual deduplication of the 162 institutional exports.

Usage: unzip Cancer_G.zip and Normal_G.zip, then
  python dedup_check.py <cancer_folder> <normal_folder>
Writes dedup_manifest.csv to the current folder and prints family counts (expected: 85 families, 50 cancer / 35 non-cancer).
Requires numpy, pandas, pillow, scipy, scikit-learn.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.cluster import AgglomerativeClustering
RAWC=Path(sys.argv[1]); RAWN=Path(sys.argv[2])
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def bits_to_int(bits):
    value = 0
    for bit in np.asarray(bits).ravel():
        value = (value << 1) | int(bit)
    return value


def dhash(im, size=8):
    a = np.asarray(im.resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    return bits_to_int(a[:, 1:] > a[:, :-1])


def phash(im, size=8, factor=4):
    a = np.asarray(im.resize((size * factor, size * factor), Image.Resampling.LANCZOS), dtype=np.float32)
    c = dctn(a, norm="ortho")[:size, :size]
    return bits_to_int(c > np.median(c.ravel()[1:]))


def entropy8(a):
    counts = np.bincount(a.ravel(), minlength=256).astype(float)
    p = counts[counts > 0] / max(counts.sum(), 1)
    return float(-(p * np.log2(p)).sum())


def institutional_uint8(path, output=256):
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("L")
    a = np.asarray(image, np.uint8)
    threshold = max(3, int(np.percentile(a, 8)))
    ys, xs = np.where(a > threshold)
    if len(xs) >= 0.05 * a.size:
        margin = max(2, int(0.03 * min(a.shape)))
        y0, y1 = max(0, ys.min() - margin), min(a.shape[0], ys.max() + 1 + margin)
        x0, x1 = max(0, xs.min() - margin), min(a.shape[1], xs.max() + 1 + margin)
        a = a[y0:y1, x0:x1]
    h, w = a.shape
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    a = a[y0:y0 + side, x0:x0 + side]
    return np.asarray(Image.fromarray(a).resize((output, output), Image.Resampling.BICUBIC))


records, decode_errors = [], []
for label, root in [(1, RAWC), (0, RAWN)]:
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS):
        try:
            with Image.open(path) as src:
                fmt, mode = src.format, src.mode
                im = ImageOps.exif_transpose(src).convert("L")
            a = np.asarray(im, np.uint8)
            h, w = a.shape
            rim = max(1, int(min(h, w) * 0.03))
            border = np.r_[a[:rim].ravel(), a[-rim:].ravel(), a[:, :rim].ravel(), a[:, -rim:].ravel()]
            records.append({
                "path": str(path), "filename": path.name, "label": int(label), "format": fmt, "mode": mode,
                "width": w, "height": h, "area": w * h, "aspect": w / h,
                "file_bytes": path.stat().st_size, "mean": float(a.mean()), "std": float(a.std()),
                "entropy": entropy8(a), "border_dark": float(np.mean(border <= 5)),
                "raw_sha": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pixel_sha": hashlib.sha256(a.tobytes()).hexdigest(), "phash": phash(im), "dhash": dhash(im),
            })
        except Exception as exc:
            decode_errors.append({"path": str(path), "label": label, "error": repr(exc)})
meta = pd.DataFrame(records)
if meta.empty:
    raise RuntimeError("No institutional images decoded")

n = len(meta)
distance = np.zeros((n, n), np.float32)
for i in range(n):
    for j in range(i + 1, n):
        pdist = (int(meta.at[i, "phash"]) ^ int(meta.at[j, "phash"])).bit_count()
        ddist = (int(meta.at[i, "dhash"]) ^ int(meta.at[j, "dhash"])).bit_count()
        distance[i, j] = distance[j, i] = max(pdist, ddist)
meta["cluster_id"] = AgglomerativeClustering(
    n_clusters=None, metric="precomputed", linkage="complete", distance_threshold=6.000001
).fit_predict(distance)
mixed_clusters = set(meta.groupby("cluster_id").label.nunique().loc[lambda x: x > 1].index)
meta["mixed_label_cluster"] = meta.cluster_id.isin(mixed_clusters)


canon = meta.loc[~meta.mixed_label_cluster].sort_values(["cluster_id","area","file_bytes","filename"],ascending=[True,False,False,True]).groupby("cluster_id").head(1)
print("files", len(meta), "by label", meta.label.value_counts().to_dict())
print("exact raw dup groups", meta.raw_sha.duplicated().sum(), "pixel dup", meta.pixel_sha.duplicated().sum())
print("clusters", meta.cluster_id.nunique(), "mixed-label clusters", len(mixed_clusters), "images in mixed", int(meta.mixed_label_cluster.sum()))
print("canonical families", len(canon), "by label", canon.label.value_counts().to_dict())
meta.drop(columns=["phash","dhash"]).to_csv("dedup_manifest.csv", index=False)
