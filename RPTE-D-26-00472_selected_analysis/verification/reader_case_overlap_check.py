"""Check whether the reader-study images overlap with the images used for the AI analyses.

Usage:
  python reader_case_overlap_check.py <reader_cases_dir> NAME=<dir> [NAME=<dir> ...]

Every image in each reference folder (recursively) is compared with every reader image.

Matching rules (fixed before any comparison was run):
  1. exact:   identical file bytes (SHA-256) or identical decoded grayscale pixels.
  2. near:    after converting to grayscale and trimming uniform dark borders,
              max(pHash, dHash) Hamming distance <= 6 bits, which is the same rule
              used for duplicate-family grouping in the selected analysis,
              OR SSIM >= 0.90 after resizing both images to 256 x 256.
Everything else is "no match". The nearest reference image and its distances are
reported for every reader image, so borderline cases are visible.

Writes reader_case_overlap.csv (one row per reader image) and
reader_case_internal_duplicates.csv (pairs of duplicates inside the reader set),
and prints a summary.
Requires numpy, pandas, pillow, scipy, scikit-image.
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn
from skimage.metrics import structural_similarity

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
HASH_MAX = 6
SSIM_MIN = 0.90


def files(d):
    return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXTS and "__MACOSX" not in p.parts
                  and not p.name.startswith("._"))


def to_int(bits):
    v = 0
    for b in np.asarray(bits).ravel():
        v = (v << 1) | int(b)
    return v


def load(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert("L")
    a = np.asarray(im)
    mask = a > 15
    if mask.any():
        r = np.where(mask.any(1))[0]; c = np.where(mask.any(0))[0]
        a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    return Image.fromarray(a)


def feats(p):
    raw = Path(p).read_bytes()
    full = np.asarray(Image.open(p).convert("L"))
    im = load(p)
    a9 = np.asarray(im.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    a32 = np.asarray(im.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    c = dctn(a32, norm="ortho")[:8, :8]
    return dict(sha=hashlib.sha256(raw).hexdigest(), pix=hashlib.sha256(full.tobytes() + str(full.shape).encode()).hexdigest(),
                dh=to_int(a9[:, 1:] > a9[:, :-1]), ph=to_int(c > np.median(c.ravel()[1:])),
                small=np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32))


def hd(a, b):
    return max(bin(a["ph"] ^ b["ph"]).count("1"), bin(a["dh"] ^ b["dh"]).count("1"))


def ssim(a, b):
    return structural_similarity(a["small"], b["small"], data_range=255)


def main():
    rdir = sys.argv[1]
    refs = dict(x.split("=", 1) for x in sys.argv[2:])
    R = [(p, feats(p)) for p in files(rdir)]
    ref = [(name, p, feats(p)) for name, d in refs.items() for p in files(d)]
    print(f"reader images: {len(R)}; reference images: " + ", ".join(f"{n}={sum(1 for x in ref if x[0]==n)}" for n in refs))

    dup = []
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            a, b = R[i][1], R[j][1]
            h, s = hd(a, b), ssim(a, b)
            if a["sha"] == b["sha"] or a["pix"] == b["pix"] or h <= HASH_MAX or s >= SSIM_MIN:
                dup.append(dict(case_a=R[i][0].name, case_b=R[j][0].name, exact=a["sha"] == b["sha"], hash_dist=h, ssim=round(s, 3)))
    pd.DataFrame(dup).to_csv("reader_case_internal_duplicates.csv", index=False)

    rows = []
    for p, f in R:
        best = None
        for name, q, g in ref:
            exact = f["sha"] == g["sha"] or f["pix"] == g["pix"]
            h = hd(f, g)
            s = ssim(f, g)
            key = (not exact, -s, h)
            if best is None or key < best[0]:
                best = (key, name, q, exact, h, s)
        _, name, q, exact, h, s = best
        min_h = min(hd(f, g) for _, _, g in ref)
        status = "exact" if exact else ("near" if (h <= HASH_MAX or s >= SSIM_MIN or min_h <= HASH_MAX) else "no match")
        rows.append(dict(reader_case=p.name, status=status, nearest_set=name, nearest_file=str(Path(q).relative_to(Path(refs[name]))),
                         nearest_ssim=round(s, 3), nearest_hash_dist=h, min_hash_dist_any=min_h))
    df = pd.DataFrame(rows)
    df["_n"] = df.reader_case.str.extract(r"(\d+)").astype(float)
    df = df.sort_values("_n").drop(columns="_n")
    df.to_csv("reader_case_overlap.csv", index=False)
    print(df.to_string(index=False))
    print("\nduplicates inside the reader set:", len(dup))
    print(pd.DataFrame(dup).to_string(index=False) if dup else "")
    print("\nstatus counts:", df.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
