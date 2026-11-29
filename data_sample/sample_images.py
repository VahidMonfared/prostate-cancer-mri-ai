"""Draw the random image sample in this folder.

Usage: python sample_images.py <Cancer_G folder> <Normal_G folder> <output folder>
Draws 50% of the files of each class with a fixed seed and writes SAMPLE_MANIFEST.csv.
"""
import csv, hashlib, os, random, shutil, sys

SEED = 20261129
FRACTION = 0.5

cancer_dir, normal_dir, out = sys.argv[1:4]
rows = []
for cls, src, label, archive in [("cancer", cancer_dir, 1, "Cancer_G.zip"),
                                 ("non_cancer", normal_dir, 0, "Normal_G.zip")]:
    files = sorted(os.listdir(src))
    rng = random.Random(f"{SEED}-{cls}")
    picked = sorted(rng.sample(files, round(len(files) * FRACTION)))
    os.makedirs(os.path.join(out, cls), exist_ok=True)
    for f in picked:
        shutil.copy2(os.path.join(src, f), os.path.join(out, cls, f))
        digest = hashlib.sha256(open(os.path.join(src, f), "rb").read()).hexdigest()
        rows.append(dict(file=f"{cls}/{f}", label=label, source_archive=archive, sha256=digest))
    print(cls, len(picked), "of", len(files))
with open(os.path.join(out, "SAMPLE_MANIFEST.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
