"""Find every (positives, negatives) split with total <= 33 that reproduces the
published per-reader sensitivity, specificity and accuracy (rounded to 3 decimals).

Usage: python reader_denominator_check.py
Edit READERS if the published values change.
"""
from itertools import product

# reader: (sensitivity, specificity, accuracy) as published in Table 3
READERS = {
    "R1": (0.500, 1.000, 0.818),
    "R2": (0.625, 1.000, 0.864),
    "R3": (0.500, 0.929, 0.773),
    "R4": (1.000, 0.643, 0.773),
    "R5": (0.750, 1.000, 0.909),
}

def r3(x):
    return round(x + 1e-12, 3)

for P, N in product(range(1, 34), range(1, 34)):
    if P + N > 33:
        continue
    counts = {}
    for name, (se, sp, ac) in READERS.items():
        hit = [(tp, tn) for tp in range(P + 1) for tn in range(N + 1)
               if r3(tp / P) == se and r3(tn / N) == sp and r3((tp + tn) / (P + N)) == ac]
        if not hit:
            break
        counts[name] = hit
    else:
        print(f"positives={P}, negatives={N}, total={P+N}")
        for name, hit in counts.items():
            for tp, tn in hit:
                print(f"  {name}: TP={tp} FN={P-tp} TN={tn} FP={N-tn}")
