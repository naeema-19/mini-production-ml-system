
from pathlib import Path

path = Path("report/build_report.py")
source = path.read_text(encoding="utf-8")

replacements = [
    (
        "Decision tier boundaries",
        'f"p ≥ {lo:.4f}" if lo > 0 else f"p < {t_rev:.4f}"',
        '(f"p ≥ {t_blk:.4f}" if lab.startswith("BLOCK") '
        'else f"{t_rev:.4f} ≤ p < {t_blk:.4f}" '
        'if lab.startswith("REVIEW") else f"p < {t_rev:.4f}")'
    ),
    (
        "Fraud rate precision",
        'pct(y[k].mean()) if k.sum() else "-"',
        'pct(y[k].mean(), 3 if lab == "APPROVE" else 1) '
        'if k.sum() else "-"'
    ),
    (
        "Metadata endpoint description",
        "Model version, thresholds, schema, test metrics",
        "Model version, decision threshold, schema, test metrics"
    ),
    (
        "Concurrent latency limitations",
        'f"p50). Scoring is CPU-bound and stateless,',
        'f"p50). At concurrency 8 and 32, measured p99 latency '
        'is {hc[\'8\'][\'p99\']:.1f} ms and '
        '{hc[\'32\'][\'p99\']:.1f} ms, respectively, exceeding '
        'the 50 ms target. Scoring is CPU-bound and stateless,'
    )
]

updated = source

for name, old, new in replacements:
    count = updated.count(old)

    if count != 1:
        raise RuntimeError(
            f"{name}: expected one match, found {count}. "
            "No changes have been saved."
        )

    updated = updated.replace(old, new, 1)
    print(f"OK: {name}")

# Validate Python syntax before saving.
compile(updated, str(path), "exec")

path.write_text(updated, encoding="utf-8")

print("\nSUCCESS: All four corrections applied.")
print("Python syntax validation passed.")
print("Report generator updated successfully.")
