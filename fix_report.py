
from pathlib import Path

path = Path("report/build_report.py")
source = path.read_text(encoding="utf-8")

changes = [
    (
        '0.173% positive rate',
        "{100 * ds['n_frauds_raw'] / ds['n_rows_raw']:.3f}% positive rate"
    ),
    (
        'so that every "\n        f"reported number comes from <i>future</i> traffic.',
        'so that the held-out "\n        f"test evaluation represents <i>future</i> traffic.'
    ),
    (
        '"Result (held-out test window, 42,724 tx, 52 frauds)"',
        'f"Result (held-out test window, '
        "{splits['test']['rows']:,} tx, "
        "{splits['test']['frauds']} frauds)\""
    ),
    (
        '"stratified split would mix transactions from the same hours (and repeated cards) into both train and test, "\n'
        '        "which inflates scores.',
        '"stratified split could mix temporally related transactions into both train and test, "\n'
        '        "potentially producing optimistic estimates.'
    ),
    (
        '    S.append(Spacer(1, 4))\n'
        '    S.append(fig("split_timeline.png"',
        '''    retained_rows = sum(x["rows"] for x in ds["splits"])
    retained_frauds = sum(x["frauds"] for x in ds["splits"])
    S.append(P(
        f"<b>Dataset reconciliation.</b> Of the {ds['n_rows_raw']:,} original "
        f"transactions, {ds['n_rows_raw'] - retained_rows:,} exact duplicates "
        f"were removed exclusively from TRAIN, including "
        f"{ds['n_frauds_raw'] - retained_frauds} fraudulent records. "
        f"The retained dataset contains {retained_rows:,} transactions "
        f"and {retained_frauds} frauds. Validation and test were preserved "
        f"without deduplication.", SMALL))
    S.append(Spacer(1, 4))
    S.append(fig("split_timeline.png"'''
    ),
    (
        'max(t_train) < min(t_val) < min(t_test): <b>pass</b>',
        'max(t_train) &lt; min(t_val); '
        'max(t_val) &lt; min(t_test): <b>pass</b>'
    ),
    (
        '"Asserted: imputer/clipper/scaler fitted on 198,648 TRAIN rows"',
        'f"Imputer/clipper/scaler fitted on '
        "{splits['train']['rows']:,} TRAIN rows\""
    ),
    (
        'Recurring small legitimate payments. Cannot inflate fraud metrics',
        'Identical legitimate feature vectors; possible influence on negative-class evaluation'
    ),
    (
        'No leaked label proxy',
        'No near-perfect single-feature proxy detected'
    ),
    (
        'so its effect on our "\n'
        '        "estimates is small, but in a real deployment the PCA would be refitted on training data.',
        'but its effect on our "\n'
        '        "estimates cannot be quantified. In production, PCA would be fitted on training data only.'
    ),
    (
        'f"importantly, has the lowest cost: {eur(lt[\'cost_eur\'])} vs {eur(tr[\'logreg_balanced\'][\'test\'][\'cost_eur\'])} "\n'
        '        f"for the best baseline.',
        '''f"importantly, has the lowest cost: {eur(lt['cost_eur'])} compared with "
        f"{eur(min(tr[k]['test']['cost_eur'] for k, _ in names if k != 'lightgbm'))} "
        f"for the lowest-cost baseline and "
        f"{eur(tr['logreg_balanced']['test']['cost_eur'])} "
        f"for the strongest PR-AUC baseline.'''
    ),
    (
        'The ranking against the rule and dummy is robust; the ',
        'The observed improvement over the rule and dummy is substantial; the '
    ),
    (
        '"Test tx", "Frauds", "Precision", "Fraud value"',
        '"Test tx", "Frauds", "Fraud rate", "Fraud value"'
    ),
    (
        'and the REVIEW-queue size (≈ "\n'
        '        f"{lt[\'alerts_per_10k\']:.0f} alerts per 10k transactions) checked against analyst capacity.',
        '''and the analyst workload checked against capacity. "
        f"The REVIEW-only rate is {10000 * ((s >= t_rev) & (s < t_blk)).mean():.1f} "
        f"per 10,000 transactions; the combined REVIEW and BLOCK rate is "
        f"{lt['alerts_per_10k']:.1f} per 10,000 transactions.'''
    ),
    (
        'so training and serving cannot diverge.',
        'reducing the risk of training-serving skew.'
    ),
    (
        'the service silently uses the reference pipeline.',
        'the service falls back to the reference pipeline.'
    ),
    (
        'so these figures are conservative.',
        'so these results describe this specific benchmark environment.'
    ),
    (
        'Single-request latency is well within the 50 ms budget',
        'Sequential HTTP latency is within the 50 ms budget in the measured benchmark'
    ),
    (
        'Scoring is CPU-bound and stateless, so capacity scales almost linearly with uvicorn workers and replicas.',
        'Scoring is CPU-bound and stateless, making horizontal scaling feasible; scaling efficiency requires load testing.'
    ),
    (
        'Runs are deterministic: re-training reproduces identical "\n'
        '        "metrics.',
        'Fixed seeds and pinned dependencies support reproducibility, although "\n'
        '        "minor differences across hardware and software environments may occur.'
    ),
]

applied = 0

for old, new in changes:
    if old in source:
        source = source.replace(old, new, 1)
        applied += 1
    else:
        print("NOT MATCHED:", old[:100])

# Validate Python syntax before saving.
compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print(f"Successfully applied {applied}/{len(changes)} corrections.")
print("Updated:", path)
