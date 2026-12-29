"""Loan loss reserves under CECL and IFRS 9, using Freddie Mac mortgages.

Question: how wrong is the reserve if loans that have not defaulted YET are treated as safe?
Setup:    pip install duckdb pandas scikit-learn
Data:     put the unzipped sample_orig_YYYY.txt and sample_perf_YYYY.txt files (2005-2008) in data/
Run:      python loan_loss_model.py
"""
import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FREEZE = 2009          # pretend today is 31 December 2009
BACKTEST_YEARS = 5     # then check the predictions against 2010-2014
LIFE_YEARS = 30

# ---------- 1. DATA (SQL) ----------
# Default = first time 90+ days late, or sold at a loss event (codes 02, 03, 09, 15).
# Result: one row per loan for each December it was still open and had never defaulted.
db = duckdb.connect()
db.execute("""
CREATE TABLE loans AS
SELECT column19 AS loan_id, column00::DOUBLE AS fico, column11::DOUBLE AS ltv,
       column09::DOUBLE AS dti, column12::DOUBLE AS rate
FROM read_csv('data/sample_orig_*.txt', delim='|', header=false, all_varchar=true)
WHERE column00 <> '9999' AND column11 <> '999' AND column09 <> '999';

CREATE TABLE monthly AS
SELECT column00 AS loan_id, column01[1:4]::INT AS year, column01[5:6]::INT AS month,
       column02::DOUBLE AS balance, column05::INT AS months_left,
       CASE WHEN column03 = 'RA' THEN 99 ELSE TRY_CAST(column03 AS INT) END AS late,
       lpad(column08, 2, '0') AS exit_code,
       TRY_CAST(column21 AS DOUBLE) AS loss, TRY_CAST(column26 AS DOUBLE) AS exit_balance
FROM read_csv('data/sample_perf_*.txt', delim='|', header=false, all_varchar=true);

CREATE TABLE events AS
SELECT loan_id,
       min(year) FILTER (late >= 3 OR exit_code IN ('02','03','09','15')) AS default_year,
       arg_min(coalesce(nullif(balance, 0), exit_balance), year * 12 + month)
           FILTER (late >= 3 OR exit_code IN ('02','03','09','15'))       AS default_balance,
       min(year) FILTER (exit_code IS NOT NULL)                           AS exit_year,
       max(loss)                                                          AS loss
FROM monthly GROUP BY loan_id;
""")
rows = db.execute("""
SELECT m.loan_id, m.year, m.balance, m.months_left, least(coalesce(m.late, 0), 2) AS late,
       m.year - min(m.year) OVER (PARTITION BY m.loan_id) AS age,
       l.fico, l.ltv, l.dti, l.rate, e.default_year, e.exit_year, e.loss
FROM monthly m JOIN loans l USING (loan_id) JOIN events e USING (loan_id)
WHERE m.month = 12 AND m.balance > 0 AND m.exit_code IS NULL
  AND (e.default_year IS NULL OR e.default_year > m.year)
""").df()
for c in ["default_year", "exit_year", "loss"]:
    rows[c] = rows[c].astype("float64")

# ---------- 2. MODELS ----------
FEATURES = ["fico", "ltv", "dti", "rate", "age", "late"]
train = rows[rows.year < FREEZE]                       # the following year is fully known
book = rows[rows.year == FREEZE].reset_index(drop=True)  # loans open on the freeze date


def fit(target):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[FEATURES], target)


default_next = train.default_year == train.year + 1
pd_model = fit(default_next)                                        # survival model: yearly risk
prepay_model = fit((train.exit_year == train.year + 1) & ~default_next)
shortcut_model = fit(train.default_year <= FREEZE)                  # "not defaulted yet = safe"

# Loss given default: total lost / total owed, on defaults that had ended or caught up by the freeze.
lgd = db.execute("""
SELECT sum(CASE WHEN exit_year <= $y THEN greatest(coalesce(loss, 0), 0) ELSE 0 END) / sum(default_balance)
FROM events WHERE default_year <= $y AND (exit_year <= $y OR loan_id IN
    (SELECT loan_id FROM monthly WHERE year = $y AND month = 12 AND late = 0))
""", {"y": FREEZE}).fetchone()[0]

# ---------- 3. EXPECTED LOSS = PD x LGD x BALANCE, YEAR BY YEAR ----------
r, n = book.rate / 1200, book.months_left.clip(lower=1)
alive = np.ones(len(book))
pd_by_year, loss_by_year = [], []
future = book[FEATURES].copy()
for t in range(LIFE_YEARS):
    paid = np.minimum(12 * t + 6, n)
    owed = book.balance * ((1 + r) ** n - (1 + r) ** paid) / ((1 + r) ** n - 1)
    future["age"] = (book.age + t).clip(upper=train.age.max())   # no data on older loans
    if t > 0:
        future["late"] = 0                                       # unknown after year 1
    p = pd_model.predict_proba(future)[:, 1] * (owed > 0)
    q = prepay_model.predict_proba(future)[:, 1]
    pd_by_year.append(alive * p)
    loss_by_year.append(alive * p * lgd * owed / (1 + book.rate / 100) ** (t + 0.5))
    alive = alive * np.clip(1 - p - q, 0, 1)
pd_by_year, loss_by_year = np.array(pd_by_year), np.array(loss_by_year)

# ---------- 4. RESERVES ----------
lifetime = loss_by_year.sum(axis=0)
scale = shortcut_model.predict_proba(book[FEATURES])[:, 1] / pd_by_year.sum(axis=0)
stage2 = book.late >= 1                                          # IFRS 9: 30+ days late
cecl, cecl_shortcut = lifetime.sum(), (lifetime * scale).sum()
ifrs9 = np.where(stage2, lifetime, loss_by_year[0]).sum()
ifrs9_shortcut = np.where(stage2, lifetime * scale, loss_by_year[0]).sum()

# ---------- 5. BACK-TEST ----------
actual = (book.default_year <= FREEZE + BACKTEST_YEARS).sum()
predicted = pd_by_year[:BACKTEST_YEARS].sum()
shortcut = (pd_by_year[:BACKTEST_YEARS].sum(axis=0) * scale).sum()
auc = roc_auc_score(book.default_year == FREEZE + 1, pd_model.predict_proba(book[FEATURES])[:, 1])

print(f"Loans open in Dec {FREEZE}: {len(book):,}   LGD: {lgd:.0%}   AUC next year: {auc:.2f}\n")
print(f"{'Reserve':<10}{'Survival':>12}{'Shortcut':>12}{'Error':>8}")
print(f"{'CECL':<10}{cecl / 1e6:>11.1f}M{cecl_shortcut / 1e6:>11.1f}M{cecl_shortcut / cecl - 1:>8.0%}")
print(f"{'IFRS 9':<10}{ifrs9 / 1e6:>11.1f}M{ifrs9_shortcut / 1e6:>11.1f}M{ifrs9_shortcut / ifrs9 - 1:>8.0%}")
print(f"\nDefaults {FREEZE + 1}-{FREEZE + BACKTEST_YEARS}: actual {actual:,}, "
      f"survival {predicted:,.0f}, shortcut {shortcut:,.0f}")
