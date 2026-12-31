## Results
Based on 123,337 loans open in December 2009:

| Reserve | Survival model | Shortcut | Difference |
|---|---|---|---|
| CECL | $331.6M | $119.9M | -64% |
| IFRS 9 | $125.0M | $114.5M | -8% |

**Back-test, 2010-2014:** 12,742 loans defaulted. The survival model predicted
13,900 (9% too high). The shortcut predicted 5,029 (61% too low).
One-year AUC: 0.82. Loss given default: 14%.

**Takeaway:** treating loans that haven't defaulted yet as safe matters far more
under CECL, because it reserves for lifetime losses on every loan.

Limits: one test date, 2005-2008 loans only, and defaults were back-tested but
dollar losses were not. Non-commercial research project. No loan data is included.
