# Loan Loss Reserve Engine

How wrong is a bank's loan loss reserve if loans that haven't defaulted *yet* are treated as safe?

I estimate CECL and IFRS 9 reserves on Freddie Mac mortgages (2005-2008 loans, viewed from
December 2009), then compare predicted defaults with what happened in 2010-2014.

- **PD:** survival model (logistic regression, one row per loan per year)
- **LGD:** average share lost on defaults that had ended or caught up
- **CECL:** lifetime loss. **IFRS 9:** 12-month loss, or lifetime if 30+ days late
- **Tools:** Python, SQL (DuckDB), scikit-learn

## Results
Coming soon.

## Limits
No economic scenarios, one average LGD, mortgages only.
