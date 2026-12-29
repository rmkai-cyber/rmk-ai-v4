# RMK AI V5.0 — Kerala Lottery Research & Signal Lab

A Streamlit application for historical descriptive analysis, four-digit candidate ranking, data validation, and chronological walk-forward evaluation. It does **not** predict or guarantee lottery outcomes.

## Included files
- `app.py` — V5.0 Streamlit application
- `requirements.txt` — Python dependencies
- `rmk_ai_data_template.csv` — the supplied 40-draw dataset (14,560 rows)

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload these three files to the root of a GitHub repository.
2. In Streamlit Community Cloud, select that repository and branch.
3. Set the main file path to `app.py`.
4. Deploy (or redeploy an existing app).

## CSV schema
`draw_date,lottery_name,draw_number,prize_tier,number`

Four-digit numbers are stored as text so leading zeroes such as `0047` are preserved. The importer accepts common alternate headers (Date, Lottery, Draw No, Prize, Winning Number) and validates dates and four-digit numbers.

## V5.0 changes
- Lottery-specific signal generation and historical ranking.
- Per-lottery walk-forward backtesting to prevent mixing unrelated lottery histories.
- Position, pair, triplet, exact-history, and recency descriptors.
- Digit, pair, triplet, shape, digit-sum, odd/even, reverse/rotation, and consecutive-draw overlap analysis.
- Data quality checks and downloadable cleaned data, signals, rankings, and backtest results.

## Important interpretation
Signal scores are relative ranking scores, not probabilities. Historical frequency or backtest results do not establish that a future lottery result is predictable. Use the app for research only, not as a basis for spending money.
