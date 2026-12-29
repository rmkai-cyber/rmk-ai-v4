# RMK AI V4.0 — Kerala Lottery Signal Research Lab

A Streamlit research app that builds transparent historical candidate rankings and tests them with chronological walk-forward backtesting. It does **not** predict or guarantee lottery outcomes.

## Included files
- `app.py` — V4.0 Streamlit application
- `requirements.txt` — dependencies
- `rmk_ai_data_template.csv` — current 40-draw dataset (14,560 rows)

## Run locally
1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `streamlit run app.py`.
5. Open the local address shown by Streamlit.

## Deploy on Streamlit Community Cloud
1. Upload these three files to the root of your GitHub repository.
2. Keep the app entry point as `app.py`.
3. Deploy/redeploy the repository on Streamlit Community Cloud.

## CSV schema
`draw_date,lottery_name,draw_number,prize_tier,number`

The app also accepts the original title-case headers (`Draw Date`, `Lottery Name`, etc.). Four-digit numbers are stored as text so leading zeroes are preserved.

## Signal score
The ranking combines historical digit-position frequency, adjacent-pair frequency, exact-number history and a bounded recency descriptor. The displayed score is a ranking score, **not a probability**. The backtest evaluates candidate overlap with each held-out draw and reports a simple random baseline. Small historical samples cannot establish predictive power.
