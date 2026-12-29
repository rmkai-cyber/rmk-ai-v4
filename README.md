# RMK AI V7.0

Streamlit app for descriptive analysis of historical Kerala lottery results and heuristic ranking of four-digit candidates.

## Files
- `app.py` — Streamlit application
- `rmk_ai_data_template.csv` — included historical dataset
- `requirements.txt` — dependencies

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## CSV format
Required columns: `draw_date, lottery_name, draw_number, prize_tier, number`.
Keep four-digit numbers as text so leading zeroes are preserved.

## Important
Candidate scores are heuristic ranking scores based on historical frequency/pattern features. They are not probabilities, do not establish a predictive edge, and cannot reliably predict random lottery draws. Use for research only.
