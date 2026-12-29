# RMK AI V6.2

Streamlit research dashboard for historical Kerala lottery result data.

## Files
- `app.py` — Streamlit application
- `rmk_ai_data_template.csv` — historical dataset currently available in the project
- `requirements.txt` — Python dependencies

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## V6.2 addition: Combined Research Ranking
Combines the experimental adjacent-pair B-Value ranking with the existing V6 signal ranking. Each method is converted to a percentile rank over all 10,000 four-digit candidates, then combined using user-selected weights. It also shows the overlap between each method’s Top-K list and exports the combined ranking.

B-Value is an exploratory statistic defined for this project, not the RFXSignal formula, not a probability, and not a reliable lottery prediction. Lottery results are random; historical ranking does not establish a predictive edge. Use for research only, not as a basis for spending money.
