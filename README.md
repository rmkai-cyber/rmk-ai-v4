# RMK AI V6.0

Streamlit research dashboard for historical Kerala lottery result data.

## Files
- `app.py` — Streamlit application
- `rmk_ai_data_template.csv` — included historical dataset
- `requirements.txt` — Python dependencies

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## V6 addition: Experimental B-Value Research
B Value is defined here as the mean smoothed log-lift of the three adjacent two-digit pairs in a four-digit candidate. For each pair, observed pair frequency is compared with the expected frequency under independence of the two positional digit marginals. This is an exploratory statistic invented for this project; it is not the RFXSignal formula and is not a probability or prediction guarantee.

Lottery outcomes are random. Historical rankings and B Value do not establish an edge or guarantee future results. Use the backtest against a random baseline and interpret small samples cautiously.
