# RMK AI V6.1

Streamlit research dashboard for historical Kerala lottery result data.

## Run
`pip install -r requirements.txt`
`streamlit run app.py`

## V6.1 addition
Adds a chronological B-Value ablation comparison: B-value-only, pair-frequency-only, and existing composite V6 rankings are evaluated on the same held-out draws and compared with the simple random expected-hit baseline.

B Value is an experimental adjacent-pair log-lift statistic defined for this project. It is not the RFXSignal formula, a probability, or a reliable lottery prediction. Small historical samples cannot establish predictive edge.
