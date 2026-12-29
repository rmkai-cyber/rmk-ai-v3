# RMK AI V3.0

RMK AI V3.0 is a Streamlit web app for historical Kerala lottery data analysis and experimental model evaluation.

## Run on a computer

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open Terminal / Command Prompt in the extracted `RMK_AI_V3.0` folder.
4. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. A browser tab opens (usually `http://localhost:8501`). Upload your results CSV.

## Use it as a web app (host online)

The easiest beginner-friendly option is Streamlit Community Cloud:

1. Create/sign in to a GitHub account.
2. Create a new **private** or **public** GitHub repository named `rmk-ai-v3`.
3. Upload these files from this folder to the repository root:
   - `app.py`
   - `requirements.txt`
   - `rmk_ai_data_template.csv` (optional sample template)
4. Open Streamlit Community Cloud: https://share.streamlit.io/
5. Connect GitHub and authorize the repository.
6. Choose the repository, branch (usually `main`), and main file path `app.py`.
7. Click **Deploy**. Streamlit will install `requirements.txt` and publish a web address.
8. Open that address on your Android phone or computer. In Chrome, use **Add to Home screen** to create an app-like shortcut.

Deployment notes:
- Keep the repository private if your data/code should not be public, subject to the hosting provider's current plan and privacy terms.
- Do not commit personal, financial, or otherwise sensitive data to GitHub.
- Uploaded data in a hosted app may not persist after a restart/redeploy unless you add a database or storage service. This prototype processes uploaded CSVs during the active session.
- For real multi-user use, add authentication, database storage, backups, rate limits, and privacy controls before deployment.

## Required CSV columns

| Column | Example |
|---|---|
| draw_date | 2026-12-01 |
| lottery_name | Shree Sakthi |
| draw_number | SS-548 |
| prize_tier | 4th |
| number | 0123 |

Important: preserve leading zeroes in `number`. Save the column as text in Excel/CSV.

## V3 features

- Overview and filters by lottery and prize tier
- Digit frequency and pair-pattern analysis
- Reverse and rotation relationships
- Historical heuristic ranking across 0000–9999
- Experimental Random Forest model for digit positions
- Chronological walk-forward ML backtesting
- CSV exports

## Limitations

Lottery draws are random. The model scores and rankings are not probabilities of winning and do not guarantee or reliably predict future results. Backtesting on small or biased historical datasets can be misleading. This app is a research/learning prototype, not a betting strategy.
