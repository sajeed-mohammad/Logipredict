# LogiPredict — Local Setup

1. Extract the ZIP and open the `Logistics-Delivery-Delay-Prediction` folder in VS Code.
2. Open a terminal in that folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install packages:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. Start Streamlit:

   ```powershell
   python -m streamlit run app.py
   ```

6. Visit `http://localhost:8501`.

## Dashboard pages

- Overview
- Predict Delivery
- Risk Monitor
- Insights & Analytics
- Model Performance
- Data Explorer (raw/cleaned previews, search, filters, CSV and Excel downloads)

## Troubleshooting

- If `streamlit` is not found, use `python -m streamlit run app.py` after installing requirements.
- If PowerShell blocks environment activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively, install/run using the environment's Python executable directly.
- If port 8501 is occupied, run `python -m streamlit run app.py --server.port 8502`.
- If a dataset cannot be found, confirm the `data` directory is beside `app.py` and that the extracted project root is open in VS Code.

The dataset is synthetic and the app is a portfolio prototype, not a production logistics decision system.
