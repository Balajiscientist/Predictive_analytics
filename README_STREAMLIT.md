# Streamlit UI for CodeX Beverage: Price Prediction

This small demo reproduces the UI from the provided mockup and provides a stubbed price estimator.

How to run (Windows PowerShell):

```powershell
# 1) (Optional) create and activate a virtual environment
python -m venv .venv; .\.venv\Scripts\Activate.ps1

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the Streamlit app
streamlit run streamlit_app.py
```

What you get
- A wide layout form with the same controls shown in the mockup.
- A Calculate button that uses a small heuristic function to return an illustrative price range. Replace the `predict_price_range` function with your trained model or scoring backend for production usage.

Notes / next steps
- Wire a real model (pickle, ONNX or a REST endpoint) and return model predictions instead of the heuristic.
- Add input validation, unit tests, and optionally a small sample of training data to show expected inputs.
