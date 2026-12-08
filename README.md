# Real Estate AI API

Junior project, Arab International University (AIU), 2025.

The AI part of a real estate app: a house price prediction model and a rule-based chatbot that helps users find a suitable property. Both are served with FastAPI.

## What is inside

| File | What it does |
|---|---|
| `price_predict.ipynb` | Data cleaning, feature engineering and model comparison for property price prediction |
| `main.py` | Full API: price prediction plus the property-search chatbot |
| `app.py` | Price prediction API only |
| `real_estate_chatbot.py` | Chatbot API only |

## Price prediction

The notebook trains and compares several regression models:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM

They are evaluated with R², MAE and MSE, using cross-validation and grid search for tuning. The chosen model is saved with `joblib` and loaded by the API.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/predict/price` | Predict the price of a property |
| GET | `/api/chatbot/start` | Start a chatbot session |
| POST | `/api/chatbot/answer` | Send an answer and get the next question or recommendations |
| GET | `/api/chatbot/history/{session_id}` | Get the conversation history |

## Running locally

```
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs

## Not included

- The trained model files (`models/*.pkl`, about 77 MB). Run `price_predict.ipynb` to create them.
- The dataset (`bayut_selling_properties.csv`). Put it next to the notebook before you run it.
