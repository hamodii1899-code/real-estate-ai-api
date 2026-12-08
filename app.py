from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler

# Configure Logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)

file_handler = RotatingFileHandler('logs/app.log', maxBytes=10 * 1024 * 1024, backupCount=5)
file_handler.setFormatter(console_formatter)
logger.addHandler(file_handler)

# Load model and assets
try:
    model = joblib.load("models/real_estate_price_model.pkl")
    valid_categories = joblib.load("models/valid_categories.pkl")
    logger.info("✅ Model and categories loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load model or categories: {str(e)}")
    raise RuntimeError(f"Failed to load model or categories: {str(e)}")

# Define feature order to match training data
feature_columns = [
    'PriceCategory', 'Type', 'Furnishing', 'CompletionStatus', 'Community', 'City',
    'Size_sqft', 'TotalRooms', 'PropertyAge'
]

# Define request schema
class PropertyInput(BaseModel):
    PriceCategory: str = Field(..., description="Price category (e.g., Low, Medium, High)")
    Type: str = Field(..., description="Property type (e.g., Apartment, Villa)")
    Furnishing: str = Field(..., description="Furnishing status (e.g., Furnished, Unfurnished)")
    CompletionStatus: str = Field(..., description="Completion status (e.g., Ready, Off-Plan)")
    Community: str = Field(..., description="Community name (e.g., Downtown)")
    City: str = Field(..., description="City name (e.g., Dubai)")
    Size_sqft: float = Field(..., gt=0, le=100000, description="Square footage, between 0 and 100,000")
    TotalRooms: int = Field(..., ge=1, le=50, description="Total rooms (bedrooms + bathrooms), between 1 and 50")
    PropertyAge: int = Field(..., ge=0, le=100, description="Property age in years, between 0 and 100")

    class Config:
        schema_extra = {
            "example": {
                "PriceCategory": "Medium",
                "Type": "Apartment",
                "Furnishing": "Furnished",
                "CompletionStatus": "Ready",
                "Community": "Downtown",
                "City": "Dubai",
                "Size_sqft": 1200.0,
                "TotalRooms": 3,
                "PropertyAge": 5
            }
        }

app = FastAPI(title="Real Estate Price Prediction API")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(input_data: PropertyInput):
    try:
        input_dict = input_data.dict()

        # Validate categorical inputs
        for field in ['PriceCategory', 'Type', 'Furnishing', 'CompletionStatus', 'Community', 'City']:
            if input_dict[field] not in valid_categories[field]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid {field}: {input_dict[field]}"
                )

        # Convert to DataFrame with correct column order
        df = pd.DataFrame([input_dict], columns=feature_columns)

        # Make prediction
        log_prediction = model.predict(df)[0]
        prediction = np.expm1(log_prediction)  # Reverse log1p transformation

        return {
            "predicted_price_aed": round(float(prediction), 2),
            "log_prediction": round(float(log_prediction), 2),
            "input_summary": input_dict
        }

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    

