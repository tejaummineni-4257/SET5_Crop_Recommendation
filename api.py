import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Crop Recommendation API",
              description="Predicts a suitable crop from soil and weather data.")

model = joblib.load("models/best_model.joblib")

class CropInput(BaseModel):
    nitrogen: float = Field(..., ge=0)
    phosphorus: float = Field(..., ge=0)
    potassium: float = Field(..., ge=0)
    temperature_c: float
    rainfall_mm: float = Field(..., ge=0)
    soil_ph: float = Field(..., ge=0, le=14)
    humidity_pct: float = Field(..., ge=0, le=100)

@app.get("/")
def home():
    return {"message": "Crop Recommendation API is running"}

@app.post("/predict")
def predict_crop(data: CropInput):
    input_df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_df)[0]
    return {"recommended_crop": str(prediction)}
