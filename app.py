
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Used Car Price Category Prediction API")

model = joblib.load("models/best_model.pkl")


class CarDetails(BaseModel):
    vehicle_age_years: float
    kilometers_driven: float
    engine_cc: float
    owner_type: str
    fuel_type: str
    transmission: str
    service_history: str


@app.get("/")
def home():
    return {"message": "Used Car Price Prediction API is running"}


@app.post("/predict")
def predict_price(car: CarDetails):
    input_data = pd.DataFrame([car.model_dump()])
    prediction = model.predict(input_data)

    return {
        "predicted_price_band": prediction[0]
    }
