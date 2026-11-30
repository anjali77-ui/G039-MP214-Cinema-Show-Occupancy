
import json
import logging

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict


# JSON logging
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "level": record.levelname,
            "message": record.getMessage()
        })


logger = logging.getLogger("mp214")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger.addHandler(handler)


# Load trained model
model = joblib.load("models/model.joblib")

app = FastAPI(title="MP214 Cinema Occupancy Predictor")


# Exactly eight prediction features
class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_price_rs: float = Field(ge=50)
    days_since_release: float
    star_rating: float
    show_hour: float
    screen_seats: int = Field(gt=0, le=700)
    distance_to_metro_km: float
    language: str
    location: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: PredictionInput):
    input_data = pd.DataFrame([data.model_dump()])

    prediction = float(model.predict(input_data)[0])

    logger.info(json.dumps({
        "event": "prediction",
        "prediction": round(prediction, 2)
    }))

    return {"prediction": round(prediction, 2)}
