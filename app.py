from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Employee Performance Predictor")
model = joblib.load('performance_model.pkl') 

class EmployeeData(BaseModel):
    training_hours: int
    years_exp: int
    last_rating: float
    projects_completed: int

@app.get("/")
def home():
    return {"message": "System Online: Send POST requests to /predict"}

@app.post("/predict")
def predict_performance(data: EmployeeData):

    input_df = pd.DataFrame([data.dict()])
    

    prediction = model.predict(input_df)[0]
    
    return {
        "predicted_performance_score": round(float(prediction), 2),
        "status": "Success"
    }
