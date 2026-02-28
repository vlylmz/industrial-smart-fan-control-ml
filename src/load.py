import joblib
import pandas as pd

model = joblib.load("fan_controller_features.joblib")

print(model)