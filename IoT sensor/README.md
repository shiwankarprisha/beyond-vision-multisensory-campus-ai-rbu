# IoT Sensor — Room Occupancy Prediction

## What it does
Predicts whether a room is occupied (and the approximate people count) from temperature, light, sound, CO2, CO2 slope, and motion sensor readings using Random Forest models with a time-based 80/20 train/test split.

## How to run
`ash
pip install pandas scikit-learn joblib streamlit plotly
python train_occupancy.py Occupancy_Estimation.csv
streamlit run test_app.py
`

## Test results
- **Accuracy:** 96.2%
- **Occupied recall:** 0.72
- **Empty rooms:** No false alarms on empty rooms
