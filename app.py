import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

try:
    model = joblib.load("best_energy_consumption_model_new.pkl")
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)
    model = None

def get_energy_suggestion(prediction):
    """
    Returns a simple suggestion based on predicted energy consumption.
    """
    if prediction < 5:
        return "Low consumption: your driving is energy-efficient. Keep it up!"
    elif prediction < 12:
        return "Moderate consumption: consider optimizing speed or acceleration."
    else:
        return "High consumption: try to reduce speed, AC usage, or heavy loads."

@app.route("/")
def home():
    return render_template("index.html", active="power")


@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return render_template(
            "result.html",
            error="Model not loaded",
            active="power"
        )

    try:
        input_data = {
            "Trip Distance": float(request.form["trip_distance"]),
            "Time of Day": float(request.form["time_of_day"]),
            "Day of the Week": int(request.form["day_of_week"]),
            "Longitude": float(request.form["longitude"]),
            "Latitude": float(request.form["latitude"]),
            "Speed": float(request.form["speed"]),
            "Current": float(request.form["current"]),
            "Total Voltage": float(request.form["total_voltage"]),
            "Maximum Cell Temperature of Battery": float(request.form["max_temp"]),
            "Minimum Cell Temperature of Battery": float(request.form["min_temp"]),
            "Trip Time Length": int(request.form["trip_time_length"]),
        }

        df = pd.DataFrame([input_data])

        df["Hour"] = pd.to_datetime(df["Time of Day"], unit="h").dt.hour
        df["Is_Weekend"] = (df["Day of the Week"] >= 5).astype(int)
        df["Speed_Distance_Ratio"] = df["Speed"] / (df["Trip Distance"] + 1e-6)
        df["Current_Voltage_Product"] = df["Current"] * df["Total Voltage"]
        df["Temp_Diff"] = (
            df["Maximum Cell Temperature of Battery"]
            - df["Minimum Cell Temperature of Battery"]
        )

        prediction = model.predict(df)[0]
        suggestion = get_energy_suggestion(prediction)

        return render_template(
            "result.html",
            prediction=round(float(prediction), 2),
            input_data=input_data,
            suggestion=suggestion,  # pass suggestion to template
            active="power"
        )


    except Exception as e:
        return render_template(
            "result.html",
            error=str(e),
            active="power"
        )


@app.route("/range")
def range_page():
    return render_template(
        "range.html",
        active="range"
    )


@app.route("/predict-range", methods=["POST"])
def predict_range():

    try:
        trip_distance = float(request.form["trip_distance"])
        trip_time = float(request.form["trip_time_length"])
        current = float(request.form["current"])
        voltage = float(request.form["total_voltage"])

        power_kw = (current * voltage) / 1000
        energy_kwh = power_kw * (trip_time / 60)
        energy_per_km = energy_kwh / max(trip_distance, 0.1)

        estimated_range = 60 / energy_per_km

        range_low = estimated_range * 0.85
        range_high = estimated_range * 1.15

        return render_template(
            "range_result.html",
            range=round(estimated_range, 2),
            range_low=round(range_low, 2),
            range_high=round(range_high, 2),
            active="range"
        )

    except Exception as e:
        return render_template(
            "range_result.html",
            error=str(e),
            active="range"
        )


if __name__ == "__main__":
    app.run(debug=True)
