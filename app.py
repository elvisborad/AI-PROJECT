from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__)

# -----------------------------
# 1. LOAD DATA & TRAIN MODEL
# -----------------------------

# Load dataset (CSV must be in same folder as app.py)
data = pd.read_csv("housing.csv")  # change name if your file is different

# Set target column (change to "medv" if your column is lowercase)
target_column = "MEDV"

# Features and target
X = data.drop(target_column, axis=1)
y = data[target_column]

# Feature names
feature_names = list(X.columns)

# Human-friendly labels for inputs
feature_labels = {
    "CRIM": "Crime rate in the area",
    "ZN": "Residential land zone (%)",
    "INDUS": "Industrial area (%)",
    "CHAS": "Near Charles River (0 = No, 1 = Yes)",
    "NOX": "Air pollution level (NOx concentration)",
    "RM": "Average number of rooms per house",
    "AGE": "Age of houses (percentage older)",
    "DIS": "Distance to job centers",
    "RAD": "Road access index",
    "TAX": "Property tax rate",
    "PTRATIO": "Student–teacher ratio in schools",
    "B": "Proportion of Black population",
    "LSTAT": "Percentage of low-income population"
}

# Train–test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate model (for metrics page)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)


# -----------------------------
# 2. ROUTES
# -----------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    input_values = {}

    if request.method == "POST":
        inputs = []

        for feature in feature_names:
            value = request.form.get(feature)
            input_values[feature] = value

            # If user leaves it blank, use mean of that feature
            if value is None or value.strip() == "":
                value = X[feature].mean()

            inputs.append(float(value))

        # Convert to 2D array and predict
        input_array = np.array(inputs).reshape(1, -1)
        pred = model.predict(input_array)[0]
        prediction = round(pred, 2)

    return render_template(
        "index.html",
        feature_names=feature_names,
        feature_labels=feature_labels,
        prediction=prediction,
        input_values=input_values,
    )


@app.route("/metrics")
def metrics_page():
    # Prepare coefficients for display
    coef_list = list(zip(feature_names, model.coef_))

    return render_template(
        "metrics.html",
        mse=round(mse, 3),
        rmse=round(rmse, 3),
        r2=round(r2, 3),
        coef_list=coef_list
    )


# -----------------------------
# 3. MAIN
# -----------------------------

if __name__ == "__main__":
    app.run(debug=False)
