# ============================================================
# WEEK 4: PREDICTIVE MODELING AND OPTIMIZATION IN LOGISTICS
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PROJECT SETUP
# ============================================================

np.random.seed(42)

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 70)
print("WEEK 4: PREDICTIVE MODELING AND OPTIMIZATION IN LOGISTICS")
print("=" * 70)


# ============================================================
# 2. DATA SIMULATION
# ============================================================

print("\nSTEP 1: CREATING LOGISTICS DATASET")

n_shipments = 1500

warehouses = np.random.choice(
    ["Warehouse A", "Warehouse B", "Warehouse C", "Warehouse D"],
    n_shipments
)

regions = np.random.choice(
    ["North", "South", "East", "West"],
    n_shipments
)

transport_modes = np.random.choice(
    ["Road", "Rail", "Air"],
    n_shipments,
    p=[0.60, 0.25, 0.15]
)

distance_km = np.random.randint(50, 2500, n_shipments)

shipment_volume = np.random.randint(10, 500, n_shipments)


# ------------------------------------------------------------
# TRANSPORT COST
# ------------------------------------------------------------

transport_cost = []

for distance, mode, volume in zip(
    distance_km,
    transport_modes,
    shipment_volume
):

    if mode == "Road":
        cost = distance * 2.0 + volume * 1.5

    elif mode == "Rail":
        cost = distance * 1.4 + volume * 1.0

    else:
        cost = distance * 4.0 + volume * 2.5

    cost += np.random.normal(0, 250)

    transport_cost.append(max(cost, 100))


transport_cost = np.round(transport_cost, 2)


# ------------------------------------------------------------
# DELIVERY TIME - TARGET VARIABLE
# ------------------------------------------------------------

delivery_time_days = []

for distance, mode, warehouse in zip(
    distance_km,
    transport_modes,
    warehouses
):

    if mode == "Road":
        time = distance / 500 + 1.2

    elif mode == "Rail":
        time = distance / 650 + 2.0

    else:
        time = distance / 900 + 0.8

    # Warehouse performance effect
    if warehouse == "Warehouse A":
        time += 0.4

    elif warehouse == "Warehouse B":
        time += 0.2

    elif warehouse == "Warehouse C":
        time += 0.1

    else:
        time -= 0.2

    # Random operational variation
    time += np.random.normal(0, 0.5)

    delivery_time_days.append(max(time, 0.5))


delivery_time_days = np.round(
    delivery_time_days,
    2
)


# ------------------------------------------------------------
# DELAY STATUS
# ------------------------------------------------------------

delivery_status = []

for time in delivery_time_days:

    if time > 5:
        delivery_status.append("Delayed")

    else:
        delivery_status.append("On Time")


# ------------------------------------------------------------
# CREATE DATAFRAME
# ------------------------------------------------------------

logistics_data = pd.DataFrame({
    "shipment_id": range(1, n_shipments + 1),
    "warehouse": warehouses,
    "destination_region": regions,
    "transport_mode": transport_modes,
    "distance_km": distance_km,
    "shipment_volume": shipment_volume,
    "transport_cost": transport_cost,
    "delivery_time_days": delivery_time_days,
    "delivery_status": delivery_status
})


# Save dataset

logistics_data.to_csv(
    "data/week4_logistics_dataset.csv",
    index=False
)

print("Dataset created successfully.")
print("Dataset shape:", logistics_data.shape)


# ============================================================
# 3. PROBLEM DEFINITION
# ============================================================

print("\n" + "=" * 70)
print("STEP 2: PREDICTION PROBLEM")
print("=" * 70)

print("\nTarget variable:")
print("delivery_time_days")

print("\nInput features:")
print(
    [
        "warehouse",
        "destination_region",
        "transport_mode",
        "distance_km",
        "shipment_volume",
        "transport_cost"
    ]
)


# ============================================================
# 4. FEATURE AND TARGET SELECTION
# ============================================================

features = [
    "warehouse",
    "destination_region",
    "transport_mode",
    "distance_km",
    "shipment_volume",
    "transport_cost"
]

target = "delivery_time_days"

X = logistics_data[features]
y = logistics_data[target]


# ============================================================
# 5. TRAIN TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("STEP 3: TRAIN-TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ============================================================
# 6. PREPROCESSING
# ============================================================

categorical_features = [
    "warehouse",
    "destination_region",
    "transport_mode"
]

numerical_features = [
    "distance_km",
    "shipment_volume",
    "transport_cost"
]


numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)


categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_transformer,
            numerical_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================================
# 7. LINEAR REGRESSION MODEL
# ============================================================

print("\n" + "=" * 70)
print("STEP 4: TRAINING LINEAR REGRESSION")
print("=" * 70)

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(
    X_train,
    y_train
)

linear_predictions = linear_model.predict(
    X_test
)


# ============================================================
# 8. RANDOM FOREST MODEL
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: TRAINING RANDOM FOREST MODEL")
print("=" * 70)

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                min_samples_split=4,
                n_jobs=-1
            )
        )
    ]
)

random_forest_model.fit(
    X_train,
    y_train
)

rf_predictions = random_forest_model.predict(
    X_test
)


# ============================================================
# 9. MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    actual_values,
    predicted_values
):

    mae = mean_absolute_error(
        actual_values,
        predicted_values
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            predicted_values
        )
    )

    r2 = r2_score(
        actual_values,
        predicted_values
    )

    print("\n" + model_name)
    print("-" * 40)

    print(
        "MAE:",
        round(mae, 4)
    )

    print(
        "RMSE:",
        round(rmse, 4)
    )

    print(
        "R-squared:",
        round(r2, 4)
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# 10. EVALUATE BOTH MODELS
# ============================================================

print("\n" + "=" * 70)
print("STEP 6: MODEL EVALUATION")
print("=" * 70)


linear_results = evaluate_model(
    "Linear Regression",
    y_test,
    linear_predictions
)


rf_results = evaluate_model(
    "Random Forest Regressor",
    y_test,
    rf_predictions
)


# ============================================================
# 11. SAVE MODEL COMPARISON
# ============================================================

model_results = pd.DataFrame(
    [
        linear_results,
        rf_results
    ]
)

model_results.to_csv(
    "outputs/model_performance_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully.")


# ============================================================
# 12. CROSS VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 7: CROSS VALIDATION")
print("=" * 70)


cv_scores = cross_val_score(
    random_forest_model,
    X,
    y,
    cv=5,
    scoring="neg_mean_absolute_error"
)

cv_mae_scores = -cv_scores

print(
    "Cross-validation MAE scores:",
    np.round(cv_mae_scores, 4)
)

print(
    "Average CV MAE:",
    round(cv_mae_scores.mean(), 4)
)


cv_summary = pd.DataFrame({
    "Fold": range(1, 6),
    "MAE": cv_mae_scores
})

cv_summary.to_csv(
    "outputs/cross_validation_results.csv",
    index=False
)


# ============================================================
# 13. PREDICTED VS ACTUAL VISUALIZATION
# ============================================================

print("\nCreating predicted vs actual visualization...")

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    rf_predictions,
    alpha=0.6
)

min_value = min(
    y_test.min(),
    rf_predictions.min()
)

max_value = max(
    y_test.max(),
    rf_predictions.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--",
    label="Perfect Prediction"
)

plt.title(
    "Actual vs Predicted Delivery Time"
)

plt.xlabel(
    "Actual Delivery Time (Days)"
)

plt.ylabel(
    "Predicted Delivery Time (Days)"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print(
    "Creating feature importance analysis..."
)

rf_preprocessor = random_forest_model.named_steps[
    "preprocessor"
]

rf_model = random_forest_model.named_steps[
    "model"
]

feature_names = rf_preprocessor.get_feature_names_out()

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    "Importance",
    ascending=False
)


feature_importance.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title(
    "Feature Importance for Delivery Time Prediction"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Features"
)

plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. SAVE BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("STEP 8: SAVING BEST MODEL")
print("=" * 70)

best_model = random_forest_model

with open(
    "models/best_delivery_time_model.pkl",
    "wb"
) as file:

    pickle.dump(
        best_model,
        file
    )

print(
    "Best model saved successfully."
)


# ============================================================
# 16. OPTIMIZATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("STEP 9: LOGISTICS OPTIMIZATION ANALYSIS")
print("=" * 70)


# Predict delivery time for all shipments

all_predictions = best_model.predict(X)

logistics_data[
    "predicted_delivery_time"
] = np.round(
    all_predictions,
    2
)


# Identify high-risk shipments

logistics_data[
    "risk_category"
] = pd.cut(
    logistics_data[
        "predicted_delivery_time"
    ],
    bins=[
        0,
        3,
        5,
        np.inf
    ],
    labels=[
        "Low Risk",
        "Medium Risk",
        "High Risk"
    ]
)


# Calculate risk summary

risk_summary = (
    logistics_data
    .groupby(
        "risk_category",
        observed=True
    )
    .agg(
        shipments=(
            "shipment_id",
            "count"
        ),
        average_predicted_time=(
            "predicted_delivery_time",
            "mean"
        ),
        average_transport_cost=(
            "transport_cost",
            "mean"
        )
    )
    .reset_index()
)


risk_summary.to_csv(
    "outputs/optimization_risk_summary.csv",
    index=False
)


# Save optimized dataset

logistics_data.to_csv(
    "outputs/predicted_logistics_data.csv",
    index=False
)


print(
    "\nRisk Category Summary:"
)

print(
    risk_summary
)


# ============================================================
# 17. OPTIMIZATION VISUALIZATION
# ============================================================

print(
    "\nCreating shipment risk category visualization..."
)

risk_counts = (
    logistics_data[
        "risk_category"
    ]
    .value_counts()
)


plt.figure(figsize=(8, 5))

risk_counts.plot(
    kind="bar"
)

plt.title(
    "Shipment Risk Categories Based on Predicted Delivery Time"
)

plt.xlabel(
    "Risk Category"
)

plt.ylabel(
    "Number of Shipments"
)

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    "outputs/shipment_risk_categories.png",
    dpi=300
)

plt.close()


# ============================================================
# 18. AUTOMATED OPTIMIZATION INSIGHTS
# ============================================================

highest_importance_feature = (
    feature_importance
    .iloc[0]["Feature"]
)


high_risk_shipments = (
    logistics_data[
        logistics_data[
            "risk_category"
        ] == "High Risk"
    ]
)


print("\n" + "=" * 70)
print("STEP 10: KEY INSIGHTS AND OPTIMIZATION")
print("=" * 70)

print(
    "\nMost important predictive feature:",
    highest_importance_feature
)

print(
    "High-risk shipments:",
    len(high_risk_shipments)
)

print(
    "Optimization strategy:"
)

print(
    "1. Prioritize high-risk shipments for closer monitoring."
)

print(
    "2. Consider faster transport modes for urgent deliveries."
)

print(
    "3. Improve planning for shipments with long predicted delivery times."
)

print(
    "4. Use prediction results for proactive resource allocation."
)

print(
    "5. Monitor the most important predictive variables regularly."
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Metric": [
        "Total Shipments",
        "Training Records",
        "Testing Records",
        "Linear Regression MAE",
        "Random Forest MAE",
        "Linear Regression RMSE",
        "Random Forest RMSE",
        "Linear Regression R2",
        "Random Forest R2",
        "Average Cross Validation MAE",
        "High Risk Shipments"
    ],
    "Value": [
        len(logistics_data),
        len(X_train),
        len(X_test),
        linear_results["MAE"],
        rf_results["MAE"],
        linear_results["RMSE"],
        rf_results["RMSE"],
        linear_results["R2"],
        rf_results["R2"],
        cv_mae_scores.mean(),
        len(high_risk_shipments)
    ]
})


summary.to_csv(
    "outputs/week4_project_summary.csv",
    index=False
)


# ============================================================
# 20. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("WEEK 4 PREDICTIVE MODELING PROJECT COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated project files:")

print(
    "1. data/week4_logistics_dataset.csv"
)

print(
    "2. outputs/model_performance_comparison.csv"
)

print(
    "3. outputs/cross_validation_results.csv"
)

print(
    "4. outputs/actual_vs_predicted.png"
)

print(
    "5. outputs/feature_importance.csv"
)

print(
    "6. outputs/feature_importance.png"
)

print(
    "7. outputs/optimization_risk_summary.csv"
)

print(
    "8. outputs/predicted_logistics_data.csv"
)

print(
    "9. outputs/shipment_risk_categories.png"
)

print(
    "10. outputs/week4_project_summary.csv"
)

print(
    "11. models/best_delivery_time_model.pkl"
)

print("\nProject completed successfully!")