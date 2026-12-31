import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["GrLivArea", "OverallQual", "TotalBsmtSF", "YearBuilt",
           "BedroomAbvGr", "FullBath", "GarageCars", "LotArea"]
CATEGORICAL = ["Neighborhood", "HouseStyle"]

df = pd.read_csv("data/raw_housing.csv")
X = df[NUMERIC + CATEGORICAL]
y = np.log(df["SalePrice"])  # log makes skewed prices easier to model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def build(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])

models = {"Linear Regression": build(LinearRegression()),
          "Random Forest": build(RandomForestRegressor(n_estimators=100, random_state=42))}
rows = []
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    real, pred = np.exp(y_test), np.exp(pipe.predict(X_test))
    rows.append({"Model": name, "R2": r2_score(real, pred),
                 "MAE": mean_absolute_error(real, pred),
                 "RMSE": np.sqrt(mean_squared_error(real, pred))})
results = pd.DataFrame(rows)
print(results.round(3))

final = models["Linear Regression"]  # the model the task asks for
errors = y_test - final.predict(X_test)
os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": final, "results": results,
             "low": np.quantile(errors, 0.1), "high": np.quantile(errors, 0.9),
             "numeric": NUMERIC, "categorical": CATEGORICAL},
            "models/house_model.joblib")
print("Saved models/house_model.joblib")