"""
ML Model Trainer for Kanniyakumari Rice Yield Prediction
"""

import os, json, joblib, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, BaggingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    print("XGBoost not found. pip install xgboost")
    exit(1)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "kanniyakumari_rice_yield.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {len(df)} records")
    cat_cols = ["season","variety","soil_type","irrigation_method","transplant_method","prev_crop","village"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    df["temp_squared"]          = df["temperature_c"] ** 2
    df["rain_temp_interaction"] = df["rainfall_mm"] * df["temperature_c"]
    df["npk_total"]             = df["nitrogen_kg_ha"] + df["phosphorus_kg_ha"] + df["potassium_kg_ha"]
    df["rain_per_temp"]         = df["rainfall_mm"] / (df["temperature_c"] + 1)
    feature_cols = ["year","rainfall_mm","temperature_c","nitrogen_kg_ha","phosphorus_kg_ha",
        "potassium_kg_ha","pesticide_kg_ha","organic_matter_pct","pest_pressure","area_ha",
        "crop_age_days","season_enc","variety_enc","soil_type_enc","irrigation_method_enc",
        "transplant_method_enc","prev_crop_enc","temp_squared","rain_temp_interaction","npk_total","rain_per_temp"]
    X = df[feature_cols].values
    y = df["yield_kg_ha"].values
    return X, y, feature_cols, encoders, df

def train_all_models(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc):
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_split=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_split=4, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.08, max_depth=5, random_state=42),
        "Bagging Regressor": BaggingRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.08, max_depth=5, random_state=42, verbosity=0),
    }
    scale_needed = {"Linear Regression", "K-Nearest Neighbors"}
    results = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    print("\n" + "="*75)
    print(f"{'Model':<22} {'R2':>8} {'RMSE':>10} {'MAE':>10} {'MAPE':>8}  CV R2")
    print("="*75)
    for name, model in models.items():
        Xtr = X_train_sc if name in scale_needed else X_train
        Xte = X_test_sc  if name in scale_needed else X_test
        X_all = np.vstack([Xtr, Xte])
        y_all = np.concatenate([y_train, y_test])
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        r2   = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        map_ = mape(y_test, y_pred)
        cv_scores = cross_val_score(model, X_all, y_all, cv=kf, scoring="r2")
        cv_mean, cv_std = cv_scores.mean(), cv_scores.std()
        results[name] = {"model":model,"r2":r2,"rmse":rmse,"mae":mae,"mape":map_,"cv_mean":cv_mean,"cv_std":cv_std,"uses_scaler":name in scale_needed}
        print(f"{name:<22} {r2:>8.4f} {rmse:>10.1f} {mae:>10.1f} {map_:>7.2f}%  {cv_mean:.4f}±{cv_std:.4f}")
    print("="*75)
    return results

def main():
    print("Kanniyakumari Rice Yield Prediction — XGBoost Force Mode")
    X, y, feature_cols, encoders, df = load_and_prepare()
    Q1, Q3 = np.percentile(y, 25), np.percentile(y, 75)
    IQR    = Q3 - Q1
    mask   = (y >= Q1 - 1.5*IQR) & (y <= Q3 + 1.5*IQR)
    X, y   = X[mask], y[mask]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    results = train_all_models(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)

    # ✅ FORCE XGBoost as best model (user choice)
    best_name = "XGBoost"
    best      = results[best_name]

    print(f"\n✅ FORCED Best Model : {best_name}")
    print(f"   R2   = {best['r2']:.4f}")
    print(f"   RMSE = {best['rmse']:.1f} kg/ha")
    print(f"   MAPE = {best['mape']:.2f}%")
    print(f"   CV R2 = {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")

    joblib.dump(best["model"], os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(scaler,        os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(encoders,      os.path.join(MODEL_DIR, "encoders.pkl"))

    all_scores = {name: {"r2":round(r["r2"],4),"rmse":round(r["rmse"],2),"mae":round(r["mae"],2),"mape":round(r["mape"],2),"cv_mean":round(r["cv_mean"],4),"cv_std":round(r["cv_std"],4)} for name, r in results.items()}
    metadata = {
        "best_model_name":        best_name,
        "best_model_r2":          round(best["r2"], 4),
        "best_model_uses_scaler": best["uses_scaler"],
        "feature_names":          feature_cols,
        "all_model_scores":       all_scores,
        "dataset_size":           int(len(y)),
        "train_size":             int(len(y_train)),
        "test_size":              int(len(y_test)),
        "encoder_classes":        {col: list(le.classes_) for col, le in encoders.items()},
        "target":   "yield_kg_ha",
        "district": "Kanniyakumari",
        "state":    "Tamil Nadu",
        "models_trained": list(results.keys()),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Saved: best_model.pkl (XGBoost), scaler.pkl, encoders.pkl, metadata.json")
    print("\n📊 All Models Ranking:")
    for name, sc in sorted(all_scores.items(), key=lambda x: -x[1]["r2"]):
        marker = " ← SAVED (XGBoost forced)" if name == best_name else ""
        print(f"   {name:<22} R2={sc['r2']:.4f}{marker}")

if __name__ == "__main__":
    main()