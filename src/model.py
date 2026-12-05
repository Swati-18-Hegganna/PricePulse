import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["category", "season"]
NUMERIC = ["base_price", "competitor_price", "inventory", "demand", "discount_rate"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "suggested_price"

def _make_preprocessor():
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])

def train_models(data: pd.DataFrame):
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
    }
    # XGBoost is included as an optional second algorithm. A sklearn
    # gradient-boosting fallback keeps the app runnable if it is unavailable.
    try:
        from xgboost import XGBRegressor
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=180, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
            random_state=42, n_jobs=2
        )
    except ImportError:
        candidates["Gradient Boosting fallback"] = HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.06, max_leaf_nodes=20, random_state=42
        )

    trained, records = {}, []
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocess", _make_preprocessor()), ("regressor", estimator)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        trained[name] = pipeline
        records.append({"Model": name,
                        "MAE (₹)": round(float(mean_absolute_error(y_test, pred)), 2),
                        "R²": round(float(r2_score(y_test, pred)), 4)})
    comparison = pd.DataFrame(records).sort_values("MAE (₹)")
    selected_name = str(comparison.iloc[0]["Model"])
    selected_model = trained[selected_name]
    metrics = {
        "mae": float(comparison.iloc[0]["MAE (₹)"]),
        "r2": float(comparison.iloc[0]["R²"]),
        "rows": int(len(data))
    }
    # Feature importance is available for tree models.
    preprocessor = selected_model.named_steps["preprocess"]
    regressor = selected_model.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    if hasattr(regressor, "feature_importances_"):
        values = regressor.feature_importances_
    else:
        values = [0.0] * len(names)
    importance = pd.DataFrame({"feature": names, "importance": values})
    importance["feature"] = importance["feature"].str.replace("categorical__", "", regex=False).str.replace("numeric__", "", regex=False)
    importance = importance.sort_values("importance", ascending=False).head(10)
    return selected_model, selected_name, metrics, importance, comparison

def predict_price(model, values: dict) -> float:
    row = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict(row)[0])
