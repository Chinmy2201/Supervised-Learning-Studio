"""
Regression Engine: Linear, Ridge, and Lasso regression with leakage-safe scaling,
consistent coefficient reporting, cross-validation, and calibrated prediction intervals.
"""

import os
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import shapiro
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class RegressionEngine:
    """Regression engine for the housing-price dataset."""

    def __init__(self, data_path: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path = data_path or os.path.join(base_dir, "data", "housing_regression.csv")
        self.df = pd.read_csv(self.data_path)
        self.feature_cols = [
            "square_feet", "bedrooms", "bathrooms", "distance_miles",
            "school_rating", "age_years"
        ]
        self.target_col = "price_thousands"
        self.model = None                 # estimator trained on scaled predictors
        self.scaler = None                # scaler fitted on training predictors only
        self.is_trained = False
        self.prediction_interval_radius = None

        required = self.feature_cols + [self.target_col]
        missing = [col for col in required if col not in self.df.columns]
        if missing:
            raise ValueError(f"Housing dataset is missing required columns: {missing}")
        if self.df[required].isna().any().any():
            raise ValueError("Housing dataset contains missing values in required columns.")

    @staticmethod
    def _make_estimator(algorithm: str, alpha: float, random_state: int):
        if algorithm == "ridge":
            return Ridge(alpha=alpha)
        if algorithm == "lasso":
            return Lasso(alpha=alpha, max_iter=10000, selection="cyclic")
        return LinearRegression()

    def train_model(
        self,
        algorithm: str = "linear",
        alpha: float = 1.0,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """Fit on the training split only and evaluate on a held-out test split."""
        algorithm = algorithm.lower().strip()
        if algorithm not in {"linear", "ridge", "lasso"}:
            raise ValueError("algorithm must be one of: linear, ridge, lasso")
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1")
        if algorithm in {"ridge", "lasso"} and alpha <= 0:
            raise ValueError("alpha must be greater than zero for Ridge and Lasso")

        X = self.df[self.feature_cols].to_numpy(dtype=float)
        y = self.df[self.target_col].to_numpy(dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Scaling is learned only from training data. The same transformed model is
        # used for metrics, coefficients, cross-validation, and inference.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = self._make_estimator(algorithm, alpha, random_state)
        model.fit(X_train_scaled, y_train)

        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)

        r2_train = float(r2_score(y_train, y_train_pred))
        r2_test = float(r2_score(y_test, y_test_pred))
        n_test = len(y_test)
        p = X.shape[1]
        adjusted_r2 = 1.0 - (1.0 - r2_test) * (n_test - 1) / max(1, n_test - p - 1)
        mse_test = float(mean_squared_error(y_test, y_test_pred))
        rmse_test = float(np.sqrt(mse_test))
        mae_test = float(mean_absolute_error(y_test, y_test_pred))

        # Each CV fold fits its own scaler inside the pipeline, preventing leakage.
        cv_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", self._make_estimator(algorithm, alpha, random_state))
        ])
        cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(cv_pipeline, X, y, cv=cv, scoring="r2")

        residuals = y_test - y_test_pred
        diff_res = np.diff(residuals)
        denominator = float(np.sum(residuals ** 2))
        dw_stat = float(np.sum(diff_res ** 2) / denominator) if denominator > 0 else 0.0
        try:
            _, normality_p = shapiro(residuals)
            normality_p = float(normality_p)
            normality_label = (
                "No statistically significant departure from normality detected "
                f"(Shapiro-Wilk p={normality_p:.3f})"
                if normality_p >= 0.05 else
                f"Residuals depart from normality (Shapiro-Wilk p={normality_p:.3f})"
            )
        except Exception:
            normality_p = None
            normality_label = "Normality test could not be computed."

        residual_sample = [
            {
                "actual": round(float(actual), 1),
                "predicted": round(float(predicted), 1),
                "residual": round(float(residual), 2)
            }
            for actual, predicted, residual in zip(y_test[:30], y_test_pred[:30], residuals[:30])
        ]

        # A split-conformal-style absolute-error radius is calibrated on the held-out
        # calibration split. The interval is approximate under exchangeability.
        abs_errors = np.sort(np.abs(residuals))
        n_cal = len(abs_errors)
        conformal_index = min(n_cal - 1, max(0, int(np.ceil((n_cal + 1) * 0.95)) - 1))
        interval_radius = float(abs_errors[conformal_index]) if n_cal else 0.0

        # Convert standardized-model parameters back to original feature units.
        scaled_coef = np.asarray(model.coef_, dtype=float).reshape(-1)
        raw_coef = scaled_coef / scaler.scale_
        raw_intercept = float(model.intercept_ - np.dot(raw_coef, scaler.mean_))
        target_sd = float(np.std(y_train, ddof=0)) or 1.0

        coefficient_rows = []
        for name, raw_beta, scaled_beta in zip(self.feature_cols, raw_coef, scaled_coef):
            impact = "Increases price" if raw_beta > 0 else "Decreases price"
            coefficient_rows.append({
                "feature": name,
                "raw_coefficient": round(float(raw_beta), 6),
                "standardized_beta": round(float(scaled_beta / target_sd), 4),
                "impact_direction": impact,
                "interpretation": (
                    f"Each 1-unit increase changes estimated price by "
                    f"${float(raw_beta) * 1000:,.2f}, holding other features constant."
                )
            })
        coefficient_rows.sort(key=lambda row: abs(row["standardized_beta"]), reverse=True)

        self.model = model
        self.scaler = scaler
        self.prediction_interval_radius = interval_radius
        self.is_trained = True

        return {
            "algorithm": algorithm.upper(),
            "alpha": alpha if algorithm != "linear" else 0.0,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "metrics": {
                "r2_score": round(r2_test, 4),
                "adjusted_r2": round(float(adjusted_r2), 4),
                "train_r2_score": round(r2_train, 4),
                "rmse": round(rmse_test, 2),
                "mae": round(mae_test, 2),
                "mse": round(mse_test, 2),
                "cv_r2_mean": round(float(np.mean(cv_scores)), 4),
                "cv_r2_std": round(float(np.std(cv_scores)), 4)
            },
            "intercept": round(raw_intercept, 6),
            "coefficients": coefficient_rows,
            "residual_sample": residual_sample,
            "residuals_diagnostics": {
                "mean_residual": round(float(np.mean(residuals)), 4),
                "std_residual": round(float(np.std(residuals)), 4),
                "durbin_watson": round(dw_stat, 3),
                "durbin_watson_caveat": (
                    "The holdout rows were randomly shuffled; Durbin-Watson is only interpretable "
                    "when observations retain a meaningful sequence (for example, time order)."
                ),
                "normality_check": normality_label,
                "normality_p_value": round(normality_p, 4) if normality_p is not None else None
            },
            "prediction_interval": {
                "method": "95% empirical split-conformal-style absolute-residual interval",
                "radius_thousands": round(interval_radius, 2),
                "calibration_samples": n_cal
            }
        }

    def predict_sample(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Predict one custom house and return a calibrated approximate prediction interval."""
        if not self.is_trained or self.model is None or self.scaler is None:
            self.train_model()

        missing = [feature for feature in self.feature_cols if feature not in features]
        if missing:
            raise ValueError(f"Missing prediction features: {missing}")
        vector = np.array([[float(features[name]) for name in self.feature_cols]], dtype=float)
        prediction = float(self.model.predict(self.scaler.transform(vector))[0])
        radius = float(self.prediction_interval_radius or 0.0)
        lower, upper = prediction - radius, prediction + radius
        interval = [round(lower, 2), round(upper, 2)]

        return {
            "predicted_price_thousands": round(prediction, 2),
            "predicted_price_dollars": round(prediction * 1000, 2),
            "prediction_interval_thousands": interval,
            "prediction_interval_method": "Approximate 95% empirical split-conformal-style interval",
            "confidence_range_thousands": interval,  # Backward-compatible field name.
            "input_features": features
        }
