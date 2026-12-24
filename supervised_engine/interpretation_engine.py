"""
Supervised Learning Studio - Interpretation Engine
Handles Multicollinearity diagnostics, Variance Inflation Factor (VIF),
Correlation Analysis, and Partial Dependence marginal effects.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


class InterpretationEngine:
    def __init__(self, data_path_housing: Optional[str] = None,
                 data_path_loan: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path_housing = data_path_housing or os.path.join(base_dir, "data", "housing_regression.csv")
        self.data_path_loan = data_path_loan or os.path.join(base_dir, "data", "loan_classification.csv")

    def compute_vif_and_correlations(self, domain: str = "housing") -> Dict[str, Any]:
        """
        Calculates Variance Inflation Factor (VIF = 1 / (1 - R_j^2)) for each feature
        by regressing each predictor against all remaining predictors.
        Also calculates the Pearson correlation matrix.
        """
        if domain == "housing":
            df = pd.read_csv(self.data_path_housing)
            features = ["square_feet", "bedrooms", "bathrooms", "distance_miles", "school_rating", "age_years"]
        else:
            df = pd.read_csv(self.data_path_loan)
            features = ["age", "income_thousands", "credit_score", "debt_to_income", "employment_years", "loan_amount_thousands", "prior_defaults"]

        X = df[features].values
        n_features = len(features)

        # 1. Pearson Correlation Matrix
        corr_matrix = df[features].corr().round(3).to_dict()

        # 2. VIF Calculation
        vif_results = []
        for i, target_feat in enumerate(features):
            y_i = X[:, i]
            other_indices = [idx for idx in range(n_features) if idx != i]
            X_other = X[:, other_indices]

            reg = LinearRegression()
            reg.fit(X_other, y_i)
            r_squared = reg.score(X_other, y_i)

            if r_squared >= 0.9999:
                vif_val = 999.99
            else:
                vif_val = 1.0 / (1.0 - r_squared)

            if vif_val < 5.0:
                severity = "Low (Healthy)"
                action = "Safe to retain without standard error inflation."
            elif vif_val < 10.0:
                severity = "Moderate"
                action = "Monitor predictor; mild covariance with other features."
            else:
                severity = "High (Collinear)"
                action = "Consider Ridge regularization (L2) or feature elimination."

            vif_results.append({
                "feature": target_feat,
                "r_squared_auxiliary": round(float(r_squared), 4),
                "vif": round(float(vif_val), 2),
                "severity": severity,
                "recommendation": action
            })

        # Sort by VIF descending
        vif_results.sort(key=lambda item: item["vif"], reverse=True)

        return {
            "domain": domain,
            "features": features,
            "vif_table": vif_results,
            "correlation_matrix": corr_matrix,
            "pedagogical_guidance": (
                "Variance Inflation Factor (VIF) quantifies how much the variance of an estimated regression "
                "coefficient is inflated due to collinearity with other predictors. VIF > 5-10 indicates unstable "
                "coefficient estimates where standard errors blow up."
            )
        }

    def compute_partial_dependence(self, domain: str = "housing",
                                   feature_name: Optional[str] = None,
                                   grid_resolution: int = 25) -> Dict[str, Any]:
        """
        Computes 1D Partial Dependence (marginal response) of a target prediction
        holding all other features fixed at their sample median.
        """
        if domain == "housing":
            df = pd.read_csv(self.data_path_housing)
            features = ["square_feet", "bedrooms", "bathrooms", "distance_miles", "school_rating", "age_years"]
            target = "price_thousands"
            if not feature_name or feature_name not in features:
                feature_name = "square_feet"

            X = df[features].values
            y = df[target].values

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model = LinearRegression()
            model.fit(X_scaled, y)

            target_idx = features.index(feature_name)
            feat_min = float(df[feature_name].min())
            feat_max = float(df[feature_name].max())
            grid_values = np.linspace(feat_min, feat_max, grid_resolution)

            # Baseline row at medians
            base_row = df[features].median().values

            predictions = []
            for val in grid_values:
                temp_row = base_row.copy()
                temp_row[target_idx] = val
                scaled_row = scaler.transform(temp_row.reshape(1, -1))
                pred = model.predict(scaled_row)[0]
                predictions.append(round(float(pred), 2))

            return {
                "domain": "housing (Regression)",
                "target_name": "Predicted Price ($k)",
                "feature_name": feature_name,
                "grid_values": [round(float(v), 2) for v in grid_values],
                "predictions": predictions,
                "baseline_medians": {f: round(float(df[f].median()), 2) for f in features},
                "insight": f"Marginal effect of '{feature_name}' on house price with all other variables held at median."
            }

        else:
            df = pd.read_csv(self.data_path_loan)
            features = ["age", "income_thousands", "credit_score", "debt_to_income", "employment_years", "loan_amount_thousands", "prior_defaults"]
            target = "default_risk"
            if not feature_name or feature_name not in features:
                feature_name = "credit_score"

            X = df[features].values
            y = df[target].values

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model = LogisticRegression(max_iter=1000)
            model.fit(X_scaled, y)

            target_idx = features.index(feature_name)
            feat_min = float(df[feature_name].min())
            feat_max = float(df[feature_name].max())
            grid_values = np.linspace(feat_min, feat_max, grid_resolution)

            base_row = df[features].median().values

            probabilities = []
            for val in grid_values:
                temp_row = base_row.copy()
                temp_row[target_idx] = val
                scaled_row = scaler.transform(temp_row.reshape(1, -1))
                prob = model.predict_proba(scaled_row)[0, 1]
                probabilities.append(round(float(prob), 4))

            return {
                "domain": "loan (Classification)",
                "target_name": "Predicted Default Probability P(Y=1)",
                "feature_name": feature_name,
                "grid_values": [round(float(v), 2) for v in grid_values],
                "predictions": probabilities,
                "baseline_medians": {f: round(float(df[f].median()), 2) for f in features},
                "insight": f"Marginal sigmoid risk curve showing how changing '{feature_name}' alters default risk."
            }
