"""
Classification Engine: Logistic Regression, Odds Ratios, Confusion Matrix, ROC-AUC & Threshold Tuning
Module 05: Supervised Learning — Classification
Author: Machine Learning B02 Production Series
"""

import os
import math
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)
from sklearn.preprocessing import StandardScaler


class ClassificationEngine:
    """
    Algorithmic engine for Logistic Regression classification with scikit-learn,
    including odds ratio interpretations, confusion matrix threshold dynamics, and ROC/PR curves.
    """

    def __init__(self, data_path: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path = data_path or os.path.join(base_dir, "data", "loan_classification.csv")
        self.df = pd.read_csv(self.data_path)
        self.feature_cols = [
            'age', 'income_thousands', 'credit_score', 'debt_to_income',
            'employment_years', 'loan_amount_thousands', 'prior_defaults'
        ]
        self.target_col = 'default_risk'
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.y_test_cached = None
        self.y_probs_cached = None

    def train_model(
        self,
        penalty: str = "l2",
        c_param: float = 1.0,
        threshold: float = 0.5,
        test_size: float = 0.2,
        stratify: bool = True,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Trains Logistic Regression model and computes metrics at specified decision threshold.
        """
        penalty = penalty.lower().strip()
        if penalty not in {"l1", "l2"}:
            raise ValueError("penalty must be either 'l1' or 'l2'")
        if c_param <= 0:
            raise ValueError("c_param must be greater than zero")

        X = self.df[self.feature_cols].to_numpy(dtype=float)
        y = self.df[self.target_col].to_numpy(dtype=int)

        strat = y if stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=strat, random_state=random_state
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # l1_ratio=0 selects L2 and l1_ratio=1 selects L1. Using the modern
        # parameter avoids the deprecated `penalty` argument in current sklearn.
        model = LogisticRegression(
            C=c_param,
            solver="saga",
            l1_ratio=1.0 if penalty == "l1" else 0.0,
            max_iter=5000,
            random_state=random_state,
            tol=1e-4
        )
        model.fit(X_train_scaled, y_train)

        # Predict probabilities
        y_test_probs = model.predict_proba(X_test_scaled)[:, 1]
        self.y_test_cached = y_test
        self.y_probs_cached = y_test_probs
        self.model = model
        self.scaler = scaler
        self.is_trained = True

        return self.evaluate_at_threshold(threshold=threshold)

    def evaluate_at_threshold(self, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Recomputes classification metrics, confusion matrix, and odds ratios
        for any arbitrary decision threshold tau.
        """
        if self.y_test_cached is None or self.y_probs_cached is None:
            return self.train_model(threshold=threshold)

        y_test = self.y_test_cached
        y_probs = self.y_probs_cached
        y_pred = (y_probs >= threshold).astype(int)

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        spec = float(tn / max(1, (tn + fp)))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_probs))

        # ROC Curve coordinates
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        roc_points = [
            {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
            for f, t in zip(fpr[::max(1, len(fpr)//25)], tpr[::max(1, len(tpr)//25)])
        ]

        # Precision-Recall Curve coordinates
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_probs)
        pr_points = [
            {"recall": round(float(r), 4), "precision": round(float(p), 4)}
            for r, p in zip(pr_rec[::max(1, len(pr_rec)//25)], pr_prec[::max(1, len(pr_prec)//25)])
        ]

        # Odds Ratios interpretation: OR = exp(beta)
        # Note: coefficients are from scaled data, so each represents impact of 1 standard deviation
        odds_ratios = []
        for name, coef in zip(self.feature_cols, self.model.coef_[0]):
            or_val = float(np.exp(coef))
            pct_change = round((or_val - 1.0) * 100.0, 1)
            interp = (
                f"+{pct_change}% higher odds of default per +1 StdDev" if pct_change > 0
                else f"{pct_change}% lower odds of default per +1 StdDev"
            )
            odds_ratios.append({
                "feature": name,
                "coefficient_beta": round(float(coef), 4),
                "odds_ratio": round(or_val, 4),
                "pct_change_in_odds": pct_change,
                "interpretation": interp
            })
        odds_ratios.sort(key=lambda x: abs(x["coefficient_beta"]), reverse=True)

        return {
            "threshold": threshold,
            "metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall_sensitivity": round(rec, 4),
                "specificity": round(spec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4)
            },
            "confusion_matrix": {
                "tp": int(tp), "fp": int(fp),
                "tn": int(tn), "fn": int(fn),
                "total": int(len(y_test))
            },
            "odds_ratios": odds_ratios,
            "roc_curve": roc_points,
            "pr_curve": pr_points
        }

    def predict_sample(self, features: Dict[str, float], threshold: float = 0.5) -> Dict[str, Any]:
        """Runs single-sample inference, returning probability and risk assessment."""
        if not self.is_trained or self.model is None or self.scaler is None:
            self.train_model(threshold=threshold)

        vec = np.array([[features.get(f, 0.0) for f in self.feature_cols]], dtype=np.float32)
        vec_scaled = self.scaler.transform(vec)

        prob = float(self.model.predict_proba(vec_scaled)[0, 1])
        prediction = 1 if prob >= threshold else 0

        risk_tier = "CRITICAL_RISK" if prob > 0.75 else ("ELEVATED_RISK" if prob >= threshold else "LOW_RISK")

        # Feature log-odds contributions (waterfall)
        contributions = []
        for name, val_scaled, coef in zip(self.feature_cols, vec_scaled[0], self.model.coef_[0]):
            effect = float(val_scaled * coef)
            contributions.append({
                "feature": name,
                "log_odds_effect": round(effect, 3),
                "direction": "Pushes toward default" if effect > 0 else "Pushes toward approval"
            })
        contributions.sort(key=lambda x: abs(x["log_odds_effect"]), reverse=True)

        return {
            "default_probability": round(prob, 4),
            "predicted_probability": round(prob, 4),
            "default_probability_pct": round(prob * 100.0, 1),
            "prediction": prediction,
            "decision": "DENIED / DEFAULT RISK" if prediction == 1 else "APPROVED / LOW RISK",
            "risk_tier": risk_tier,
            "threshold_used": threshold,
            "feature_contributions": contributions[:4],
            "input_features": features
        }
