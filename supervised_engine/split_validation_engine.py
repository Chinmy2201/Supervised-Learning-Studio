"""Train/test splitting, leakage demonstrations, and bias-variance experiments."""

import os
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


class SplitValidationEngine:
    def __init__(self, data_path_housing: Optional[str] = None,
                 data_path_loan: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_path_housing = data_path_housing or os.path.join(base_dir, "data", "housing_regression.csv")
        self.data_path_loan = data_path_loan or os.path.join(base_dir, "data", "loan_classification.csv")

    def compare_split_strategies(self, test_size: float = 0.25,
                                 random_state: int = 42) -> Dict[str, Any]:
        """Compare random and stratified splits using the loan default target."""
        df = pd.read_csv(self.data_path_loan)
        y = df["default_risk"].to_numpy()
        total_len = len(y)
        overall_pos_rate = float(np.mean(y))

        train_idx_rand, test_idx_rand = train_test_split(
            np.arange(total_len), test_size=test_size, random_state=random_state,
            shuffle=True
        )
        train_y_rand, test_y_rand = y[train_idx_rand], y[test_idx_rand]

        train_idx_strat, test_idx_strat = train_test_split(
            np.arange(total_len), test_size=test_size, random_state=random_state,
            stratify=y
        )
        train_y_strat, test_y_strat = y[train_idx_strat], y[test_idx_strat]

        def counts(values):
            return {"class_0": int(np.sum(values == 0)), "class_1": int(np.sum(values == 1))}

        def split_stats(train_values, test_values):
            train_rate = float(np.mean(train_values))
            test_rate = float(np.mean(test_values))
            shift = abs(test_rate - overall_pos_rate) / max(overall_pos_rate, 1e-12) * 100
            return {
                "train_counts": counts(train_values),
                "test_counts": counts(test_values),
                "train_pos_rate": round(train_rate, 4),
                "test_pos_rate": round(test_rate, 4),
                "distribution_shift_percent": round(float(shift), 2)
            }

        return {
            "total_samples": total_len,
            "test_size": test_size,
            "overall_positive_rate": round(overall_pos_rate, 4),
            "overall_counts": counts(y),
            "random_split": split_stats(train_y_rand, test_y_rand),
            "stratified_split": split_stats(train_y_strat, test_y_strat),
            "pedagogical_insight": (
                "A random split can shift class prevalence through sampling variation. "
                "Stratification makes the train and test class proportions closely match "
                "the overall dataset, which is especially useful when the target is imbalanced."
            )
        }

    def simulate_data_leakage(self, test_size: float = 0.3,
                              random_state: int = 42) -> Dict[str, Any]:
        """Show how fitting a scaler before splitting exposes test-set statistics."""
        df = pd.read_csv(self.data_path_housing)
        features = [
            "square_feet", "bedrooms", "bathrooms", "distance_miles",
            "school_rating", "age_years"
        ]
        X = df[features].to_numpy(dtype=float)
        y = df["price_thousands"].to_numpy(dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Incorrect: preprocessing is fitted using both train and test observations.
        leaked_scaler = StandardScaler()
        leaked_all = leaked_scaler.fit_transform(np.vstack([X_train, X_test]))
        leaked_train = leaked_all[:len(X_train)]
        leaked_test = leaked_all[len(X_train):]
        leaked_model = LinearRegression().fit(leaked_train, y_train)
        leaked_pred = leaked_model.predict(leaked_test)
        leaked_rmse = float(np.sqrt(mean_squared_error(y_test, leaked_pred)))

        # Correct: all preprocessing parameters are learned from the training split only.
        clean_scaler = StandardScaler()
        clean_train = clean_scaler.fit_transform(X_train)
        clean_test = clean_scaler.transform(X_test)
        clean_model = LinearRegression().fit(clean_train, y_train)
        clean_pred = clean_model.predict(clean_test)
        clean_rmse = float(np.sqrt(mean_squared_error(y_test, clean_pred)))

        raw_mean_delta = np.abs(leaked_scaler.mean_ - clean_scaler.mean_)
        relative_mean_delta = raw_mean_delta / np.maximum(clean_scaler.scale_, 1e-12)
        worst_idx = int(np.argmax(relative_mean_delta))
        leaked_train_mean = np.mean(leaked_train, axis=0)
        clean_train_mean = np.mean(clean_train, axis=0)
        rmse_delta = abs(leaked_rmse - clean_rmse)

        return {
            "features": features,
            "test_size": test_size,
            "leaked_pipeline": {
                "description": "StandardScaler fitted on the combined train and test observations before model fitting.",
                "test_rmse": round(leaked_rmse, 4),
                "scaler_means": [round(float(v), 3) for v in leaked_scaler.mean_],
                "scaler_stds": [round(float(v), 3) for v in leaked_scaler.scale_],
                "transformed_train_means": [round(float(v), 4) for v in leaked_train_mean],
                "verdict": "LEAKAGE: TEST STATISTICS USED"
            },
            "proper_pipeline": {
                "description": "StandardScaler fitted only on the training split; the frozen scaler transforms the test split.",
                "test_rmse": round(clean_rmse, 4),
                "scaler_means": [round(float(v), 3) for v in clean_scaler.mean_],
                "scaler_stds": [round(float(v), 3) for v in clean_scaler.scale_],
                "transformed_train_means": [round(float(v), 4) for v in clean_train_mean],
                "verdict": "CLEAN: TRAIN-ONLY PREPROCESSING"
            },
            "leakage_impact": {
                "mean_shift_magnitude": [round(float(v), 4) for v in raw_mean_delta],
                "standardized_mean_shift": [round(float(v), 4) for v in relative_mean_delta],
                "max_mean_shift_feature": features[worst_idx],
                "rmse_absolute_difference": round(rmse_delta, 6),
                "performance_note": (
                    "The two RMSE values may be identical or very close here because ordinary least squares "
                    "is invariant to a non-zero affine rescaling of predictors. The leakage is proven by "
                    "the fact that the first scaler's means and standard deviations were computed using "
                    "held-out observations—not necessarily by a worse score on this particular model."
                ),
                "explanation": (
                    "The leaked scaler has access to the held-out feature distribution. In the clean "
                    "pipeline, the training data are centered using training-only statistics; in the leaked "
                    "pipeline, they generally are not. Fit every learned preprocessing step after splitting "
                    "and only on the training data (or inside a cross-validation Pipeline)."
                )
            }
        }

    def bias_variance_sweep(self, max_degree: int = 8, noise_level: float = 0.8,
                            n_samples: int = 72, random_state: int = 42) -> Dict[str, Any]:
        """Compare polynomial degrees using separate train, validation, and test sets."""
        if max_degree < 2 or max_degree > 10:
            raise ValueError("max_degree must be between 2 and 10")
        if noise_level <= 0:
            raise ValueError("noise_level must be greater than zero")

        rng = np.random.default_rng(random_state)
        x_raw = np.linspace(-3, 3, n_samples)
        y_true = 0.5 * (x_raw ** 2) - 1.2 * x_raw + 2.0 * np.sin(1.8 * x_raw)
        y = y_true + rng.normal(0, noise_level, n_samples)
        X = x_raw.reshape(-1, 1)

        # 60% train, 20% validation, 20% final test. Degree selection uses validation RMSE;
        # the final test set is not used to choose the winning degree.
        X_train, X_hold, y_train, y_hold = train_test_split(
            X, y, test_size=0.4, random_state=random_state
        )
        X_validation, X_test, y_validation, y_test = train_test_split(
            X_hold, y_hold, test_size=0.5, random_state=random_state
        )

        degrees = list(range(1, max_degree + 1))
        train_rmses, validation_rmses, test_rmses = [], [], []
        fitted_curves = {}
        x_scale = 3.0
        x_plot = (x_raw / x_scale).reshape(-1, 1)

        for degree in degrees:
            # Scale the one-dimensional input to [-1, 1] before expanding powers to
            # improve numerical stability for high polynomial degrees.
            Xtr = X_train / x_scale
            Xval = X_validation / x_scale
            Xte = X_test / x_scale
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            X_train_poly = poly.fit_transform(Xtr)
            X_val_poly = poly.transform(Xval)
            X_test_poly = poly.transform(Xte)

            model = LinearRegression().fit(X_train_poly, y_train)
            train_rmse = float(np.sqrt(mean_squared_error(y_train, model.predict(X_train_poly))))
            validation_rmse = float(np.sqrt(mean_squared_error(y_validation, model.predict(X_val_poly))))
            test_rmse = float(np.sqrt(mean_squared_error(y_test, model.predict(X_test_poly))))

            train_rmses.append(round(train_rmse, 4))
            validation_rmses.append(round(validation_rmse, 4))
            test_rmses.append(round(test_rmse, 4))

            if degree in {1, 2, 3, 5, max_degree}:
                fitted_curves[f"degree_{degree}"] = [
                    float(round(v, 3))
                    for v in model.predict(poly.transform(x_plot))
                ]

        best_idx = int(np.argmin(validation_rmses))
        optimal_degree = degrees[best_idx]
        best_validation = validation_rmses[best_idx]
        best_train = train_rmses[best_idx]

        diagnostics = []
        overfit_detected = False
        for idx, degree in enumerate(degrees):
            train_rmse = train_rmses[idx]
            validation_rmse = validation_rmses[idx]
            gap = validation_rmse - train_rmse
            if degree == 1 and validation_rmse > best_validation * 1.05:
                status = "Underfitting (High Bias)"
            elif (degree > optimal_degree and train_rmse < best_train
                  and validation_rmse > best_validation * 1.05):
                status = "Overfitting Signal (Higher Validation Error)"
                overfit_detected = True
            elif degree == optimal_degree:
                status = "Best Validation Degree"
            else:
                status = "No Clear Overfit Signal"

            diagnostics.append({
                "degree": degree,
                "train_rmse": round(train_rmse, 4),
                "validation_rmse": round(validation_rmse, 4),
                "test_rmse": round(test_rmses[idx], 4),
                "gap": round(gap, 4),
                "status": status
            })

        if overfit_detected:
            variance_note = "At least one higher degree reduces training error while worsening validation error, indicating an overfitting signal."
        else:
            variance_note = "This run does not show a strong post-optimum overfitting signal; increase noise or inspect a broader complexity range to explore variance."
        pedagogical_summary = (
            f"Degree 1 is the simplest (highest-bias) model. Validation error is lowest at degree "
            f"{optimal_degree} ({best_validation:.4f}); this degree is selected without consulting "
            f"the final test set. {variance_note} Final holdout test RMSE at the selected degree is "
            f"{test_rmses[best_idx]:.4f}."
        )

        sort_idx = np.argsort(x_raw)
        return {
            "degrees": degrees,
            "train_rmse": train_rmses,
            "validation_rmse": validation_rmses,
            "test_rmse": test_rmses,
            "optimal_degree": optimal_degree,
            "optimal_validation_rmse": round(best_validation, 4),
            "optimal_test_rmse": round(test_rmses[best_idx], 4),
            "overfit_signal_detected": overfit_detected,
            "degree_diagnostics": diagnostics,
            "plot_data": {
                "x_values": [float(round(v, 3)) for v in x_raw[sort_idx]],
                "y_true": [float(round(v, 3)) for v in y_true[sort_idx]],
                "y_noisy": [float(round(v, 3)) for v in y[sort_idx]],
                "curves": fitted_curves
            },
            "pedagogical_summary": pedagogical_summary
        }
