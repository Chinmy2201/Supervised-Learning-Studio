"""Smoke and contract tests for the Supervised Learning Studio."""

import unittest
from fastapi.testclient import TestClient

from app import app
from supervised_engine import (
    RegressionEngine,
    ClassificationEngine,
    SplitValidationEngine,
    InterpretationEngine,
)


class EngineSmokeTests(unittest.TestCase):
    def test_regression_algorithms_and_prediction(self):
        engine = RegressionEngine()
        features = {
            "square_feet": 2200,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "distance_miles": 5,
            "school_rating": 8,
            "age_years": 10,
        }
        for algorithm, alpha in (("linear", 1.0), ("ridge", 2.5), ("lasso", 0.1)):
            result = engine.train_model(algorithm=algorithm, alpha=alpha)
            self.assertGreater(result["metrics"]["r2_score"], 0.5)
            self.assertEqual(len(result["coefficients"]), 6)
            self.assertIn("normality_check", result["residuals_diagnostics"])
            prediction = engine.predict_sample(features)
            self.assertGreater(prediction["predicted_price_dollars"], 0)
            lower, upper = prediction["prediction_interval_thousands"]
            self.assertLess(lower, prediction["predicted_price_thousands"])
            self.assertGreater(upper, prediction["predicted_price_thousands"])

    def test_classification_penalties_threshold_and_prediction(self):
        engine = ClassificationEngine()
        features = {
            "age": 35,
            "income_thousands": 75,
            "credit_score": 680,
            "debt_to_income": 0.35,
            "employment_years": 6,
            "loan_amount_thousands": 25,
            "prior_defaults": 0,
        }
        for penalty in ("l1", "l2"):
            result = engine.train_model(penalty=penalty, threshold=0.5)
            self.assertGreaterEqual(result["metrics"]["roc_auc"], 0.5)
            self.assertEqual(result["confusion_matrix"]["total"], 100)
            tuned = engine.evaluate_at_threshold(0.35)
            self.assertEqual(tuned["threshold"], 0.35)
            prediction = engine.predict_sample(features, threshold=0.5)
            self.assertGreaterEqual(prediction["default_probability"], 0)
            self.assertLessEqual(prediction["default_probability"], 1)

    def test_split_leakage_and_bias_variance(self):
        engine = SplitValidationEngine()
        split = engine.compare_split_strategies()
        self.assertEqual(split["total_samples"], 500)
        self.assertLessEqual(
            split["stratified_split"]["distribution_shift_percent"],
            split["random_split"]["distribution_shift_percent"] + 2.0,
        )

        leakage = engine.simulate_data_leakage()
        self.assertEqual(leakage["leaked_pipeline"]["verdict"], "LEAKAGE: TEST STATISTICS USED")
        self.assertEqual(leakage["proper_pipeline"]["verdict"], "CLEAN: TRAIN-ONLY PREPROCESSING")
        self.assertGreater(max(leakage["leakage_impact"]["standardized_mean_shift"]), 0)

        sweep = engine.bias_variance_sweep(max_degree=8, noise_level=0.8)
        self.assertEqual(len(sweep["degree_diagnostics"]), 8)
        self.assertIn(sweep["optimal_degree"], range(1, 9))
        self.assertEqual(len(sweep["validation_rmse"]), 8)
        self.assertEqual(len(sweep["test_rmse"]), 8)

    def test_interpretation_engines(self):
        engine = InterpretationEngine()
        for domain in ("housing", "loan"):
            vif = engine.compute_vif_and_correlations(domain=domain)
            self.assertGreater(len(vif["vif_table"]), 0)
        pdp = engine.compute_partial_dependence(
            domain="housing", feature_name="square_feet", grid_resolution=12
        )
        self.assertEqual(len(pdp["grid_values"]), 12)
        self.assertEqual(len(pdp["predictions"]), 12)


class ApiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_pages_and_overview(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/healthz").json()["status"], "healthy")
        overview = self.client.get("/api/overview").json()
        self.assertEqual(overview["datasets"]["housing_regression"]["records"], 500)
        self.assertEqual(overview["datasets"]["loan_classification"]["records"], 500)

    def test_invalid_enum_inputs_return_validation_errors(self):
        invalid_regression = self.client.post(
            "/api/regression/train", json={"algorithm": "not-a-model"}
        )
        self.assertEqual(invalid_regression.status_code, 422)

        invalid_classification = self.client.post(
            "/api/classification/train", json={"penalty": "elasticnet-ish"}
        )
        self.assertEqual(invalid_classification.status_code, 422)

        invalid_domain = self.client.post(
            "/api/interpret/vif", json={"domain": "unknown"}
        )
        self.assertEqual(invalid_domain.status_code, 422)

    def test_all_api_labs(self):
        for algorithm in ("linear", "ridge", "lasso"):
            response = self.client.post(
                "/api/regression/train",
                json={"algorithm": algorithm, "alpha": 1.0, "test_size": 0.2},
            )
            self.assertEqual(response.status_code, 200, response.text)

        house_prediction = self.client.post(
            "/api/regression/predict",
            json={
                "square_feet": 2200,
                "bedrooms": 3,
                "bathrooms": 2.5,
                "distance_miles": 5,
                "school_rating": 8,
                "age_years": 10,
            },
        )
        self.assertEqual(house_prediction.status_code, 200, house_prediction.text)
        self.assertIn("prediction_interval_thousands", house_prediction.json())

        for penalty in ("l1", "l2"):
            response = self.client.post(
                "/api/classification/train",
                json={"penalty": penalty, "c_param": 1, "threshold": 0.5,
                      "test_size": 0.2, "stratify": True},
            )
            self.assertEqual(response.status_code, 200, response.text)

        threshold = self.client.post("/api/classification/threshold", json={"threshold": 0.35})
        self.assertEqual(threshold.status_code, 200, threshold.text)
        loan_prediction = self.client.post(
            "/api/classification/predict",
            json={"age": 35, "income_thousands": 75, "credit_score": 680,
                  "debt_to_income": 0.35, "employment_years": 6,
                  "loan_amount_thousands": 25, "prior_defaults": 0, "threshold": 0.5},
        )
        self.assertEqual(loan_prediction.status_code, 200, loan_prediction.text)

        requests = [
            ("/api/split/compare", {"test_size": 0.25}),
            ("/api/split/leakage", {"test_size": 0.3}),
            ("/api/split/bias-variance", {"max_degree": 8, "noise_level": 0.8}),
            ("/api/interpret/vif", {"domain": "housing"}),
            ("/api/interpret/vif", {"domain": "loan"}),
            ("/api/interpret/pdp", {"domain": "housing", "feature_name": "square_feet", "grid_resolution": 15}),
            ("/api/interpret/pdp", {"domain": "loan", "feature_name": "credit_score", "grid_resolution": 15}),
        ]
        for endpoint, payload in requests:
            response = self.client.post(endpoint, json=payload)
            self.assertEqual(response.status_code, 200, f"{endpoint}: {response.text}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
