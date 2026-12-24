#!/usr/bin/env python3
"""
Supervised Learning Studio - Command Line Interface (CLI)
Interactive CLI for Regression, Classification, Split Validation, Leakage, and Model Interpretation.
Module 05: Supervised Learning — Regression & Classification
Author: Machine Learning B02 Production Series
"""

import argparse
import sys
import os

# Add local path to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from supervised_engine import (
    RegressionEngine,
    ClassificationEngine,
    SplitValidationEngine,
    InterpretationEngine
)


def print_banner():
    banner = """
================================================================================
   SUPERVISED LEARNING STUDIO: REGRESSION & CLASSIFICATION (CLI)
   Module 05: Supervised Learning — Regression, Classification & Interpretation
   Scikit-Learn Learning Engine | Port 8170
================================================================================
"""
    print(banner)


def run_regression_demo(algorithm="linear", alpha=1.0):
    print("\n" + "="*70)
    print(f" [1] REGRESSION LAB: Algorithm = {algorithm.upper()} (alpha={alpha})")
    print("="*70)
    engine = RegressionEngine()
    res = engine.train_model(algorithm=algorithm, alpha=alpha)
    m = res["metrics"]

    total_samples = res["train_samples"] + res["test_samples"]
    print(f"Dataset: Housing Regression ({total_samples} rows, {res['train_samples']} train, {res['test_samples']} test)")
    print(f"Target: House Price ($ thousands)")
    print("-" * 70)
    print(f"Metrics (Test Set):")
    print(f"  * R-squared (R²):           {m['r2_score']:.4f} ({m['r2_score']*100:.2f}% variance explained)")
    print(f"  * Adjusted R-squared:       {m['adjusted_r2']:.4f}")
    print(f"  * RMSE:                     ${m['rmse']:.2f}k")
    print(f"  * MAE:                      ${m['mae']:.2f}k")
    print(f"  * 5-Fold Cross-Val R²:      {m['cv_r2_mean']:.4f} (+/- {m['cv_r2_std']:.4f})")
    print(f"  * Intercept (β0):           {res['intercept']:.3f}")

    print("\nFeature Coefficients (Sorted by Standardized Magnitude |β*|):")
    print(f"  {'Feature':<18} | {'Raw β':<10} | {'Std β*':<10} | {'Interpretation':<30}")
    print("  " + "-" * 68)
    for c in res["coefficients"]:
        print(f"  {c['feature']:<18} | {c['raw_coefficient']:>8.3f}   | {c['standardized_beta']:>8.3f}   | {c['interpretation']}")

    print("\nResidual Diagnostics:")
    diag = res["residuals_diagnostics"]
    print(f"  * Mean Residual:            {diag['mean_residual']:.4f} (OLS unbiased expectation ~ 0)")
    print(f"  * Residual Std Dev:         {diag['std_residual']:.4f}")
    print(f"  * Durbin-Watson Stat:       {diag['durbin_watson']:.3f}")
    print(f"  * Residual Normality:       {diag['normality_check']}")
    print(f"  * DW Interpretation Note:  {diag['durbin_watson_caveat']}")


def run_classification_demo(penalty="l2", threshold=0.5):
    print("\n" + "="*70)
    print(f" [2] CLASSIFICATION LAB: Logistic Regression (Penalty={penalty}, Threshold τ={threshold})")
    print("="*70)
    engine = ClassificationEngine()
    res = engine.train_model(penalty=penalty, threshold=threshold)
    m = res["metrics"]
    cm = res["confusion_matrix"]

    print(f"Dataset: Loan Default Risk ({cm['total']} test samples, 7 features)")
    print(f"Target: Default Risk (0 = Solvent, 1 = Default Risk)")
    print("-" * 70)
    print(f"Metrics (Threshold τ = {threshold}):")
    print(f"  * Accuracy:                 {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    print(f"  * Precision:                {m['precision']:.4f}")
    print(f"  * Recall (Sensitivity):     {m['recall_sensitivity']:.4f}")
    print(f"  * Specificity:              {m['specificity']:.4f}")
    print(f"  * F1-Score:                 {m['f1_score']:.4f}")
    print(f"  * ROC-AUC Score:            {m['roc_auc']:.4f} (Discrimination capability)")

    print("\nConfusion Matrix:")
    print(f"                   Actual 0 (Solvent)     Actual 1 (Default)")
    print(f"  Predicted 0:     TN = {cm['tn']:<10}          FN = {cm['fn']:<10}")
    print(f"  Predicted 1:     FP = {cm['fp']:<10}          TP = {cm['tp']:<10}")

    print("\nOdds Ratios & Log-Odds Interpretation (OR = exp(β)):")
    print(f"  {'Feature':<22} | {'Log-Odds (β)':<12} | {'Odds Ratio':<12} | {'% Change':<10} | {'Interpretation'}")
    print("  " + "-" * 78)
    for o in res["odds_ratios"]:
        print(f"  {o['feature']:<22} | {o['coefficient_beta']:>10.3f}   | {o['odds_ratio']:>10.3f}   | {o['pct_change_in_odds']:>8.1f}% | {o['interpretation']}")


def run_split_demo():
    print("\n" + "="*70)
    print(" [3] SPLIT STRATEGIES: Random vs Stratified Split Analysis")
    print("="*70)
    engine = SplitValidationEngine()
    res = engine.compare_split_strategies()

    print(f"Total Dataset Samples: {res['total_samples']} | Population Positive Rate: {res['overall_positive_rate']*100:.2f}%")
    print(f"Class Counts: Class 0 = {res['overall_counts']['class_0']}, Class 1 = {res['overall_counts']['class_1']}")
    print("-" * 70)
    print("Random Split Results:")
    print(f"  * Train Positive Rate:      {res['random_split']['train_pos_rate']*100:.2f}%")
    print(f"  * Test Positive Rate:       {res['random_split']['test_pos_rate']*100:.2f}%")
    print(f"  * Test Distribution Shift:  {res['random_split']['distribution_shift_percent']:.2f}% shift from population")

    print("\nStratified Split Results:")
    print(f"  * Train Positive Rate:      {res['stratified_split']['train_pos_rate']*100:.2f}%")
    print(f"  * Test Positive Rate:       {res['stratified_split']['test_pos_rate']*100:.2f}%")
    print(f"  * Test Distribution Shift:  {res['stratified_split']['distribution_shift_percent']:.2f}% shift from population")
    print(f"\nPedagogical Insight:\n  {res['pedagogical_insight']}")


def run_leakage_demo():
    print("\n" + "="*70)
    print(" [4] DATA LEAKAGE LAB: Flawed Fit-Before-Split vs Proper Train-Only Scaling")
    print("="*70)
    engine = SplitValidationEngine()
    res = engine.simulate_data_leakage()

    leak = res["leaked_pipeline"]
    prop = res["proper_pipeline"]
    print(f"1. Flawed Pipeline (LEAKAGE):")
    print(f"   Status:   {leak['verdict']}")
    print(f"   Method:   {leak['description']}")
    print(f"   Test RMSE: ${leak['test_rmse']:.4f}k")

    print(f"\n2. Proper Pipeline (CLEAN):")
    print(f"   Status:   {prop['verdict']}")
    print(f"   Method:   {prop['description']}")
    print(f"   Test RMSE: ${prop['test_rmse']:.4f}k")

    impact = res["leakage_impact"]
    print(f"\nContamination Impact:")
    print(f"   * Largest mean shift in feature '{impact['max_mean_shift_feature']}'")
    print(f"   * RMSE Difference: {impact['rmse_absolute_difference']:.6f}k")
    print(f"   * Why scores can match: {impact['performance_note']}")
    print(f"   * Explanation: {impact['explanation']}")


def run_bias_variance_demo():
    print("\n" + "="*70)
    print(" [5] BIAS-VARIANCE COMPLEXITY SWEEP: Polynomial Regression (d = 1 to 8)")
    print("="*70)
    engine = SplitValidationEngine()
    res = engine.bias_variance_sweep(max_degree=8)

    print(f"{'Degree':<8} | {'Train':<10} | {'Validation':<12} | {'Final Test':<11} | {'Val-Train Gap':<14} | {'Status'}")
    print("-" * 96)
    for d in res["degree_diagnostics"]:
        print(f"d = {d['degree']:<4} | {d['train_rmse']:>8.4f} | {d['validation_rmse']:>10.4f} | {d['test_rmse']:>9.4f} | {d['gap']:>12.4f} | {d['status']}")

    print(f"\nOptimal Polynomial Degree (selected on validation set): {res['optimal_degree']}")
    print(f"Summary: {res['pedagogical_summary']}")


def run_interpretation_demo():
    print("\n" + "="*70)
    print(" [6] INTERPRETABILITY LAB: Multicollinearity (VIF) & Partial Dependence")
    print("="*70)
    engine = InterpretationEngine()
    res_vif = engine.compute_vif_and_correlations(domain="housing")

    print("Variance Inflation Factor (VIF) Analysis [Housing Data]:")
    print(f"  {'Feature':<18} | {'Auxiliary R²':<14} | {'VIF':<8} | {'Severity':<18} | {'Recommendation'}")
    print("  " + "-" * 78)
    for row in res_vif["vif_table"]:
        print(f"  {row['feature']:<18} | {row['r_squared_auxiliary']:>12.4f}   | {row['vif']:>6.2f} | {row['severity']:<18} | {row['recommendation']}")

    res_pdp = engine.compute_partial_dependence(domain="housing", feature_name="square_feet", grid_resolution=5)
    print(f"\nPartial Dependence Marginal Profile for '{res_pdp['feature_name']}':")
    for val, pred in zip(res_pdp["grid_values"], res_pdp["predictions"]):
        print(f"  * {res_pdp['feature_name']} = {val:>6.0f} sqft  ==> Predicted Price = ${pred:>6.2f}k")


def main():
    parser = argparse.ArgumentParser(description="Supervised Learning Studio CLI")
    parser.add_argument("--all", action="store_true", help="Run full comprehensive demo across all modules")
    parser.add_argument("--regression", action="store_true", help="Run Regression Lab")
    parser.add_argument("--classification", action="store_true", help="Run Classification Lab")
    parser.add_argument("--split", action="store_true", help="Run Split Strategies Lab")
    parser.add_argument("--leakage", action="store_true", help="Run Data Leakage Lab")
    parser.add_argument("--bias-variance", action="store_true", help="Run Bias-Variance Polynomial Sweep")
    parser.add_argument("--interpret", action="store_true", help="Run VIF & Partial Dependence Lab")
    parser.add_argument("--algorithm", type=str, default="linear", choices=["linear", "ridge", "lasso"], help="Regression algorithm")
    parser.add_argument("--alpha", type=float, default=1.0, help="Regularization strength alpha for Ridge/Lasso")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification decision threshold (0.1 to 0.9)")

    args = parser.parse_args()

    print_banner()

    if not any([args.all, args.regression, args.classification, args.split, args.leakage, args.bias_variance, args.interpret]):
        # Default to all if no specific flag passed
        args.all = True

    if args.all or args.regression:
        run_regression_demo(algorithm=args.algorithm, alpha=args.alpha)

    if args.all or args.classification:
        run_classification_demo(threshold=args.threshold)

    if args.all or args.split:
        run_split_demo()

    if args.all or args.leakage:
        run_leakage_demo()

    if args.all or args.bias_variance:
        run_bias_variance_demo()

    if args.all or args.interpret:
        run_interpretation_demo()

    print("\n" + "="*70)
    print(" [✓] SUPERVISED LEARNING STUDIO CLI RUN COMPLETED SUCCESSFULLY.")
    print(" To launch the live interactive Web Dashboard, run: ./run.sh")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
