/**
 * Supervised Learning Studio - Frontend Client Logic
 * Module 05: Supervised Learning — Regression & Classification
 * Port: 8170
 */

document.addEventListener("DOMContentLoaded", () => {
    // -------------------------------------------------------------
    // Global State & Chart References
    // -------------------------------------------------------------
    let chartResiduals = null;
    let chartROC = null;
    let chartPR = null;
    let chartBV = null;
    let chartPDP = null;

    const cssColor = name => getComputedStyle(document.documentElement)
        .getPropertyValue(name).trim();
    const chartColors = {
        indigo: cssColor("--chart-indigo"),
        indigoFill: cssColor("--chart-indigo-fill"),
        violet: cssColor("--chart-violet"),
        violetFill: cssColor("--chart-violet-fill"),
        amber: cssColor("--chart-amber"),
        amberFill: cssColor("--chart-amber-fill"),
        rose: cssColor("--chart-rose"),
        roseFill: cssColor("--chart-rose-fill"),
        text: cssColor("--chart-text"),
        grid: cssColor("--chart-grid"),
        muted: cssColor("--text-muted")
    };

    // -------------------------------------------------------------
    // Tab Navigation
    // -------------------------------------------------------------
    const tabButtons = document.querySelectorAll(".tab-btn");
    const tabPanes = document.querySelectorAll(".tab-pane");

    tabButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            tabButtons.forEach(b => b.classList.remove("active"));
            tabPanes.forEach(p => p.classList.remove("active"));

            btn.classList.add("active");
            const targetId = btn.getAttribute("data-tab");
            const targetPane = document.getElementById(targetId);
            if (targetPane) {
                targetPane.classList.add("active");
            }
        });
    });

    // -------------------------------------------------------------
    // Toggle Alpha input for Ridge/Lasso
    // -------------------------------------------------------------
    const regAlgoSelect = document.getElementById("reg-algo");
    const regAlphaGroup = document.getElementById("reg-alpha-group");
    regAlgoSelect.addEventListener("change", () => {
        if (regAlgoSelect.value === "linear") {
            regAlphaGroup.style.display = "none";
        } else {
            regAlphaGroup.style.display = "block";
        }
    });

    // -------------------------------------------------------------
    // [1] REGRESSION LAB
    // -------------------------------------------------------------
    const btnTrainReg = document.getElementById("btn-train-regression");

    async function trainRegression() {
        btnTrainReg.disabled = true;
        btnTrainReg.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Training...`;

        try {
            const payload = {
                algorithm: document.getElementById("reg-algo").value,
                alpha: parseFloat(document.getElementById("reg-alpha").value || 1.0),
                test_size: parseFloat(document.getElementById("reg-test-size").value)
            };

            const res = await fetch("/api/regression/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await res.json();

            // Populate Metrics
            const m = data.metrics;
            document.getElementById("reg-r2").textContent = m.r2_score.toFixed(4);
            document.getElementById("reg-r2-sub").textContent = `${(m.r2_score * 100).toFixed(1)}% Variance Explained`;
            document.getElementById("reg-adj-r2").textContent = m.adjusted_r2.toFixed(4);
            document.getElementById("reg-rmse").textContent = `$${m.rmse.toFixed(2)}k`;
            document.getElementById("reg-mae").textContent = `$${m.mae.toFixed(2)}k`;
            document.getElementById("reg-cv").textContent = `${m.cv_r2_mean.toFixed(3)} (±${m.cv_r2_std.toFixed(3)})`;
            document.getElementById("reg-dw").textContent = data.residuals_diagnostics.durbin_watson.toFixed(2);

            // Populate Coefficients Table
            const tbody = document.querySelector("#reg-coef-table tbody");
            tbody.innerHTML = "";
            data.coefficients.forEach(c => {
                const tr = document.createElement("tr");
                const directionClass = c.raw_coefficient > 0
                    ? "result-direction--positive"
                    : "result-direction--negative";
                const dirBadge = c.raw_coefficient > 0
                    ? `<span class="${directionClass}"><i class="fa-solid fa-arrow-trend-up"></i> Positive</span>`
                    : `<span class="${directionClass}"><i class="fa-solid fa-arrow-trend-down"></i> Negative</span>`;

                tr.innerHTML = `
                    <td><strong>${c.feature}</strong></td>
                    <td class="result-mono">${c.raw_coefficient > 0 ? '+' : ''}${c.raw_coefficient.toFixed(3)}</td>
                    <td class="result-beta">${c.standardized_beta > 0 ? '+' : ''}${c.standardized_beta.toFixed(3)}</td>
                    <td>${dirBadge}</td>
                    <td class="result-copy--description">${c.interpretation}</td>
                `;
                tbody.appendChild(tr);
            });

            // Update Residuals Chart
            renderResidualsChart(data.residual_sample);

        } catch (err) {
            console.error("Regression training error:", err);
            alert("Error training regression model.");
        } finally {
            btnTrainReg.disabled = false;
            btnTrainReg.innerHTML = `<i class="fa-solid fa-bolt"></i> Train Regression Model`;
        }
    }

    function renderResidualsChart(samplePoints) {
        const ctx = document.getElementById("chart-residuals").getContext("2d");
        const actuals = samplePoints.map(p => p.actual);
        const predicteds = samplePoints.map(p => p.predicted);

        const minVal = Math.min(...actuals, ...predicteds) * 0.9;
        const maxVal = Math.max(...actuals, ...predicteds) * 1.05;

        if (chartResiduals) chartResiduals.destroy();

        chartResiduals = new Chart(ctx, {
            type: "scatter",
            data: {
                datasets: [
                    {
                        label: "Predictions vs Actuals",
                        data: samplePoints.map(p => ({ x: p.actual, y: p.predicted })),
                        backgroundColor: chartColors.indigoFill,
                        borderColor: chartColors.indigo,
                        pointRadius: 5
                    },
                    {
                        label: "Ideal 45° Fit Line (y = x)",
                        data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
                        type: "line",
                        borderColor: chartColors.rose,
                        borderDash: [5, 5],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: chartColors.text } }
                },
                scales: {
                    x: {
                        title: { display: true, text: "Actual Price ($ thousands)", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    },
                    y: {
                        title: { display: true, text: "Predicted Price ($ thousands)", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    }
                }
            }
        });
    }

    btnTrainReg.addEventListener("click", trainRegression);

    // -------------------------------------------------------------
    // [2] CLASSIFICATION LAB
    // -------------------------------------------------------------
    const btnTrainClf = document.getElementById("btn-train-clf");
    const thresholdSlider = document.getElementById("clf-threshold-slider");
    const thresholdBadge = document.getElementById("threshold-val-badge");

    async function trainClassification() {
        btnTrainClf.disabled = true;
        btnTrainClf.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Training...`;

        try {
            const payload = {
                penalty: document.getElementById("clf-penalty").value,
                c_param: parseFloat(document.getElementById("clf-c").value || 1.0),
                threshold: parseFloat(thresholdSlider.value),
                test_size: 0.2,
                stratify: document.getElementById("clf-stratify").value === "true"
            };

            const res = await fetch("/api/classification/train", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            updateClassificationUI(data);

            // Render ROC & PR curves
            renderROCCurve(data.roc_curve, data.metrics.roc_auc);
            renderPRCurve(data.pr_curve);

        } catch (err) {
            console.error("Classification error:", err);
            alert("Error training classification model.");
        } finally {
            btnTrainClf.disabled = false;
            btnTrainClf.innerHTML = `<i class="fa-solid fa-play"></i> Train Logistic Regression`;
        }
    }

    async function updateThresholdOnly(tau) {
        thresholdBadge.textContent = Number(tau).toFixed(2);
        try {
            const res = await fetch("/api/classification/threshold", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ threshold: parseFloat(tau) })
            });
            const data = await res.json();
            updateClassificationUI(data);
        } catch (err) {
            console.error("Threshold update error:", err);
        }
    }

    function updateClassificationUI(data) {
        const m = data.metrics;
        const cm = data.confusion_matrix;

        // Metrics
        document.getElementById("clf-acc").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
        document.getElementById("clf-prec").textContent = (m.precision * 100).toFixed(1) + "%";
        document.getElementById("clf-rec").textContent = (m.recall_sensitivity * 100).toFixed(1) + "%";
        document.getElementById("clf-spec").textContent = (m.specificity * 100).toFixed(1) + "%";
        document.getElementById("clf-f1").textContent = m.f1_score.toFixed(3);
        document.getElementById("clf-roc-auc").textContent = m.roc_auc.toFixed(4);

        // Confusion Matrix
        document.getElementById("cm-tn").textContent = cm.tn;
        document.getElementById("cm-fp").textContent = cm.fp;
        document.getElementById("cm-fn").textContent = cm.fn;
        document.getElementById("cm-tp").textContent = cm.tp;

        // Odds Ratios Table
        const tbody = document.querySelector("#clf-or-table tbody");
        tbody.innerHTML = "";
        data.odds_ratios.forEach(o => {
            const tr = document.createElement("tr");
            const oddsRatioClass = o.odds_ratio > 1.0
                ? "result-odds-ratio--higher"
                : "result-odds-ratio--lower";
            tr.innerHTML = `
                <td><strong>${o.feature}</strong></td>
                <td class="result-mono">${o.coefficient_beta > 0 ? '+' : ''}${o.coefficient_beta.toFixed(3)}</td>
                <td class="result-mono ${oddsRatioClass}">${o.odds_ratio.toFixed(3)}</td>
                <td class="result-mono">${o.pct_change_in_odds > 0 ? '+' : ''}${o.pct_change_in_odds.toFixed(1)}%</td>
                <td class="result-copy--description">${o.interpretation}</td>
            `;
            tbody.appendChild(tr);
        });
    }

    function renderROCCurve(points, auc) {
        const ctx = document.getElementById("chart-roc").getContext("2d");
        if (chartROC) chartROC.destroy();

        chartROC = new Chart(ctx, {
            type: "line",
            data: {
                datasets: [
                    {
                        label: `ROC Curve (AUC = ${auc.toFixed(4)})`,
                        data: points.map(p => ({ x: p.fpr, y: p.tpr })),
                        borderColor: chartColors.indigo,
                        backgroundColor: chartColors.indigoFill,
                        borderWidth: 2.5,
                        fill: true,
                        tension: 0.1
                    },
                    {
                        label: "Random Guess (AUC = 0.50)",
                        data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                        borderColor: chartColors.muted,
                        borderDash: [5, 5],
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: chartColors.text } } },
                scales: {
                    x: {
                        type: "linear", min: 0, max: 1,
                        title: { display: true, text: "False Positive Rate (1 - Specificity)", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    },
                    y: {
                        type: "linear", min: 0, max: 1.05,
                        title: { display: true, text: "True Positive Rate (Recall)", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    }
                }
            }
        });
    }

    function renderPRCurve(points) {
        const ctx = document.getElementById("chart-pr").getContext("2d");
        if (chartPR) chartPR.destroy();

        chartPR = new Chart(ctx, {
            type: "line",
            data: {
                datasets: [
                    {
                        label: "Precision-Recall Tradeoff",
                        data: points.map(p => ({ x: p.recall, y: p.precision })),
                        borderColor: chartColors.violet,
                        backgroundColor: chartColors.violetFill,
                        borderWidth: 2.5,
                        fill: true,
                        tension: 0.1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: chartColors.text } } },
                scales: {
                    x: {
                        type: "linear", min: 0, max: 1,
                        title: { display: true, text: "Recall", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    },
                    y: {
                        type: "linear", min: 0, max: 1.05,
                        title: { display: true, text: "Precision", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    }
                }
            }
        });
    }

    btnTrainClf.addEventListener("click", trainClassification);
    thresholdSlider.addEventListener("input", (e) => {
        updateThresholdOnly(e.target.value);
    });

    // -------------------------------------------------------------
    // [3] SPLIT & LEAKAGE LAB
    // -------------------------------------------------------------
    const btnRunSplit = document.getElementById("btn-run-split");
    const btnRunLeakage = document.getElementById("btn-run-leakage");
    const btnRunBV = document.getElementById("btn-run-bv");

    async function runSplitComparison() {
        const testRatio = parseFloat(document.getElementById("split-test-ratio").value);
        const res = await fetch("/api/split/compare", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ test_size: testRatio })
        });
        const d = await res.json();

        const container = document.getElementById("split-comparison-results");
        container.innerHTML = `
            <div class="result-panel">
                <div class="result-summary">
                    <span><strong>Population Default Rate:</strong> ${(d.overall_positive_rate * 100).toFixed(1)}%</span>
                    <span class="result-copy">${d.total_samples} Total Samples</span>
                </div>
                <div class="result-grid">
                    <div class="result-card result-card--warning">
                        <h4 class="result-card__title result-status--danger"><i class="fa-solid fa-dice"></i> Random Split</h4>
                        <p class="result-card__copy">Train Rate: <strong>${(d.random_split.train_pos_rate * 100).toFixed(1)}%</strong></p>
                        <p class="result-card__copy">Test Rate: <strong>${(d.random_split.test_pos_rate * 100).toFixed(1)}%</strong></p>
                        <p class="result-card__copy result-copy--small result-status--danger">Shift: ${d.random_split.distribution_shift_percent}%</p>
                    </div>
                    <div class="result-card result-card--success">
                        <h4 class="result-card__title result-status--success"><i class="fa-solid fa-layer-group"></i> Stratified Split</h4>
                        <p class="result-card__copy">Train Rate: <strong>${(d.stratified_split.train_pos_rate * 100).toFixed(1)}%</strong></p>
                        <p class="result-card__copy">Test Rate: <strong>${(d.stratified_split.test_pos_rate * 100).toFixed(1)}%</strong></p>
                        <p class="result-card__copy result-copy--small result-status--success">Shift: ${d.stratified_split.distribution_shift_percent}% (Preserved!)</p>
                    </div>
                </div>
            </div>
        `;
    }

    async function runLeakageSimulation() {
        const testRatio = parseFloat(document.getElementById("split-test-ratio").value);
        const res = await fetch("/api/split/leakage", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ test_size: testRatio })
        });
        const d = await res.json();

        const container = document.getElementById("leakage-results");
        container.innerHTML = `
            <div class="result-panel result-panel--leakage">
                <div class="result-grid result-grid--compact">
                    <div class="result-card result-card--warning">
                        <h4 class="result-card__title result-status--danger"><i class="fa-solid fa-xmark"></i> ${d.leaked_pipeline.verdict}</h4>
                        <p class="result-card__copy result-card__copy--small result-copy">Scaler fitted with train + test features</p>
                        <p class="result-card__metric">RMSE: $${d.leaked_pipeline.test_rmse.toFixed(2)}k</p>
                    </div>
                    <div class="result-card result-card--success">
                        <h4 class="result-card__title result-status--success"><i class="fa-solid fa-check"></i> ${d.proper_pipeline.verdict}</h4>
                        <p class="result-card__copy result-card__copy--small result-copy">Scaler fitted only on X_train</p>
                        <p class="result-card__metric">RMSE: $${d.proper_pipeline.test_rmse.toFixed(2)}k</p>
                    </div>
                </div>
                <p class="result-copy">
                    <strong>Leakage evidence:</strong> The largest scaler-mean shift is in <code>${d.leakage_impact.max_mean_shift_feature}</code>.
                    ${d.leakage_impact.explanation}<br><br>
                    <strong>Why RMSE can match:</strong> ${d.leakage_impact.performance_note}
                </p>
            </div>
        `;
    }

    async function runBiasVarianceSweep() {
        btnRunBV.disabled = true;
        btnRunBV.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Sweeping...`;

        try {
            const maxDeg = parseInt(document.getElementById("bv-max-degree").value);
            const noise = parseFloat(document.getElementById("bv-noise").value);

            const res = await fetch("/api/split/bias-variance", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ max_degree: maxDeg, noise_level: noise })
            });
            const d = await res.json();

            // Populate Table
            const tbody = document.querySelector("#table-bv tbody");
            tbody.innerHTML = "";
            d.degree_diagnostics.forEach(item => {
                const tr = document.createElement("tr");
                const isOptimal = item.degree === d.optimal_degree;
                const statusClass = isOptimal
                    ? "result-status--success"
                    : (item.degree === 1
                        ? "result-status--warning"
                        : (item.status.includes("Overfitting")
                            ? "result-status--danger"
                            : "result-status--neutral"));

                tr.innerHTML = `
                    <td class="result-mono ${isOptimal ? 'result-degree--selected' : ''}">d = ${item.degree} ${isOptimal ? '★' : ''}</td>
                    <td class="result-mono">${item.train_rmse.toFixed(3)}</td>
                    <td class="result-mono ${isOptimal ? 'result-value--selected' : ''}">${item.validation_rmse.toFixed(3)}</td>
                    <td class="result-mono">${item.test_rmse.toFixed(3)}</td>
                    <td class="result-mono">${item.gap.toFixed(3)}</td>
                    <td><span class="result-status ${statusClass}">${item.status}</span></td>
                `;
                tbody.appendChild(tr);
            });

            // Render Chart and the run-specific interpretation.
            renderBiasVarianceChart(d);
            const summary = document.getElementById("bv-summary");
            if (summary) summary.textContent = d.pedagogical_summary;

        } catch (err) {
            console.error("Bias-variance error:", err);
        } finally {
            btnRunBV.disabled = false;
            btnRunBV.innerHTML = `<i class="fa-solid fa-calculator"></i> Run Sweep`;
        }
    }

    function renderBiasVarianceChart(d) {
        const ctx = document.getElementById("chart-bias-variance").getContext("2d");
        if (chartBV) chartBV.destroy();

        chartBV = new Chart(ctx, {
            type: "line",
            data: {
                labels: d.degrees.map(deg => `d=${deg}`),
                datasets: [
                    {
                        label: "Train RMSE (Model Bias)",
                        data: d.train_rmse,
                        borderColor: chartColors.indigo,
                        backgroundColor: chartColors.indigoFill,
                        borderWidth: 2,
                        tension: 0.2
                    },
                    {
                        label: "Validation RMSE (degree selection)",
                        data: d.validation_rmse,
                        borderColor: chartColors.amber,
                        backgroundColor: chartColors.amberFill,
                        borderWidth: 2.5,
                        tension: 0.2
                    },
                    {
                        label: "Final Test RMSE (holdout)",
                        data: d.test_rmse,
                        borderColor: chartColors.rose,
                        backgroundColor: chartColors.roseFill,
                        borderWidth: 2.5,
                        tension: 0.2
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: chartColors.text } } },
                scales: {
                    x: {
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    },
                    y: {
                        title: { display: true, text: "RMSE Error", color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    }
                }
            }
        });
    }

    btnRunSplit.addEventListener("click", runSplitComparison);
    btnRunLeakage.addEventListener("click", runLeakageSimulation);
    btnRunBV.addEventListener("click", runBiasVarianceSweep);

    // -------------------------------------------------------------
    // [4] WHAT-IF SANDBOX
    // -------------------------------------------------------------
    // House Sliders
    const inSqft = document.getElementById("input-sqft");
    const inBed = document.getElementById("input-bed");
    const inBath = document.getElementById("input-bath");
    const inDist = document.getElementById("input-dist");
    const inSchool = document.getElementById("input-school");
    const inAge = document.getElementById("input-age");

    [inSqft, inBed, inBath, inDist, inSchool, inAge].forEach(slider => {
        slider.addEventListener("input", triggerHousePrediction);
    });

    async function triggerHousePrediction() {
        document.getElementById("val-sqft").textContent = inSqft.value;
        document.getElementById("val-bed").textContent = inBed.value;
        document.getElementById("val-bath").textContent = inBath.value;
        document.getElementById("val-dist").textContent = inDist.value;
        document.getElementById("val-school").textContent = inSchool.value;
        document.getElementById("val-age").textContent = inAge.value;

        const payload = {
            square_feet: parseFloat(inSqft.value),
            bedrooms: parseFloat(inBed.value),
            bathrooms: parseFloat(inBath.value),
            distance_miles: parseFloat(inDist.value),
            school_rating: parseFloat(inSchool.value),
            age_years: parseFloat(inAge.value)
        };

        try {
            const res = await fetch("/api/regression/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const d = await res.json();
            document.getElementById("pred-house-price").textContent = `$${d.predicted_price_dollars.toLocaleString()}`;
            document.getElementById("pred-house-range").textContent = `Approx. 95% Prediction Interval: $${d.prediction_interval_thousands[0]}k - $${d.prediction_interval_thousands[1]}k`;
        } catch (err) {
            console.error("House prediction error:", err);
        }
    }

    // Loan Sliders
    const inLoanAge = document.getElementById("input-loan-age");
    const inIncome = document.getElementById("input-income");
    const inCredit = document.getElementById("input-credit");
    const inDti = document.getElementById("input-dti");
    const inEmp = document.getElementById("input-emp");
    const inLoanAmt = document.getElementById("input-loan-amt");
    const inDefaults = document.getElementById("input-defaults");

    [inLoanAge, inIncome, inCredit, inDti, inEmp, inLoanAmt, inDefaults].forEach(slider => {
        slider.addEventListener("input", triggerLoanPrediction);
    });

    async function triggerLoanPrediction() {
        document.getElementById("val-loan-age").textContent = inLoanAge.value;
        document.getElementById("val-income").textContent = inIncome.value;
        document.getElementById("val-credit").textContent = inCredit.value;
        document.getElementById("val-dti").textContent = inDti.value;
        document.getElementById("val-emp").textContent = inEmp.value;
        document.getElementById("val-loan-amt").textContent = inLoanAmt.value;
        document.getElementById("val-defaults").textContent = inDefaults.value;

        const payload = {
            age: parseFloat(inLoanAge.value),
            income_thousands: parseFloat(inIncome.value),
            credit_score: parseFloat(inCredit.value),
            debt_to_income: parseFloat(inDti.value),
            employment_years: parseFloat(inEmp.value),
            loan_amount_thousands: parseFloat(inLoanAmt.value),
            prior_defaults: parseFloat(inDefaults.value),
            threshold: parseFloat(thresholdSlider.value || 0.5)
        };

        try {
            const res = await fetch("/api/classification/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const d = await res.json();

            document.getElementById("pred-risk-prob").textContent = `${(d.predicted_probability * 100).toFixed(1)}%`;
            const badge = document.getElementById("pred-risk-tier");
            badge.className = "risk-badge " + (d.risk_tier === "CRITICAL_RISK" ? "risk-critical" : (d.risk_tier === "ELEVATED_RISK" ? "risk-elevated" : "risk-low"));
            badge.textContent = d.risk_tier.replace("_", " ");

            // Waterfall List
            const listContainer = document.getElementById("risk-waterfall-list");
            listContainer.innerHTML = "";
            d.feature_contributions.forEach(wf => {
                const item = document.createElement("div");
                item.className = "waterfall-item";
                const isPos = wf.log_odds_effect > 0;
                item.innerHTML = `
                    <span>${wf.feature}</span>
                    <span class="${isPos ? 'wf-val-pos' : 'wf-val-neg'}">
                        ${isPos ? '+' : ''}${wf.log_odds_effect.toFixed(2)} (${wf.direction})
                    </span>
                `;
                listContainer.appendChild(item);
            });
        } catch (err) {
            console.error("Loan prediction error:", err);
        }
    }

    // -------------------------------------------------------------
    // [5] INTERPRETATION & VIF LAB
    // -------------------------------------------------------------
    const btnRunVIF = document.getElementById("btn-run-vif");
    const btnRunPDP = document.getElementById("btn-run-pdp");

    async function runVIFComputation() {
        const domain = document.getElementById("vif-domain").value;
        const res = await fetch("/api/interpret/vif", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ domain: domain })
        });
        const d = await res.json();

        const tbody = document.querySelector("#table-vif tbody");
        tbody.innerHTML = "";
        d.vif_table.forEach(row => {
            const tr = document.createElement("tr");
            const sevClass = row.vif < 5.0 ? "status-low" : (row.vif < 10.0 ? "status-mod" : "status-high");

            tr.innerHTML = `
                <td><strong>${row.feature}</strong></td>
                <td style="font-family: var(--font-mono);">${row.r_squared_auxiliary.toFixed(4)}</td>
                <td style="font-family: var(--font-mono); font-weight:700;"><span class="${sevClass}">${row.vif.toFixed(2)}</span></td>
                <td><span class="${sevClass}">${row.severity}</span></td>
                <td class="result-copy--description">${row.recommendation}</td>
            `;
            tbody.appendChild(tr);
        });
    }

    async function runPDPPlot() {
        const domain = document.getElementById("pdp-domain").value;
        const feat = document.getElementById("pdp-feature").value;

        const res = await fetch("/api/interpret/pdp", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ domain: domain, feature_name: feat, grid_resolution: 25 })
        });
        const d = await res.json();

        const ctx = document.getElementById("chart-pdp").getContext("2d");
        if (chartPDP) chartPDP.destroy();

        chartPDP = new Chart(ctx, {
            type: "line",
            data: {
                labels: d.grid_values,
                datasets: [
                    {
                        label: `${d.target_name} as function of ${feat}`,
                        data: d.predictions,
                        borderColor: chartColors.indigo,
                        backgroundColor: chartColors.indigoFill,
                        borderWidth: 2.5,
                        fill: true,
                        tension: 0.1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: chartColors.text } } },
                scales: {
                    x: {
                        title: { display: true, text: `${feat} (Holding other features at median)`, color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    },
                    y: {
                        title: { display: true, text: d.target_name, color: chartColors.text },
                        grid: { color: chartColors.grid },
                        ticks: { color: chartColors.muted }
                    }
                }
            }
        });

        document.getElementById("pdp-insight-box").innerHTML = `
            <h4><i class="fa-solid fa-lightbulb"></i> Marginal Effect Insight</h4>
            <p class="result-copy">${d.insight}</p>
        `;
    }

    // Dynamic feature dropdown based on PDP domain
    document.getElementById("pdp-domain").addEventListener("change", (e) => {
        const featSelect = document.getElementById("pdp-feature");
        featSelect.innerHTML = "";
        if (e.target.value === "housing") {
            const feats = ["square_feet", "bedrooms", "bathrooms", "distance_miles", "school_rating", "age_years"];
            feats.forEach(f => {
                const opt = document.createElement("option");
                opt.value = f;
                opt.textContent = f;
                featSelect.appendChild(opt);
            });
        } else {
            const feats = ["credit_score", "debt_to_income", "income_thousands", "age", "employment_years", "loan_amount_thousands", "prior_defaults"];
            feats.forEach(f => {
                const opt = document.createElement("option");
                opt.value = f;
                opt.textContent = f;
                featSelect.appendChild(opt);
            });
        }
        runPDPPlot();
    });

    btnRunVIF.addEventListener("click", runVIFComputation);
    btnRunPDP.addEventListener("click", runPDPPlot);

    // -------------------------------------------------------------
    // Initial Boot Calls
    // -------------------------------------------------------------
    trainRegression();
    trainClassification();
    runSplitComparison();
    runLeakageSimulation();
    runBiasVarianceSweep();
    runVIFComputation();
    runPDPPlot();
    triggerHousePrediction();
    triggerLoanPrediction();
});
