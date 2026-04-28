"""
model.py - Random Forest training, tuning, evaluation, SHAP explainability.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, learning_curve
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_data, data_quality_report, plot_eda, engineer_features, prepare_and_split

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
SEED = 42


def metrics(y_true, y_pred, log_t=True):
    if log_t:
        y_true, y_pred = np.expm1(y_true), np.expm1(y_pred)
    return {
        "R2":          r2_score(y_true, y_pred),
        "RMSE($100k)": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE($100k)":  mean_absolute_error(y_true, y_pred),
        "MAPE(%)":     np.mean(np.abs((y_true-y_pred)/np.where(y_true==0,1,y_true)))*100,
    }


def train_baseline(X_train, y_train):
    rf = RandomForestRegressor(n_estimators=100, random_state=SEED,
                               n_jobs=-1, oob_score=True)
    rf.fit(X_train, y_train)
    print(f"Baseline OOB R2: {rf.oob_score_:.4f}")
    return rf


def plot_oob_error(X_train, y_train):
    """OOB error vs n_estimators - unique to Random Forest."""
    ns = [10, 20, 30, 50, 75, 100, 150, 200]
    scores = []
    for n in ns:
        m = RandomForestRegressor(n_estimators=n, oob_score=True,
                                  random_state=SEED, n_jobs=-1)
        m.fit(X_train, y_train)
        scores.append(m.oob_score_)
        print(f"  n={n:>3} -> OOB R2={m.oob_score_:.4f}")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ns, scores, "o-", color="#6AB5E0", lw=2, markersize=7)
    best_n = ns[int(np.argmax(scores))]
    ax.axvline(best_n, ls="--", color="gray", alpha=0.6, label=f"Best n={best_n}")
    ax.set(xlabel="n_estimators", ylabel="OOB R2",
           title="OOB Error vs Number of Trees\n(unique to Random Forest - shows stability plateau)")
    ax.legend(); ax.grid(axis="y", alpha=0.3); plt.tight_layout()
    p = os.path.join(ASSETS, "oob_error_curve.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")


def tune_model(X_train, y_train):
    """RandomizedSearchCV over 50 parameter combinations."""
    param_dist = {
        "n_estimators":      [100, 200, 300, 400, 500],
        "max_depth":         [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2", 0.5],
        "bootstrap":         [True, False],
    }
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        param_dist, n_iter=50, cv=5, scoring="r2",
        verbose=1, random_state=SEED, refit=True, n_jobs=-1)
    search.fit(X_train, y_train)
    print("\nBest params:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Best CV R2: {search.best_score_:.4f}")
    return search


def plot_learning_curve(model, X_train, y_train):
    sizes, tr_s, val_s = learning_curve(
        model, X_train, y_train, cv=5, scoring="r2",
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, tr_s.mean(1), "o-", color="#E07B6A", label="Training R2")
    ax.fill_between(sizes, tr_s.mean(1)-tr_s.std(1), tr_s.mean(1)+tr_s.std(1),
                    alpha=0.12, color="#E07B6A")
    ax.plot(sizes, val_s.mean(1), "o-", color="#6AB5E0", label="CV R2 (5-fold)")
    ax.fill_between(sizes, val_s.mean(1)-val_s.std(1), val_s.mean(1)+val_s.std(1),
                    alpha=0.12, color="#6AB5E0")
    ax.set(xlabel="Training set size", ylabel="R2",
           title="Learning Curve - how model improves with more data")
    ax.legend(); ax.grid(axis="y", alpha=0.3); plt.tight_layout()
    p = os.path.join(ASSETS, "learning_curve.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")


def evaluate(model, X_test, y_test, label="Model"):
    y_pred = model.predict(X_test)
    m = metrics(y_test, y_pred)
    print(f"\n── {label} ─────────────────────────────────────────────")
    for k, v in m.items():
        fmt = f"{v:.4f}" if k=="R2" else (f"{v:.2f}%" if "%" in k else f"${v*100_000:,.0f}")
        print(f"  {k}: {fmt}")

    y_tr = np.expm1(y_test); y_pr = np.expm1(y_pred)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{label} - Evaluation", fontsize=13, fontweight="bold")

    ax[0].scatter(y_tr, y_pr, alpha=0.15, s=4, color="#6AB5E0")
    lims = [min(y_tr.min(), y_pr.min()), max(y_tr.max(), y_pr.max())]
    ax[0].plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    ax[0].set(xlabel="Actual ($100k)", ylabel="Predicted ($100k)",
              title=f"Predicted vs Actual  (R2={m['R2']:.3f})")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    residuals = y_tr - y_pr
    ax[1].hist(residuals, bins=60, color="#5DCAA5", edgecolor="white", lw=0.3)
    ax[1].axvline(0, color="red", ls="--", lw=1.5)
    ax[1].set(xlabel="Residual (actual - predicted, $100k)", ylabel="Count",
              title="Residuals (centred at 0 = good)")
    ax[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = os.path.join(ASSETS, f"evaluation_{label.lower().replace(" ","_")}.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")
    return m


def plot_feature_importance(model, feature_names):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, len(imp)*0.45)))
    colors = ["#E07B6A" if v==imp.max() else "#6AB5E0" for v in imp]
    bars = ax.barh(imp.index, imp.values, color=colors, edgecolor="white")
    for bar, v in zip(bars, imp.values):
        ax.text(v+0.002, bar.get_y()+bar.get_height()/2, f"{v:.3f}", va="center", fontsize=9)
    ax.set(xlabel="Feature importance (MDI)", title="Feature Importances - Random Forest")
    ax.set_xlim(0, imp.max()+0.06); ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[mpatches.Patch(color="#E07B6A", label="Top feature")])
    plt.tight_layout()
    p = os.path.join(ASSETS, "feature_importance.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")
    print(f"Top feature: {imp.idxmax()} (importance={imp.max():.3f})")
    return imp


def plot_shap(model, X_test, feature_names):
    """SHAP summary + bar chart. The chart that impresses Upwork clients most."""
    try:
        import shap
    except ImportError:
        print("Run: pip install shap"); return

    print("Computing SHAP values (1-2 mins)...")
    sample = X_test.sample(min(500, len(X_test)), random_state=SEED)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, sample, feature_names=feature_names, show=False)
    plt.title("SHAP Summary - Why the model makes each prediction",
              fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    p = os.path.join(ASSETS, "shap_summary.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_vals, sample, feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.title("Mean |SHAP| - Global Feature Importance",
              fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    p2 = os.path.join(ASSETS, "shap_bar.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p2}")


def comparison_table(base_m, tuned_m):
    print("\n── Model Comparison ────────────────────────────────────────")
    print(f"  {'Metric':<16} {'Baseline':>12} {'Tuned':>12} {'Delta':>12}")
    print("  " + "-"*54)
    for k in base_m:
        b, t = base_m[k], tuned_m[k]
        d = t - b
        arrow = "up" if (k=="R2" and d>0) or (k!="R2" and d<0) else "down"
        print(f"  {k:<16} {b:>12.4f} {t:>12.4f}   {'(+)' if arrow=='up' else '(-)':>5} {abs(d):.4f}")


if __name__ == "__main__":
    print("="*60)
    print("  California Housing - Random Forest Full Pipeline")
    print("="*60)

    df = load_data()
    data_quality_report(df)
    plot_eda(df)

    df_eng = engineer_features(df)
    X_train, X_test, y_train, y_test, feat_names = prepare_and_split(df_eng)

    print("\n-- Baseline --")
    baseline = train_baseline(X_train, y_train)
    base_m = evaluate(baseline, X_test, y_test, "Baseline")

    plot_oob_error(X_train, y_train)

    print("\n-- Tuning --")
    search = tune_model(X_train, y_train)
    best = search.best_estimator_
    tuned_m = evaluate(best, X_test, y_test, "Tuned model")

    cv = cross_val_score(best, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
    print(f"\n5-Fold CV R2: {cv.mean():.4f} +/- {cv.std():.4f}")

    plot_learning_curve(best, X_train, y_train)
    plot_feature_importance(best, feat_names)
    plot_shap(best, X_test, feat_names)
    comparison_table(base_m, tuned_m)

    joblib.dump(best, os.path.join(MODELS, "rf_model.pkl"))
    print("\nModel saved to models/rf_model.pkl")
    print("="*60)
    print("  Pipeline complete. All plots in assets/")
    print("="*60)
