"""Engine tests for VedaForge, run under CPython with the real libraries.

What they pin down: VIF agreeing with statsmodels, the Lasso path agreeing
with a direct fit, recipe export and replay being byte-identical, the
multiclass L1 paths actually running, the constant-column and all-missing
guards, honest qcut bin counts, KNN imputation touching only its targets,
the corr-with-Y policy (point-biserial for binary, n/a beyond), and the
quote handling of esc() in app.js (checked through node).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app" / "py"))

import forge  # noqa: E402
from forge import Forge, ForgeError  # noqa: E402


def make_forge(df, mode=None, y=None):
    f = Forge()
    f.load_csv(df.to_csv(index=False), "test.csv")
    if mode:
        f.set_mode(mode, y)
    return f


def collinear_frame(n=200, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.normal(10, 3, n)
    b = rng.normal(0, 1, n)
    c = 2.0 * a + 0.5 * b + rng.normal(0, 1, n)
    d = rng.normal(5, 2, n)
    y = a + b + c + d + rng.normal(0, 1, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "y": y}).round(6)


def classed_frame(labels, n=150, seed=11):
    """Numeric features x1..x4 plus a text Y cycling through labels, with
    x1 shifted by class so there is signal, and x2 nearly duplicating x1
    so the filter board finds a pair."""
    rng = np.random.default_rng(seed)
    y = [labels[i % len(labels)] for i in range(n)]
    shift = np.array([labels.index(v) for v in y], dtype=float)
    x1 = rng.normal(0, 1, n) + 2.0 * shift
    x2 = x1 + rng.normal(0, 0.05, n)
    x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n) + 0.5 * shift
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y}).round(6)


def gappy_frame(seed=3):
    rng = np.random.default_rng(seed)
    n = 60
    df = pd.DataFrame({
        "a": rng.normal(50, 10, n),
        "b": rng.normal(0, 1, n),
        "c": rng.normal(5, 2, n),
    }).round(6)
    df.loc[[2, 7, 11, 30], "a"] = np.nan
    df.loc[[4, 9, 25], "b"] = np.nan
    return df


# ---------------- VIF against statsmodels ----------------
def test_vif_matches_statsmodels():
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    df = collinear_frame()
    f = make_forge(df, "supervised", "y")
    rows = {r["feature"]: r["vif"] for r in f.analysis_vif()["rows"]}
    feats = ["a", "b", "c", "d"]
    exog = sm.add_constant(df[feats]).to_numpy(dtype=float)
    for i, col in enumerate(feats):
        expected = round(float(variance_inflation_factor(exog, i + 1)), 2)
        assert rows[col] == expected
    assert rows["c"] > 10  # the frame really is collinear


# ---------------- Lasso path against a direct fit ----------------
def test_lasso_path_matches_direct_fit():
    from sklearn.linear_model import Lasso
    df = collinear_frame()
    f = make_forge(df, "supervised", "y")
    res = f.analysis_lasso(alpha=0.05)
    assert res["task"] == "regression"
    feats = ["a", "b", "c", "d"]
    X = df[feats].astype(float)
    Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    # tol matches the engine's path tolerance: at sklearn's default 1e-4,
    # coordinate descent leaves ~1e-2 slack on collinear features, in the
    # direct fit as much as in the path
    direct = Lasso(alpha=res["alpha_used"], tol=1e-8).fit(Xs, df["y"])
    got = {r["feature"]: r["coef"] for r in res["rows"]}
    for i, col in enumerate(feats):
        assert got[col] == pytest.approx(float(direct.coef_[i]), abs=1e-4)


def test_lasso_alpha_zero_is_refused():
    df = collinear_frame()
    f = make_forge(df, "supervised", "y")
    with pytest.raises(ForgeError, match="positive"):
        f.analysis_lasso(alpha=0)
    forge.FORGE = f
    out = json.loads(forge.forge_lasso(0.0, 1.0))
    assert out["ok"] is False and "positive" in out["error"]


# ---------------- recipe round trip ----------------
def test_recipe_roundtrip_byte_identical_with_knn_cols_and_undo():
    df = gappy_frame()
    df["y"] = (df["c"] * 2 + 1).round(6)
    f = make_forge(df, "supervised", "y")
    f.apply("impute_knn", {"k": 3, "weights": "distance", "cols": ["a"]})
    f.apply("impute_simple", {"col": "b", "method": "median"})
    f.apply("transform", {"col": "c", "kind": "standardize", "replace": False})
    f.undo()  # drop the transform again; replay happens from the original
    assert [s["op"] for s in f.recipe] == ["impute_knn", "impute_simple"]
    recipe = f.export_recipe()
    csv_out = f.export_csv()

    g = Forge()
    g.load_csv(df.to_csv(index=False), "test.csv")
    result = g.apply_recipe(recipe)
    assert result["applied"] == 2 and not result["failure"]
    assert g.export_csv() == csv_out
    assert g.export_recipe() == recipe


# ---------------- fix 1: multiclass L1 paths run ----------------
def test_importance_board_runs_on_three_class_y():
    df = classed_frame(["red", "green", "blue"])
    f = make_forge(df, "supervised", "y")
    res = f.analysis_importance()
    assert res["task"] == "classification"
    assert len(res["rows"]) == 4
    for r in res["rows"]:
        assert np.isfinite(r["lasso"])
    assert "L1 logistic" in res["lasso_note"]


def test_lasso_panel_runs_on_three_class_y():
    df = classed_frame(["red", "green", "blue"])
    f = make_forge(df, "supervised", "y")
    res = f.analysis_lasso(C=1.0)
    assert res["task"] == "classification"
    assert len(res["rows"]) == 4
    assert all(np.isfinite(r["coef"]) for r in res["rows"])


# ---------------- fix 4: the corr-with-Y policy ----------------
def test_corr_y_is_na_for_multiclass_with_reason():
    df = classed_frame(["red", "green", "blue"])
    f = make_forge(df, "supervised", "y")
    res = f.analysis_importance()
    assert all(r["corr_y"] is None for r in res["rows"])
    assert "more than two classes" in res["corr_note"]
    assert "corr_y" not in res["rows"][0]["ranks"]
    fl = f.analysis_filter(corr_threshold=0.8)
    assert "more than two classes" in fl["y_note"]
    assert fl["pairs"], "x1 ~ x2 should exceed the threshold"
    for p in fl["pairs"]:
        assert "suggest_drop" not in p and "a_corr_y" not in p


def test_corr_y_is_point_biserial_for_binary():
    from scipy.stats import pointbiserialr
    df = classed_frame(["yes", "no"])
    f = make_forge(df, "supervised", "y")
    codes, _ = pd.factorize(df["y"])
    res = f.analysis_importance()
    got = {r["feature"]: r["corr_y"] for r in res["rows"]}
    for col in ["x1", "x2", "x3", "x4"]:
        expected = round(float(pointbiserialr(codes, df[col]).statistic), 3)
        assert got[col] == pytest.approx(expected, abs=1e-9)
    assert res["corr_note"] == ""
    assert "corr_y" in res["rows"][0]["ranks"]
    fl = f.analysis_filter(corr_threshold=0.8)
    assert fl["pairs"] and all("suggest_drop" in p for p in fl["pairs"])
    assert fl["y_note"] == ""


# ---------------- fix 3: KNN imputation honors its targets ----------------
def test_knn_impute_writes_back_only_requested_columns():
    df = gappy_frame()
    f = make_forge(df)
    b_before = f.df["b"].copy()
    out = f.apply("impute_knn", {"k": 3, "weights": "uniform", "cols": ["a"]})
    assert "4 missing value(s)" in out["message"]
    assert f.df["a"].notna().all()
    pd.testing.assert_series_equal(f.df["b"], b_before)
    assert f.df["b"].isna().sum() == 3


# ---------------- fixes 2 and 5: the friendly guards ----------------
def test_standardize_constant_column_is_refused_not_naned():
    df = gappy_frame()
    df["flat"] = 4.2
    f = make_forge(df)
    with pytest.raises(ForgeError, match="constant"):
        f.apply("transform", {"col": "flat", "kind": "standardize"})
    assert (f.df["flat"] == 4.2).all()
    with pytest.raises(ForgeError, match="constant"):
        f.apply("transform", {"col": "flat", "kind": "minmax"})


def test_qcut_constant_column_is_refused_no_silent_na_column():
    df = gappy_frame()
    df["flat"] = 1.0
    f = make_forge(df)
    with pytest.raises(ForgeError, match="no bins"):
        f.apply("bin", {"col": "flat", "method": "freq", "k": 4})
    assert "flat_bin" not in f.df.columns


def test_qcut_tied_column_reports_actual_bin_count():
    df = pd.DataFrame({"v": [0.0] * 40 + list(map(float, range(1, 11)))})
    f = make_forge(df)
    out = f.apply("bin", {"col": "v", "method": "freq", "k": 4})
    made = len(out["bins"])
    assert 0 < made < 4
    assert f"only {made} could be made" in out["message"]
    assert f.df["v_bin"].notna().all()


def test_mode_impute_on_all_missing_column_gives_plain_message():
    df = gappy_frame()
    df["empty"] = np.nan
    f = make_forge(df)
    with pytest.raises(ForgeError, match="no mode"):
        f.apply("impute_simple", {"col": "empty", "method": "mode"})


# ---------------- fix 6: esc() in app.js escapes quotes ----------------
def test_esc_escapes_quotes_via_node():
    app_js = str(ROOT / "app" / "js" / "app.js")
    script = """
const fs = require("fs");
const src = fs.readFileSync(%s, "utf8");
const m = src.match(/function esc\\(s\\) \\{[\\s\\S]*?\\}/);
if (!m) { console.error("esc() not found"); process.exit(2); }
const esc = eval("(" + m[0] + ")");
const out = esc("pilot's_\\"rating\\" <&>");
if (out !== "pilot&#39;s_&quot;rating&quot; &lt;&amp;&gt;") {
  console.error("bad escape: " + out); process.exit(1);
}
if (esc("pilot's").indexOf("'") !== -1) {
  console.error("single quote survived"); process.exit(1);
}
console.log("esc ok");
""" % json.dumps(app_js)
    proc = subprocess.run(["node", "--eval", script],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "esc ok" in proc.stdout
