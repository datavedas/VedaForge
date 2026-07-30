"""VedaForge engine (M1 + review round 1).

Runs identically under CPython (tests) and Pyodide (the app). The real
libraries do the arithmetic (pandas, scikit-learn); this module owns the
pipeline: state, the Y-variable protection rules, the recipe, and replay.

Recipe design: the ORIGINAL dataframe is kept untouched; every applied
operation appends {op, params} to the recipe; undo pops the last entry and
replays the rest from the original. Stochastic ops record their seed, so a
replay always reproduces the same frame.
"""

import io
import json
import keyword
import math
import re

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.preprocessing import PowerTransformer

MISSING_TOKENS = ["", "NA", "N/A", "na", "n/a", "null", "NULL", "NaN", "nan",
                  "-", "none", "None", "missing", "#N/A"]
NUMERIC_SHARE = 0.95
NUM_EXTRACT = r"[-+]?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|[-+]?\d*\.?\d+"
LABEL_MAX_LEVELS = 10
PY_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def _pythonic(name):
    """Suggest a PEP 8 snake_case identifier for a column name: camelCase
    gets an underscore at the case boundary, everything that is not a
    letter, digit or underscore becomes an underscore, runs collapse."""
    s = str(name).strip()
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    if not s:
        s = "col"
    if s[0].isdigit():
        s = "_" + s
    if keyword.iskeyword(s):
        s += "_"
    return s


class ForgeError(Exception):
    pass


class Forge:
    def __init__(self):
        self.original = None
        self.df = None
        self.name = ""
        self.mode = "unsupervised"
        self.y = None
        self.y0 = None
        self.recipe = []
        self.load_notes = []

    # ---------------- loading ----------------
    def load_csv(self, text, name):
        df = pd.read_csv(io.StringIO(text), na_values=MISSING_TOKENS,
                         keep_default_na=True, skipinitialspace=True)
        self.load_notes = []
        for col in df.columns:
            if df[col].dtype == object:
                coerced = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False),
                                        errors="coerce")
                non_na = df[col].notna().sum()
                if non_na and coerced.notna().sum() / non_na >= NUMERIC_SHARE:
                    extra = int(coerced.isna().sum() - df[col].isna().sum())
                    df[col] = coerced
                    if extra > 0:
                        self.load_notes.append(
                            f"{col}: read as numeric; {extra} unparseable value(s) became missing")
                elif non_na:
                    raw = df[col].dropna().astype(str).str.strip()
                    ext = pd.to_numeric(raw.str.extract(f"({NUM_EXTRACT})")[0]
                                        .str.replace(",", "", regex=False), errors="coerce")
                    if len(raw) and ext.notna().sum() / len(raw) >= 0.8:
                        self.load_notes.append(
                            f"{col}: looks numeric in disguise (e.g. '{raw.iloc[0]}'); "
                            "the Type casting tab can convert it")
        self.original = df
        self.df = df.copy()
        self.name = name
        self.mode = "unsupervised"
        self.y = None
        self.y0 = None
        self.recipe = []
        return self.summary()

    # ---------------- mode and the Y rules ----------------
    def set_mode(self, mode, y=None):
        if mode not in ("supervised", "unsupervised"):
            raise ForgeError("mode must be supervised or unsupervised")
        if mode == "supervised":
            if y is None or y not in self.df.columns:
                raise ForgeError("supervised mode needs a valid Y column")
        self.mode = mode
        self.y = y if mode == "supervised" else None
        self.y0 = self.y  # the name Y had at declaration; replay and recipe export start from here
        dropped = 0
        if self.y is not None:
            before = len(self.df)
            self.df = self.df[self.df[self.y].notna()].reset_index(drop=True)
            dropped = before - len(self.df)
        self.recipe = []
        return {"summary": self.summary(), "dropped_missing_y": dropped,
                "note": (f"{dropped} row(s) had a missing value in Y ('{self.y}') and were dropped. "
                         "Y is never imputed: inventing the answer column would corrupt every "
                         "downstream model, so deletion is the only honest treatment there.")
                if dropped else ""}

    def _guard_y(self, col):
        if self.y is not None and col == self.y:
            raise ForgeError(f"'{col}' is the Y variable and is protected. "
                             "Y is exported untouched; rows with missing Y were already dropped.")

    # ---------------- ops ----------------
    def apply(self, op, params, _replaying=False):
        fn = getattr(self, "op_" + op, None)
        if fn is None:
            raise ForgeError(f"unknown operation '{op}'")
        result = fn(**params)
        if not _replaying:
            self.recipe.append({"op": op, "params": params})
        return result

    def op_drop_missing_rows(self, cols=None):
        before = len(self.df)
        subset = cols if cols else None
        self.df = self.df.dropna(subset=subset).reset_index(drop=True)
        return {"message": f"Dropped {before - len(self.df)} row(s) with missing values"
                           + (f" in {', '.join(cols)}" if cols else " in any column")}

    def op_drop_columns(self, cols, reason=None):
        for c in cols:
            self._guard_y(c)
            if c not in self.df.columns:
                raise ForgeError(f"no column '{c}'")
        self.df = self.df.drop(columns=cols)
        return {"message": f"Dropped column(s): {', '.join(cols)}"
                           + (f" ({reason})" if reason else "")}

    def op_drop_columns_by_missing(self, threshold):
        share = self.df.isna().mean()
        victims = [c for c in self.df.columns
                   if share[c] > threshold and c != self.y]
        if not victims:
            return {"message": f"No column exceeds {threshold:.0%} missing; nothing dropped"}
        self.df = self.df.drop(columns=victims)
        return {"message": f"Dropped {len(victims)} column(s) over {threshold:.0%} missing: "
                           + ", ".join(victims)}

    def op_impute_simple(self, col, method, value=None):
        self._guard_y(col)
        if col not in self.df.columns:
            raise ForgeError(f"no column '{col}'")
        s = self.df[col]
        n_missing = int(s.isna().sum())
        if n_missing == 0:
            return {"message": f"{col} has no missing values"}
        fill = self._fill_value(s, method, value)
        self.df[col] = s.fillna(fill)
        shown = round(float(fill), 4) if isinstance(fill, (int, float, np.floating)) else fill
        return {"message": f"Imputed {n_missing} missing value(s) in {col} with {method} ({shown})",
                "fill": str(shown)}

    def _fill_value(self, s, method, value=None):
        if method == "mean":
            if not pd.api.types.is_numeric_dtype(s):
                raise ForgeError("mean imputation needs a numeric column")
            return s.mean()
        if method == "median":
            if not pd.api.types.is_numeric_dtype(s):
                raise ForgeError("median imputation needs a numeric column")
            return s.median()
        if method == "mode":
            modes = s.mode()
            if modes.empty:
                raise ForgeError("every value in this column is missing; "
                                 "there is no mode to impute with")
            return modes.iloc[0]
        if method == "constant":
            if value is None:
                raise ForgeError("constant imputation needs a value")
            return float(value) if pd.api.types.is_numeric_dtype(s) else value
        raise ForgeError(f"unknown simple method '{method}'")

    def op_impute_bulk(self, scope, method):
        """Mass treatment: one method across every gappy column of a scope.
        scope: numeric | text. Y is excluded by the protection rule."""
        if scope == "numeric":
            targets = [c for c in self.df.columns
                       if pd.api.types.is_numeric_dtype(self.df[c]) and c != self.y]
            if method not in ("mean", "median"):
                raise ForgeError("bulk numeric imputation supports mean or median")
        elif scope == "text":
            targets = [c for c in self.df.columns
                       if not pd.api.types.is_numeric_dtype(self.df[c]) and c != self.y]
            if method != "mode":
                raise ForgeError("bulk categorical imputation supports mode")
        else:
            raise ForgeError("scope must be numeric or text")
        done, cells = [], 0
        for c in targets:
            n = int(self.df[c].isna().sum())
            if n == 0:
                continue
            self.df[c] = self.df[c].fillna(self._fill_value(self.df[c], method))
            done.append(c)
            cells += n
        if not done:
            return {"message": f"No {scope} column has missing values; nothing imputed"}
        return {"message": f"Bulk {method} imputation filled {cells} missing value(s) across "
                           f"{len(done)} {scope} column(s): {', '.join(done)}"}

    def _numeric_x_cols(self):
        return [c for c in self.df.columns
                if pd.api.types.is_numeric_dtype(self.df[c]) and c != self.y]

    def op_impute_knn(self, k=5, weights="uniform", cols=None):
        num = self._numeric_x_cols()
        targets = [c for c in (cols or num) if c in num]
        if not targets:
            raise ForgeError("KNN imputation works on numeric X columns")
        missing_before = int(self.df[targets].isna().sum().sum())
        if missing_before == 0:
            return {"message": "No missing values in the selected numeric columns"}
        imp = KNNImputer(n_neighbors=int(k), weights=weights)
        filled = pd.DataFrame(imp.fit_transform(self.df[num]),
                              columns=num, index=self.df.index)
        # the imputer sees every numeric column (neighbours need the context),
        # but only the requested targets get written back
        self.df[targets] = filled[targets]
        scope = ("across the numeric columns" if set(targets) == set(num)
                 else "in " + ", ".join(targets))
        return {"message": f"KNN imputation (k = {k}, {weights}) filled {missing_before} "
                           f"missing value(s) {scope}, each estimated from "
                           f"its {k} most similar rows"}

    def op_impute_iterative(self, max_iter=10, seed=0):
        num = self._numeric_x_cols()
        missing_before = int(self.df[num].isna().sum().sum())
        if missing_before == 0:
            return {"message": "No missing values in the numeric columns"}
        imp = IterativeImputer(max_iter=int(max_iter), random_state=int(seed))
        self.df[num] = pd.DataFrame(imp.fit_transform(self.df[num]),
                                    columns=num, index=self.df.index)
        return {"message": f"Iterative (regression-based) imputation filled {missing_before} "
                           f"missing value(s): each gappy column modeled from the others, "
                           f"{max_iter} round(s), seed {seed}"}

    def op_treat_outliers(self, col, method="iqr", k=1.5, t=3.0,
                          lo=1.0, hi=99.0, action="cap"):
        self._guard_y(col)
        s = self.df[col]
        if not pd.api.types.is_numeric_dtype(s):
            raise ForgeError("outlier treatment needs a numeric column")
        skew_before = float(s.skew())
        if method == "iqr":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            label = f"IQR fences (k = {k})"
        elif method == "z":
            m, sd = s.mean(), s.std()
            low, high = m - t * sd, m + t * sd
            label = f"z-score bounds (|z| > {t})"
        elif method == "percentile":
            low, high = s.quantile(lo / 100), s.quantile(hi / 100)
            label = f"percentile bounds (P{lo} to P{hi})"
        else:
            raise ForgeError(f"unknown outlier method '{method}'")
        hits = int(((s < low) | (s > high)).sum())
        if hits == 0:
            return {"message": f"{col}: nothing lies outside the {label}"}
        if action == "cap":
            self.df[col] = s.clip(lower=low, upper=high)
            skew_after = float(self.df[col].skew())
            return {"message": f"Capped {hits} value(s) in {col} at the {label} "
                               f"[{round(float(low), 3)}, {round(float(high), 3)}]; "
                               f"skewness {round(skew_before, 2)} to {round(skew_after, 2)}"}
        if action == "drop":
            before = len(self.df)
            self.df = self.df[(s >= low) & (s <= high) | s.isna()].reset_index(drop=True)
            skew_after = float(self.df[col].skew())
            return {"message": f"Dropped {before - len(self.df)} row(s) outside the {label} of {col}; "
                               f"skewness {round(skew_before, 2)} to {round(skew_after, 2)}"}
        raise ForgeError("action must be cap or drop")

    def op_drop_duplicates(self, keep="first"):
        if keep not in ("first", "last"):
            raise ForgeError("keep must be first or last")
        before = len(self.df)
        self.df = self.df.drop_duplicates(keep=keep).reset_index(drop=True)
        return {"message": f"Dropped {before - len(self.df)} exact duplicate row(s), "
                           f"keeping the {keep} occurrence of each"}

    def op_transform(self, col, kind, replace=True):
        self._guard_y(col)
        s = self.df[col]
        if not pd.api.types.is_numeric_dtype(s):
            raise ForgeError("transformations need a numeric column")
        skew_before = float(s.skew())
        v = s.astype(float)
        if kind == "log":
            if (v <= 0).any():
                raise ForgeError("log needs strictly positive values; log1p handles zeros")
            out = np.log(v)
        elif kind == "log1p":
            if (v < 0).any():
                raise ForgeError("log1p needs non-negative values")
            out = np.log1p(v)
        elif kind == "sqrt":
            if (v < 0).any():
                raise ForgeError("square root needs non-negative values")
            out = np.sqrt(v)
        elif kind == "reciprocal":
            if (v == 0).any():
                raise ForgeError("reciprocal cannot handle zeros")
            out = 1.0 / v
        elif kind == "square":
            out = v ** 2
        elif kind == "standardize":
            # nunique, not std: a constant column read from CSV can carry a
            # std of 1e-16 in floating noise, which would slip a std-only
            # guard and standardize the column into garbage
            if v.nunique(dropna=True) <= 1 or not v.std() > 0:
                raise ForgeError("column is constant; standardizing would divide by zero spread")
            out = (v - v.mean()) / v.std()
        elif kind == "minmax":
            rng = v.max() - v.min()
            if rng == 0:
                raise ForgeError("column is constant; min-max scaling undefined")
            out = (v - v.min()) / rng
        elif kind in ("yeojohnson", "boxcox"):
            if kind == "boxcox" and (v <= 0).any():
                raise ForgeError("Box-Cox needs strictly positive values; Yeo-Johnson does not")
            pt = PowerTransformer(method="yeo-johnson" if kind == "yeojohnson" else "box-cox")
            arr = v.to_numpy(dtype=float).reshape(-1, 1)
            mask = ~np.isnan(arr[:, 0])
            fitted = pt.fit_transform(arr[mask])
            res = np.full(len(arr), np.nan)
            res[mask] = fitted[:, 0]
            out = pd.Series(res, index=s.index)
        else:
            raise ForgeError(f"unknown transformation '{kind}'")
        target = col if replace else f"{col}_{kind}"
        self.df[target] = out
        skew_after = float(pd.Series(out).skew())
        return {"message": f"Applied {kind} to {col}"
                           + ("" if replace else f" as new column {target}")
                           + f"; skewness {round(skew_before, 2)} to {round(skew_after, 2)}",
                "skew_before": round(skew_before, 3), "skew_after": round(skew_after, 3)}

    def op_bin(self, col, method="width", k=5, labels=None):
        """Equal-width binning with k bins, or equal-frequency binning where
        k is q (the number of quantiles, pandas qcut). Optional custom labels
        replace the interval names; their count must match the bins made."""
        self._guard_y(col)
        s = self.df[col]
        if not pd.api.types.is_numeric_dtype(s):
            raise ForgeError("binning needs a numeric column")
        k = int(k)
        if method == "width":
            binned = pd.cut(s, bins=k)
            word = f"{k} equal-width bin(s)"
        elif method == "freq":
            binned = pd.qcut(s, q=k, duplicates="drop")
            made_now = len(binned.cat.categories)
            if made_now == 0:
                raise ForgeError(f"equal-frequency binning made no bins for {col}: every value "
                                 "is identical, so there are no quantile edges to cut at")
            if made_now < k:
                word = (f"{made_now} equal-frequency bin(s) (q = {k} was asked, but tied values "
                        f"collapse quantile edges, so only {made_now} could be made)")
            else:
                word = f"q = {k} equal-frequency bin(s) (qcut)"
        else:
            raise ForgeError("binning method must be width or freq")
        cats = list(binned.cat.categories.astype(str))
        if labels:
            if len(labels) != len(cats):
                raise ForgeError(f"{len(cats)} bin(s) were made ({'; '.join(cats)}) but "
                                 f"{len(labels)} label(s) were given; counts must match")
            binned = binned.cat.rename_categories(labels)
        new = f"{col}_bin"
        self.df[new] = binned.astype(str).where(binned.notna(), other=pd.NA)
        made = len(cats)
        return {"message": f"Binned {col} into {word} as {new}. Bins: "
                           + "; ".join(labels if labels else cats),
                "bins": cats}

    def op_encode(self, col, method="onehot", cap=15, mapping=None, replace=False):
        self._guard_y(col)
        s = self.df[col]
        if pd.api.types.is_numeric_dtype(s):
            raise ForgeError("encoding is for categorical (text) columns")
        levels = int(s.nunique(dropna=True))
        if method == "label":
            if levels > LABEL_MAX_LEVELS:
                raise ForgeError(f"{col} has {levels} unique categories, more than {LABEL_MAX_LEVELS}: "
                                 "assigning a number to each by hand stops being meaningful. "
                                 "Bin or group the categories first, then retry the encoding.")
            if not mapping:
                raise ForgeError("label encoding here is ordinal by design: provide a number for "
                                 "each category so the order is yours, not the alphabet's")
            missing_keys = [v for v in s.dropna().unique() if str(v) not in mapping]
            if missing_keys:
                raise ForgeError("no code given for: " + ", ".join(map(str, missing_keys[:5])))
            coded = s.map(lambda v: mapping[str(v)] if pd.notna(v) else pd.NA)
            target = col if replace else f"{col}_code"
            self.df[target] = coded
            pairs = ", ".join(f"{k} = {v}" for k, v in mapping.items())
            return {"message": f"Label-encoded {col}"
                               + ("" if replace else f" as new column {target}")
                               + f" with your codes: {pairs}"}
        if method == "onehot":
            if levels > int(cap):
                raise ForgeError(f"{col} has {levels} levels, above the one-hot cap of {cap}: "
                                 "encoding would explode the width. Raise the cap deliberately or "
                                 "reduce the levels first (binning or grouping).")
            dummies = pd.get_dummies(s, prefix=col, dtype=int)
            self.df = pd.concat([self.df.drop(columns=[col]), dummies], axis=1)
            return {"message": f"One-hot encoded {col} into {dummies.shape[1]} indicator column(s)"}
        raise ForgeError("encoding method must be label or onehot")

    def op_dateparts(self, col, parts=None, dayfirst=True):
        self._guard_y(col)
        parts = parts or ["year", "month", "weekday"]
        parsed = pd.to_datetime(self.df[col], errors="coerce", dayfirst=dayfirst, format="mixed")
        ok = int(parsed.notna().sum())
        if ok == 0:
            raise ForgeError(f"nothing in {col} parses as a date")
        made = []
        if "year" in parts:
            self.df[f"{col}_year"] = parsed.dt.year
            made.append("year")
        if "month" in parts:
            self.df[f"{col}_month"] = parsed.dt.month
            made.append("month")
        if "weekday" in parts:
            self.df[f"{col}_weekday"] = parsed.dt.day_name()
            made.append("weekday")
        return {"message": f"Extracted {', '.join(made)} from {col} ({ok} parsed dates)"}

    # ---------------- type casting ----------------
    def probe_cast(self, col):
        """Diagnose why a column resists numeric parsing, and preview the fix."""
        if col not in self.df.columns:
            raise ForgeError(f"no column '{col}'")
        s = self.df[col]
        if pd.api.types.is_numeric_dtype(s):
            return {"already_numeric": True,
                    "message": f"{col} is already numeric; nothing to cast"}
        raw = s.dropna().astype(str).str.strip()
        n = int(len(raw))
        if n == 0:
            raise ForgeError(f"{col} has no values to probe")
        plain = pd.to_numeric(raw.str.replace(",", "", regex=False), errors="coerce")
        extracted = raw.str.extract(f"({NUM_EXTRACT})")[0].str.replace(",", "", regex=False)
        ext = pd.to_numeric(extracted, errors="coerce")
        blockers = raw[plain.isna()]
        blocker_counts = blockers.value_counts().head(6)
        preview_src = raw[plain.isna() & ext.notna()].drop_duplicates().head(5)
        preview = [{"before": v,
                    "after": float(pd.to_numeric(
                        pd.Series([v]).str.extract(f"({NUM_EXTRACT})")[0]
                        .str.replace(",", "", regex=False), errors="coerce").iloc[0])}
                   for v in preview_src]
        multi = raw.str.count(NUM_EXTRACT) > 1
        still = raw[ext.isna()].drop_duplicates().head(5).tolist()
        return {"already_numeric": False, "n": n,
                "plain_ok": int(plain.notna().sum()),
                "extract_ok": int(ext.notna().sum()),
                "blockers": [{"value": str(v), "count": int(c)}
                             for v, c in blocker_counts.items()],
                "preview": preview,
                "multi_number": int(multi.sum()),
                "multi_example": str(raw[multi].iloc[0]) if multi.any() else "",
                "still_failing": [str(v) for v in still]}

    def op_cast_numeric(self, col):
        """Cast a text column to numeric by extracting the number from each
        value ('8.90%' becomes 8.9, '36 months' becomes 36). Values holding
        no number become missing. Allowed on Y, but then the Y rule applies:
        rows whose Y failed to cast are dropped, never imputed."""
        if col not in self.df.columns:
            raise ForgeError(f"no column '{col}'")
        s = self.df[col]
        if pd.api.types.is_numeric_dtype(s):
            return {"message": f"{col} is already numeric"}
        raw = s.astype(str).str.strip().where(s.notna(), other=pd.NA)
        ext = pd.to_numeric(raw.str.extract(f"({NUM_EXTRACT})")[0]
                            .str.replace(",", "", regex=False), errors="coerce")
        parsed = int((ext.notna() & s.notna()).sum())
        failed = int((ext.isna() & s.notna()).sum())
        examples = raw[ext.isna() & s.notna()].dropna().drop_duplicates().head(3).tolist()
        if parsed == 0:
            raise ForgeError(f"nothing in {col} contains a readable number")
        self.df[col] = ext
        msg = (f"Cast {col} to numeric: {parsed} value(s) parsed"
               + (f", {failed} without a readable number became missing"
                  + (" (e.g. " + ", ".join(f"'{e}'" for e in examples) + ")" if examples else "")
                  if failed else ""))
        if self.y == col and failed:
            before = len(self.df)
            self.df = self.df[self.df[col].notna()].reset_index(drop=True)
            msg += (f". {col} is Y, and Y is never imputed: the {before - len(self.df)} "
                    "row(s) that failed the cast were dropped")
        return {"message": msg}

    # ---------------- Section 2 analyses (M2). These COMPUTE; they change
    # nothing. Drops happen through op_drop_columns with a reason, so every
    # selection decision lands in the recipe. ----------------
    def _numeric_matrix(self):
        num = self._numeric_x_cols()
        X = self.df[num].astype(float)
        gaps = int(X.isna().sum().sum())
        if gaps:
            X = X.fillna(X.median())
        return num, X, gaps

    def _target(self):
        if self.y is None:
            raise ForgeError("this analysis needs a Y variable: reload in supervised mode")
        y = self.df[self.y]
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 12:
            return "regression", y.astype(float)
        codes, _ = pd.factorize(y)
        if y.nunique() > 12:
            raise ForgeError("Y has more than 12 levels; too many classes for these scores")
        return "classification", pd.Series(codes, index=y.index).astype(int)

    @staticmethod
    def _ranks(values):
        order = np.argsort(np.argsort(-np.abs(np.asarray(values, dtype=float))))
        return (order + 1).tolist()

    def analysis_importance(self, seed=42):
        from sklearn.feature_selection import (f_regression, f_classif,
                                               mutual_info_regression, mutual_info_classif)
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.linear_model import LassoCV, LogisticRegression
        num, X, gaps = self._numeric_matrix()
        if len(num) < 2:
            raise ForgeError("importance needs at least two numeric X columns")
        task, yv = self._target()
        # Pearson correlation against factorized class codes would rank by the
        # arbitrary coding order once Y has more than two classes, so the corr
        # lens goes dark there and the other five carry the ranking.
        multiclass = task == "classification" and int(pd.Series(yv).nunique()) > 2
        corr_y = None if multiclass else [float(X[f].corr(yv)) for f in num]
        if task == "regression":
            fs = f_regression(X, yv)[0]
            mi = mutual_info_regression(X, yv, random_state=int(seed))
            rf = RandomForestRegressor(n_estimators=40, random_state=int(seed), n_jobs=1).fit(X, yv)
        else:
            fs = f_classif(X, yv)[0]
            mi = mutual_info_classif(X, yv, random_state=int(seed))
            rf = RandomForestClassifier(n_estimators=40, random_state=int(seed), n_jobs=1).fit(X, yv)
        rf_imp = rf.feature_importances_
        perm = permutation_importance(rf, X, yv, n_repeats=5, n_jobs=1,
                                      random_state=int(seed)).importances_mean
        Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
        if task == "regression":
            model = LassoCV(cv=3, n_alphas=40, random_state=int(seed)).fit(Xs, yv)
            lasso = np.abs(model.coef_)
            lasso_note = f"Lasso at the cross-validated alpha = {model.alpha_:.4g}"
        else:
            model = LogisticRegression(penalty="l1", solver="saga", max_iter=2000,
                                       C=1.0, random_state=int(seed)).fit(Xs, yv)
            lasso = np.abs(model.coef_).mean(axis=0)
            lasso_note = "L1 logistic regression at C = 1.0"
        cols = {"f_score": fs, "mutual_info": mi,
                "rf_importance": rf_imp, "permutation": perm, "lasso": lasso}
        if corr_y is not None:
            cols = {"corr_y": corr_y, **cols}
        ranks = {k: self._ranks(v) for k, v in cols.items()}
        rows = []
        for i, f in enumerate(num):
            r = {k: ranks[k][i] for k in cols}
            avg = float(np.mean(list(r.values())))
            rows.append({"feature": f,
                         "corr_y": None if corr_y is None else round(corr_y[i], 3),
                         "f_score": round(float(fs[i]), 2),
                         "mutual_info": round(float(mi[i]), 4),
                         "rf_importance": round(float(rf_imp[i]), 4),
                         "permutation": round(float(perm[i]), 4),
                         "lasso": round(float(lasso[i]), 4),
                         "ranks": r, "avg_rank": round(avg, 2)})
        rows.sort(key=lambda r: r["avg_rank"])
        corr_note = ("corr with Y is n/a here: Y has more than two classes, and Pearson "
                     "correlation against arbitrary class codes would rank features by the "
                     "coding order rather than the signal; the other five lenses carry the "
                     "average rank") if multiclass else ""
        return {"task": task, "rows": rows, "lasso_note": lasso_note, "corr_note": corr_note,
                "gaps_note": (f"{gaps} missing cell(s) were median-filled for scoring only; "
                              "treat them properly in Section 1 for cleaner scores") if gaps else ""}

    def analysis_vif(self):
        from sklearn.linear_model import LinearRegression
        num, X, gaps = self._numeric_matrix()
        if len(num) < 2:
            raise ForgeError("VIF needs at least two numeric X columns")
        out = []
        for f in num:
            others = [c for c in num if c != f]
            if X[f].std() == 0:
                out.append({"feature": f, "vif": None, "r2": 1.0, "note": "constant"})
                continue
            r2 = float(LinearRegression().fit(X[others], X[f]).score(X[others], X[f]))
            vif = None if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
            out.append({"feature": f, "vif": round(vif, 2) if vif is not None else None,
                        "r2": round(r2, 4), "note": "" if vif is not None else "perfectly collinear"})
        out = [o for o in out if o["vif"] is None] + sorted(
            [o for o in out if o["vif"] is not None], key=lambda r: -r["vif"])
        return {"rows": out, "gaps_note": (f"{gaps} missing cell(s) median-filled for this "
                                           "computation") if gaps else ""}

    def analysis_filter(self, corr_threshold=0.8):
        num, X, gaps = self._numeric_matrix()
        if len(num) < 2:
            raise ForgeError("filter analysis needs at least two numeric X columns")
        yv = None
        y_note = ""
        if self.y is not None:
            try:
                task, yv = self._target()
                if task == "classification" and int(pd.Series(yv).nunique()) > 2:
                    yv = None
                    y_note = ("corr with Y and the drop suggestion are off for this Y: it has "
                              "more than two classes, and correlation against arbitrary class "
                              "codes would read the coding order, not the signal")
            except ForgeError:
                yv = None
        corr = X.corr()
        pairs = []
        for i in range(len(num)):
            for j in range(i + 1, len(num)):
                r = float(corr.iloc[i, j])
                if abs(r) >= corr_threshold:
                    entry = {"a": num[i], "b": num[j], "r": round(r, 3)}
                    if yv is not None:
                        entry["a_corr_y"] = round(float(X[num[i]].corr(yv)), 3)
                        entry["b_corr_y"] = round(float(X[num[j]].corr(yv)), 3)
                        weaker = num[i] if abs(entry["a_corr_y"]) < abs(entry["b_corr_y"]) else num[j]
                        entry["suggest_drop"] = weaker
                    pairs.append(entry)
        pairs.sort(key=lambda p: -abs(p["r"]))
        scaled_var = []
        for f in num:
            s2 = X[f]
            rng = s2.max() - s2.min()
            sv = float(((s2 - s2.min()) / rng).var()) if rng else 0.0
            m = float(s2.mean())
            cv = round(float(s2.std()) / abs(m), 4) if m != 0 else None
            scaled_var.append({"feature": f, "std": round(float(s2.std()), 4),
                               "cv": cv, "scaled_var": round(sv, 5)})
        scaled_var.sort(key=lambda r: r["scaled_var"])
        return {"pairs": pairs, "variance": scaled_var, "y_note": y_note}

    def analysis_selectk(self, k=5, score="f", seed=42):
        from sklearn.feature_selection import (f_regression, f_classif,
                                               mutual_info_regression, mutual_info_classif)
        num, X, gaps = self._numeric_matrix()
        task, yv = self._target()
        k = max(1, min(int(k), len(num)))
        if score == "mi":
            vals = (mutual_info_regression(X, yv, random_state=int(seed)) if task == "regression"
                    else mutual_info_classif(X, yv, random_state=int(seed)))
            label = "mutual information"
        else:
            vals = f_regression(X, yv)[0] if task == "regression" else f_classif(X, yv)[0]
            label = "F score"
        order = np.argsort(-np.asarray(vals))
        rows = [{"feature": num[i], "score": round(float(vals[i]), 4),
                 "selected": bool(rank < k)}
                for rank, i in enumerate(order)]
        dropped = [r["feature"] for r in rows if not r["selected"]]
        return {"task": task, "score": label, "k": k, "rows": rows, "unselected": dropped,
                "gaps_note": (f"{gaps} missing cell(s) median-filled for this "
                              "scoring") if gaps else ""}

    def analysis_rfe(self, n_features=5, step=1):
        from sklearn.feature_selection import RFE
        from sklearn.linear_model import LinearRegression, LogisticRegression
        num, X, gaps = self._numeric_matrix()
        task, yv = self._target()
        n_features = max(1, min(int(n_features), len(num)))
        Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
        est = LinearRegression() if task == "regression" else LogisticRegression(
            solver="liblinear", max_iter=200)
        rfe = RFE(est, n_features_to_select=n_features, step=int(step)).fit(Xs, yv)
        rows = sorted(
            [{"feature": f, "rank": int(rfe.ranking_[i]), "selected": bool(rfe.support_[i])}
             for i, f in enumerate(num)], key=lambda r: r["rank"])
        return {"task": task, "n_features": n_features, "rows": rows,
                "eliminated": [r["feature"] for r in rows if not r["selected"]],
                "estimator": "linear regression" if task == "regression" else "logistic regression",
                "gaps_note": (f"{gaps} missing cell(s) median-filled for this "
                              "elimination") if gaps else ""}

    def analysis_lasso(self, alpha=None, C=1.0, seed=42):
        from sklearn.linear_model import lasso_path, LassoCV, LogisticRegression
        num, X, gaps = self._numeric_matrix()
        task, yv = self._target()
        if alpha is not None and float(alpha) <= 0:
            raise ForgeError("alpha must be a positive number: zero penalty is ordinary "
                             "regression, which selects nothing. Leave the box blank for "
                             "the cross-validated best.")
        Xs = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
        gaps_note = (f"{gaps} missing cell(s) median-filled for this fit") if gaps else ""
        if task == "regression":
            cv = LassoCV(cv=3, n_alphas=40, random_state=int(seed)).fit(Xs, yv)
            best = float(cv.alpha_)
            use = float(alpha) if alpha else best
            # lasso_path fits no intercept, so y is centered by hand (Xs is
            # already centered, so the coefficients equal an intercept fit's),
            # and the tolerance is tightened: the coordinate-descent default
            # leaves visibly unconverged coefficients on collinear features
            alphas, coefs, _ = lasso_path(Xs, yv - yv.mean(), alphas=None,
                                          n_alphas=60, tol=1e-8)
            idx = int(np.argmin(np.abs(alphas - use)))
            at = coefs[:, idx]
            rows = sorted([{"feature": f, "coef": round(float(at[i]), 4),
                            "zeroed": bool(abs(at[i]) < 1e-10)} for i, f in enumerate(num)],
                          key=lambda r: -abs(r["coef"]))
            path = {"alphas": [round(float(a), 6) for a in alphas.tolist()],
                    "coefs": {num[i]: [round(float(v), 5) for v in coefs[i].tolist()]
                              for i in range(len(num))}}
            return {"task": task, "best_alpha": round(best, 6),
                    "alpha_used": round(float(alphas[idx]), 6),
                    "rows": rows, "zeroed": [r["feature"] for r in rows if r["zeroed"]],
                    "path": path, "gaps_note": gaps_note}
        model = LogisticRegression(penalty="l1", solver="saga", max_iter=2000, C=float(C),
                                   random_state=int(seed)).fit(Xs, yv)
        co = np.abs(model.coef_).mean(axis=0)
        rows = sorted([{"feature": f, "coef": round(float(co[i]), 4),
                        "zeroed": bool(co[i] < 1e-10)} for i, f in enumerate(num)],
                      key=lambda r: -r["coef"])
        return {"task": task, "C_used": float(C), "rows": rows,
                "zeroed": [r["feature"] for r in rows if r["zeroed"]],
                "note": "classification: L1 logistic regression; smaller C = stronger penalty = more zeros",
                "gaps_note": gaps_note}

    def op_treat_outliers_bulk(self, k=1.5, action="cap"):
        """IQR treatment across every numeric X column in one pass. For drop,
        each column's fences are computed on the CURRENT data and the union
        of offending rows goes at once (sequential dropping would move every
        later column's fences mid-operation)."""
        num = self._numeric_x_cols()
        if not num:
            raise ForgeError("no numeric X columns to treat")
        details, total = [], 0
        if action == "cap":
            for c in num:
                s2 = self.df[c]
                q1, q3 = s2.quantile(0.25), s2.quantile(0.75)
                lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
                hits = int(((s2 < lo) | (s2 > hi)).sum())
                if hits:
                    self.df[c] = s2.clip(lower=lo, upper=hi)
                    details.append(f"{c}: {hits}")
                    total += hits
            if not total:
                return {"message": f"Nothing lies outside the IQR fences (k = {k}) in any numeric column"}
            shown = ", ".join(details[:6]) + (" ..." if len(details) > 6 else "")
            return {"message": f"Bulk-capped {total} value(s) across {len(details)} column(s) "
                               f"at IQR fences (k = {k}): {shown}"}
        if action == "drop":
            mask = pd.Series(False, index=self.df.index)
            for c in num:
                s2 = self.df[c]
                q1, q3 = s2.quantile(0.25), s2.quantile(0.75)
                lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
                mask = mask | ((s2 < lo) | (s2 > hi))
            before = len(self.df)
            self.df = self.df[~mask].reset_index(drop=True)
            return {"message": f"Bulk-dropped {before - len(self.df)} row(s) outside the IQR "
                               f"fences (k = {k}) of any numeric column"}
        raise ForgeError("action must be cap or drop")

    def op_group_categories(self, col, keep_top=None, min_share=None, other="Other"):
        """Collapse rare levels of a categorical column into one bucket, the
        standard preparation before encoding a high-cardinality column."""
        self._guard_y(col)
        s = self.df[col]
        if pd.api.types.is_numeric_dtype(s):
            raise ForgeError("grouping is for categorical (text) columns; numeric columns bin instead")
        vc = s.value_counts(dropna=True)
        levels = len(vc)
        if keep_top is not None:
            keep = set(vc.index[:int(keep_top)])
            rule = f"keeping the top {int(keep_top)} level(s)"
        elif min_share is not None:
            share = vc / vc.sum()
            keep = set(share[share >= float(min_share) / 100].index)
            rule = f"keeping level(s) with at least {min_share}% share"
        else:
            raise ForgeError("give either keep_top or min_share")
        collapsed = levels - len(keep)
        if collapsed <= 0:
            return {"message": f"{col}: nothing to group under that rule ({levels} level(s) all kept)"}
        self.df[col] = s.where(s.isin(keep) | s.isna(), other=other)
        return {"message": f"Grouped {collapsed} of {levels} level(s) of {col} into '{other}', "
                           f"{rule}; {len(keep) + 1} level(s) remain"}

    # ---------------- Section 3: feature extraction (M3) ----------------
    def _complete_numeric(self):
        num = self._numeric_x_cols()
        if len(num) < 2:
            raise ForgeError("extraction needs at least two numeric X columns")
        X = self.df[num].astype(float)
        gaps = int(X.isna().sum().sum())
        if gaps:
            raise ForgeError(f"extraction writes new columns into the data, and {gaps} "
                             "missing cell(s) sit in the numeric features: treat them in "
                             "Section 1 first (extraction refuses to invent values silently)")
        return num, X

    @staticmethod
    def _standardize(X):
        return (X - X.mean()) / X.std(ddof=0).replace(0, 1)

    def probe_pca(self, n=None):
        from sklearn.decomposition import PCA
        num, X = self._complete_numeric()
        pca = PCA().fit(self._standardize(X))
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        k_show = min(int(n), len(num)) if n else len(num)
        loadings = [{"feature": f,
                     **{f"PC{j + 1}": round(float(pca.components_[j][i]), 3)
                        for j in range(k_show)}}
                    for i, f in enumerate(num)]
        cum_at_n = round(100 * float(cum[k_show - 1]), 2)
        # feature contributions: each feature's absolute loadings across the
        # chosen components, weighted by how much variance each component
        # explains, normalized to 100. The PCA-as-a-filter reading: features
        # contributing least to the components that matter carry the least
        # structure, and are candidates to drop, no Y needed.
        raw = [float(sum(abs(pca.components_[j][i]) * evr[j] for j in range(k_show)))
               for i in range(len(num))]
        total = sum(raw) or 1.0
        contributions = sorted(
            [{"feature": num[i], "contribution_pct": round(100 * raw[i] / total, 2)}
             for i in range(len(num))], key=lambda r: -r["contribution_pct"])
        return {"components": [{"pc": f"PC{i + 1}", "var_pct": round(100 * float(evr[i]), 2),
                                "cum_pct": round(100 * float(cum[i]), 2)}
                               for i in range(k_show)],
                "loadings": loadings, "n_features": len(num), "n_shown": k_show,
                "cum_at_n": cum_at_n, "contributions": contributions}

    def op_pca(self, n=2, action="append"):
        from sklearn.decomposition import PCA
        num, X = self._complete_numeric()
        n = max(1, min(int(n), len(num)))
        pca = PCA(n_components=n).fit(self._standardize(X))
        scores = pca.transform(self._standardize(X))
        for j in range(n):
            self.df[f"PC{j + 1}"] = scores[:, j]
        cum = float(np.sum(pca.explained_variance_ratio_))
        msg = (f"Added {n} principal component(s) capturing "
               f"{round(100 * cum, 1)}% of the numeric features' variance")
        if action == "replace":
            self.df = self.df.drop(columns=num)
            msg += f"; the {len(num)} source feature(s) were dropped (replace)"
        return {"message": msg}

    def probe_fa(self, n=2):
        from sklearn.decomposition import FactorAnalysis
        num, X = self._complete_numeric()
        n = max(1, min(int(n), len(num)))
        fa = FactorAnalysis(n_components=n, random_state=42).fit(self._standardize(X))
        return {"n": n,
                "loadings": [{"feature": f,
                              **{f"F{j + 1}": round(float(fa.components_[j][i]), 3)
                                 for j in range(n)}}
                             for i, f in enumerate(num)]}

    def op_fa(self, n=2, action="append"):
        from sklearn.decomposition import FactorAnalysis
        num, X = self._complete_numeric()
        n = max(1, min(int(n), len(num)))
        fa = FactorAnalysis(n_components=n, random_state=42).fit(self._standardize(X))
        scores = fa.transform(self._standardize(X))
        for j in range(n):
            self.df[f"FA{j + 1}"] = scores[:, j]
        msg = f"Added {n} factor score(s) (maximum-likelihood factor analysis, seeded)"
        if action == "replace":
            self.df = self.df.drop(columns=num)
            msg += f"; the {len(num)} source feature(s) were dropped (replace)"
        return {"message": msg}

    def probe_lda(self, n=1):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        num, X = self._complete_numeric()
        task, yv = self._target()
        if task != "classification":
            raise ForgeError("LDA needs a categorical Y (classes to discriminate); "
                             "for a numeric Y or unlabeled data, PCA is the tool")
        classes = int(pd.Series(yv).nunique())
        max_n = min(classes - 1, len(num))
        n = max(1, min(int(n), max_n))
        lda = LinearDiscriminantAnalysis(n_components=n).fit(self._standardize(X), yv)
        evr = getattr(lda, "explained_variance_ratio_", None)
        comps = [{"ld": f"LD{j + 1}",
                  "discrimination_pct": round(100 * float(evr[j]), 2) if evr is not None else None}
                 for j in range(n)]
        coefs = [{"feature": f,
                  **{f"LD{j + 1}": round(float(lda.scalings_[i][j]), 3)
                     for j in range(min(n, lda.scalings_.shape[1]))}}
                 for i, f in enumerate(num)]
        return {"classes": classes, "max_n": max_n, "n": n,
                "components": comps, "coefficients": coefs}

    def op_lda(self, n=1, action="append"):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        num, X = self._complete_numeric()
        task, yv = self._target()
        if task != "classification":
            raise ForgeError("LDA needs a categorical Y (classes to discriminate); "
                             "for a numeric Y or unlabeled data, PCA is the tool")
        classes = int(pd.Series(yv).nunique())
        max_n = min(classes - 1, len(num))
        n = max(1, min(int(n), max_n))
        lda = LinearDiscriminantAnalysis(n_components=n).fit(self._standardize(X), yv)
        scores = lda.transform(self._standardize(X))
        for j in range(n):
            self.df[f"LD{j + 1}"] = scores[:, j]
        evr = getattr(lda, "explained_variance_ratio_", None)
        msg = (f"Added {n} linear discriminant(s) (max possible here: {max_n} = "
               f"min(classes - 1, features))")
        if evr is not None:
            msg += f"; discrimination captured: {round(100 * float(np.sum(evr[:n])), 1)}%"
        if action == "replace":
            self.df = self.df.drop(columns=num)
            msg += f"; the {len(num)} source feature(s) were dropped (replace)"
        return {"message": msg}

    def probe_names(self):
        """Check every column name against the Python convention (PEP 8
        snake_case) and suggest a fix where one is needed."""
        cols = [str(c) for c in self.df.columns]
        existing = set(cols)
        proposed = set()
        items = []
        for cur in cols:
            reasons = []
            bad = sorted(set(re.findall(r"[^0-9a-zA-Z_]", cur)))
            if bad:
                shown = " ".join("space" if ch == " " else f"'{ch}'" for ch in bad)
                reasons.append(f"contains {shown}")
            if re.search(r"[A-Z]", cur):
                reasons.append("has uppercase")
            if cur and cur[0].isdigit():
                reasons.append("starts with a digit")
            if keyword.iskeyword(cur):
                reasons.append("is a Python keyword")
            if not reasons:
                continue
            s = _pythonic(cur)
            base, k = s, 2
            while s in proposed or (s in existing and s != cur):
                s = f"{base}_{k}"
                k += 1
            proposed.add(s)
            items.append({"column": cur, "reasons": ", ".join(reasons),
                          "suggestion": s, "is_y": cur == self.y})
        return {"items": items, "n_cols": len(cols), "n_ok": len(cols) - len(items)}

    def op_rename(self, mapping):
        if not mapping:
            raise ForgeError("nothing to rename")
        for old, new in mapping.items():
            if old not in self.df.columns:
                raise ForgeError(f"no column '{old}'")
            if not str(new).strip():
                raise ForgeError(f"'{old}' cannot be renamed to an empty name")
        after = [mapping.get(c, c) for c in self.df.columns]
        dupes = sorted({n for n in after if after.count(n) > 1})
        if dupes:
            raise ForgeError("renaming would create duplicate column name(s): "
                             + ", ".join(dupes))
        self.df = self.df.rename(columns=mapping)
        note = ""
        if self.y in mapping:
            self.y = mapping[self.y]
            note = f" (including Y, now '{self.y}'; a rename changes the label, never the values)"
        pairs = ", ".join(f"{o} to {n}" for o, n in mapping.items())
        return {"message": f"Renamed {len(mapping)} column(s): {pairs}{note}"}

    def apply_recipe(self, text):
        """Import a previously exported recipe and execute it against the
        currently loaded dataset: the start-where-I-left-off mechanism."""
        try:
            spec = json.loads(text)
        except Exception as e:  # noqa: BLE001
            raise ForgeError(f"that file is not readable JSON: {e}")
        if spec.get("tool") != "VedaForge":
            raise ForgeError("that file is not a VedaForge recipe (missing the tool marker)")
        mode = spec.get("mode", "unsupervised")
        y = spec.get("y")
        if y is not None and y not in self.df.columns:
            raise ForgeError(f"the recipe expects a Y column '{y}' which this dataset "
                             "does not have: is this the right dataset for this recipe?")
        info = self.set_mode(mode, y)
        steps = spec.get("steps", [])
        applied = 0
        failure = ""
        for st in steps:
            try:
                self.apply(st.get("op", "?"), st.get("params", {}))
                applied += 1
            except Exception as e:  # noqa: BLE001
                failure = f"step {applied + 1} ({st.get('op', '?')}) failed: {e}"
                break
        return {"applied": applied, "total": len(steps), "failure": failure,
                "mode_note": info.get("note", ""),
                "message": (f"Recipe executed: {applied} of {len(steps)} step(s) applied"
                            + (f"; stopped at {failure}" if failure else ""))}

    # ---------------- undo / replay ----------------
    def undo(self):
        if not self.recipe:
            raise ForgeError("nothing to undo")
        removed = self.recipe.pop()
        self._replay()
        return {"message": f"Undid: {removed['op']}", "summary": self.summary()}

    def _replay(self):
        steps = self.recipe
        self.df = self.original.copy()
        self.y = self.y0
        if self.y is not None:
            self.df = self.df[self.df[self.y].notna()].reset_index(drop=True)
        self.recipe = []
        for st in steps:
            self.apply(st["op"], st["params"], _replaying=True)
            self.recipe.append(st)

    # ---------------- reporting ----------------
    def summary(self):
        cols = []
        for c in self.df.columns:
            s = self.df[c]
            info = {"name": c, "missing": int(s.isna().sum()),
                    "distinct": int(s.nunique(dropna=True)),
                    "is_y": c == self.y}
            if pd.api.types.is_numeric_dtype(s):
                info["kind"] = "numeric"
                clean = s.dropna()
                if len(clean):
                    info.update(mean=round(float(clean.mean()), 4),
                                median=round(float(clean.median()), 4),
                                min=round(float(clean.min()), 4),
                                max=round(float(clean.max()), 4),
                                skew=round(float(clean.skew()), 3) if len(clean) > 2 else 0)
            elif pd.api.types.is_bool_dtype(s):
                info["kind"] = "boolean"
            else:
                info["kind"] = "text"
            cols.append(info)
        return {"name": self.name, "rows": int(len(self.df)),
                "cols": int(self.df.shape[1]),
                "mode": self.mode, "y": self.y,
                "duplicates": int(self.df.duplicated().sum()),
                "missing_cells": int(self.df.isna().sum().sum()),
                "columns": cols, "steps": len(self.recipe),
                "load_notes": self.load_notes}

    def levels(self, col, max_n=20):
        s = self.df[col]
        vc = s.value_counts(dropna=True)
        return {"col": col, "n": int(s.nunique(dropna=True)),
                "values": [str(v) for v in vc.index[:max_n]]}

    def preview(self, n=8):
        head = self.df.head(n)
        return {"columns": list(head.columns),
                "rows": [[("" if pd.isna(v) else str(v)) for v in row]
                         for row in head.itertuples(index=False)]}

    def recipe_readable(self):
        lines = []
        if self.mode == "supervised":
            lines.append(f"Mode: supervised, Y = {self.y} (rows with missing Y dropped at declaration)")
        else:
            lines.append("Mode: unsupervised")
        for i, st in enumerate(self.recipe, 1):
            lines.append(f"{i}. {st['op']}  {json.dumps(st['params'])}")
        return lines

    def export_csv(self):
        return self.df.to_csv(index=False)

    def export_recipe(self):
        return json.dumps({"tool": "VedaForge", "version": 1, "dataset": self.name,
                           "mode": self.mode, "y": self.y0, "steps": self.recipe}, indent=1)

FORGE = Forge()


# ---------------- bridge surface (JSON strings in and out) ----------------
def _json_clean(o):
    """NaN and infinity are valid in Python but ILLEGAL in JSON; one stray
    NaN (a constant column's correlation, say) would make the browser's
    parser throw and the result vanish silently. Scrub to null."""
    if isinstance(o, dict):
        return {k: _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _ok(payload):
    payload["ok"] = True
    return json.dumps(_json_clean(payload))


def _err(e):
    return json.dumps({"ok": False, "error": str(e)})


def forge_load(text, name):
    try:
        return _ok({"summary": FORGE.load_csv(text, name)})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_set_mode(mode, y=None):
    try:
        return _ok(FORGE.set_mode(mode, y if y else None))
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_apply(op_json):
    try:
        spec = json.loads(op_json)
        result = FORGE.apply(spec["op"], spec.get("params", {}))
        return _ok({"result": result, "summary": FORGE.summary(),
                    "recipe": FORGE.recipe_readable()})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_undo():
    try:
        result = FORGE.undo()
        return _ok({"result": result, "summary": FORGE.summary(),
                    "recipe": FORGE.recipe_readable()})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_state():
    try:
        return _ok({"summary": FORGE.summary(), "recipe": FORGE.recipe_readable(),
                    "preview": FORGE.preview()})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_levels(col):
    try:
        return _ok(FORGE.levels(col))
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_export(what):
    try:
        if what == "csv":
            return _ok({"text": FORGE.export_csv(),
                        "filename": (FORGE.name.rsplit(".", 1)[0] or "data") + "-clean.csv"})
        if what == "recipe":
            return _ok({"text": FORGE.export_recipe(),
                        "filename": (FORGE.name.rsplit(".", 1)[0] or "data") + "-recipe.json"})
        raise ForgeError("what must be csv or recipe")
    except Exception as e:  # noqa: BLE001
        return _err(e)

def _analysis(fn, **kw):
    try:
        return _ok({"result": fn(**kw)})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def forge_importance(seed=42):
    return _analysis(FORGE.analysis_importance, seed=seed)


def forge_vif():
    return _analysis(FORGE.analysis_vif)


def forge_filter(corr_threshold=0.8):
    return _analysis(FORGE.analysis_filter, corr_threshold=float(corr_threshold))


def forge_selectk(k=5, score="f"):
    return _analysis(FORGE.analysis_selectk, k=int(k), score=score)


def forge_rfe(n_features=5, step=1):
    return _analysis(FORGE.analysis_rfe, n_features=int(n_features), step=int(step))


def forge_lasso(alpha=-1.0, C=1.0):
    # a negative alpha is the "blank box" sentinel: use the cross-validated
    # best. Zero and below-zero typed values are refused by the analysis.
    a = float(alpha)
    return _analysis(FORGE.analysis_lasso, alpha=(None if a < 0 else a), C=float(C))


def forge_cast_probe(col):
    return _analysis(FORGE.probe_cast, col=col)


def forge_probe_names():
    return _analysis(FORGE.probe_names)


def forge_pca_probe(n=0):
    return _analysis(FORGE.probe_pca, n=(int(n) or None))


def forge_fa_probe(n=2):
    return _analysis(FORGE.probe_fa, n=int(n))


def forge_lda_probe(n=1):
    return _analysis(FORGE.probe_lda, n=int(n))


def forge_apply_recipe(text):
    try:
        result = FORGE.apply_recipe(text)
        return _ok({"result": result, "summary": FORGE.summary(),
                    "recipe": FORGE.recipe_readable()})
    except Exception as e:  # noqa: BLE001
        return _err(e)
