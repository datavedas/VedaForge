# VedaForge

Most of the effort in a modeling project is spent before the model, in treating missing values, taming outliers, encoding categories and deciding which columns deserve to survive. VedaForge is a feature engineering workshop for exactly that stage. It runs real pandas, scikit-learn and statsmodels inside the browser through Pyodide, applies every operation to the actual dataframe, and records the whole session as a recipe that can be exported, imported and replayed on the next file.

The imputation section follows the taxonomy from my 2018 paper on Missing Value Imputation, from case deletion and the mean, median and mode family up to KNN and iterative imputation, each method carrying its assumptions in plain words. Around it sit type casting with a probe, capping, transforms, binning, encoding, date part extraction and categorical grouping. A set of consent rules protects the target column throughout, since imputing the answer column would corrupt every model downstream, and the app simply refuses to do it.

## Selection and extraction

Once the data is clean, the importance board ranks features by permutation importance (five seeded repeats) alongside correlation with the target, and the selection tools go deeper- an iterative VIF board for multicollinearity, recursive feature elimination, and Lasso with its regularization path plotted so the order in which coefficients die is visible. Extraction covers PCA, Factor Analysis and LDA. Every heavy computation states what it did and on which rows, and gaps that were median-filled for a computation are declared in the result rather than papered over.

The `explainers/` folder holds five short pieces on the ideas the app leans on (KNN and iterative imputation, VIF, Lasso as a selector, permutation against impurity importance, and the PCA, FA, LDA trio), written to be read next to the running app.

## Running it locally

`run-local.bat` on Windows, or from any system:

```
cd app
python -m http.server 8177
```

The first load pulls the Pyodide runtime and the scientific wheels from a CDN and the browser caches them; the data file itself never leaves the machine.

## Tests

`tests/test_engine.py` (pytest, running the same engine under CPython) checks the VIF board against statsmodels exactly, the Lasso path against a direct fit, byte-identical recipe replay including undo, the multiclass paths, and the guards on constant and all-missing columns. 

## Third-party libraries

SheetJS (Apache-2.0) is vendored for Excel reading; Pyodide and the wheels come from their CDNs, version-pinned.

## History

VedaForge was built offline as part of the DataVedas projects wall and imported to GitHub in July 2026. It is the middle leg of a trilogy- VedaProfile reads a dataset, VedaForge repairs and shapes it, and VedaML models it.

## License

MIT. See LICENSE.
