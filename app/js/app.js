/* VedaForge workbench UI (M1: load, mode + Y rules, Section 1 cleaning,
   recipe with undo, exports). The Python engine does the data work; this
   file only collects parameters and renders results. */
(function () {
  "use strict";

  var B = window.ForgeBridge;
  var summary = null;

  function el(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  // ---------------- boot ----------------
  async function ensureBooted() {
    if (B.ready()) return true;
    el("boot-overlay").style.display = "flex";
    try {
      await B.boot(function (msg) { el("boot-status").textContent = msg; });
      el("boot-overlay").style.display = "none";
      return true;
    } catch (e) {
      el("boot-status").innerHTML = "<span class='warn-note'>" + esc(e.message) + "</span>";
      return false;
    }
  }

  // ---------------- loading data ----------------
  async function loadCsvText(text, name) {
    if (!(await ensureBooted())) return;
    var out = B.call("forge_load", text, name);
    if (!out.ok) { alert(out.error); return; }
    summary = out.summary;
    showModeDialog();
  }

  function loadFile(file) {
    var ext = file.name.split(".").pop().toLowerCase();
    if (ext === "csv" || ext === "txt") {
      var r = new FileReader();
      r.onload = function () { loadCsvText(r.result, file.name); };
      r.readAsText(file);
    } else if (ext === "xlsx" || ext === "xls") {
      var r2 = new FileReader();
      r2.onload = function () {
        try {
          var wb = XLSX.read(r2.result, { type: "array" });
          var csv = XLSX.utils.sheet_to_csv(wb.Sheets[wb.SheetNames[0]]);
          loadCsvText(csv, file.name);
        } catch (e) { alert("Could not read this Excel file.\n\n" + e.message); }
      };
      r2.readAsArrayBuffer(file);
    } else {
      alert("Unsupported file type '." + ext + "'. VedaForge reads .csv and .xlsx files.");
    }
  }

  // ---------------- mode dialog (supervised / unsupervised) ----------------
  function showModeDialog() {
    var numAndText = summary.columns.map(function (c) { return c.name; });
    el("mode-y-select").innerHTML = numAndText.map(function (n) {
      return "<option>" + esc(n) + "</option>";
    }).join("");
    el("mode-dialog-mask").classList.add("open");
  }

  var yConsent = { given: false, forY: "" };
  function confirmMode() {
    var mode = document.querySelector("input[name='vf-mode']:checked").value;
    var y = mode === "supervised" ? el("mode-y-select").value : "";
    if (mode === "supervised") {
      var yCol = summary.columns.filter(function (c) { return c.name === y; })[0];
      var missing = yCol ? yCol.missing : 0;
      if (missing > 0 && !(yConsent.given && yConsent.forY === y)) {
        yConsent = { given: true, forY: y };
        el("mode-note").innerHTML = "<div class='warn-note' style='margin-top:10px'>Y ('" + esc(y) + "') has " +
          missing + " missing value(s). Going ahead, those rows will be dropped, because Y is never imputed: " +
          "inventing the answer column would corrupt every model trained on it. Press <strong>Next: drop and continue</strong> to accept, or pick a different Y.</div>";
        el("btn-mode-ok").textContent = "Next: drop " + missing + " row(s) and continue";
        return;
      }
    }
    var out = B.call("forge_set_mode", mode, y);
    if (!out.ok) { el("mode-note").innerHTML = "<span class='warn-note'>" + esc(out.error) + "</span>"; return; }
    el("mode-dialog-mask").classList.remove("open");
    el("btn-mode-ok").textContent = "Continue";
    el("mode-note").innerHTML = "";
    yConsent = { given: false, forY: "" };
    summary = out.summary;
    el("landing").style.display = "none";
    el("bench").style.display = "";
    el("btn-export-csv").style.display = "";
    el("btn-export-recipe").style.display = "";
    el("btn-import-recipe").style.display = "";
    if (out.note) log(out.note, true);
    refresh();
  }

  // ---------------- state refresh ----------------
  function refresh() {
    var st = B.call("forge_state");
    if (!st.ok) { alert(st.error); return; }
    summary = st.summary;
    renderTiles();
    renderColumns();
    renderPreview(st.preview);
    renderRecipe(st.recipe);
    populateSelectors();
    el("ds-name").textContent = summary.name + " · " + summary.rows + " rows · " +
      (summary.mode === "supervised" ? "supervised (Y = " + summary.y + ")" : "unsupervised");
  }

  function renderTiles() {
    var t = [
      { v: summary.rows.toLocaleString(), l: "rows" },
      { v: summary.cols, l: "columns" },
      { v: summary.missing_cells, l: "missing cells" },
      { v: summary.duplicates, l: "duplicate rows" },
      { v: summary.steps, l: "recipe steps" }
    ];
    el("tiles").innerHTML = t.map(function (x) {
      return "<div class='stat-tile'><div class='v'>" + x.v + "</div><div class='l'>" + x.l + "</div></div>";
    }).join("");
  }

  function renderColumns() {
    var html = "<table class='cols-table'><tr><th>column</th><th>kind</th><th>missing</th><th>distinct</th><th>center</th><th>skew</th></tr>";
    summary.columns.forEach(function (c) {
      html += "<tr" + (c.is_y ? " class='y-row'" : "") + "><td>" + esc(c.name) + (c.is_y ? " <span class='y-tag'>Y</span>" : "") + "</td>" +
        "<td><span class='badge " + (c.kind === "numeric" ? "" : c.kind === "text" ? "b-cat" : "b-dt") + "'>" + c.kind + "</span></td>" +
        "<td" + (c.missing ? " class='warn-cell'" : "") + ">" + c.missing + "</td>" +
        "<td>" + c.distinct + "</td>" +
        "<td>" + (c.kind === "numeric" && c.mean !== undefined ? "mean " + c.mean + " · med " + c.median : "") + "</td>" +
        "<td>" + (c.skew !== undefined ? c.skew : "") + "</td></tr>";
    });
    el("cols-body").innerHTML = html + "</table>";
    if (summary.load_notes && summary.load_notes.length) {
      el("cols-body").innerHTML += "<div class='muted-note'>" + summary.load_notes.map(esc).join("<br>") + "</div>";
    }
  }

  function renderPreview(p) {
    var html = "<table class='cols-table preview'><tr>" + p.columns.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr>";
    p.rows.forEach(function (r) {
      html += "<tr>" + r.map(function (v) { return "<td>" + esc(v) + "</td>"; }).join("") + "</tr>";
    });
    el("preview-body").innerHTML = html + "</table>";
  }

  function renderRecipe(lines) {
    el("recipe-body").innerHTML = lines.map(function (l, i) {
      return "<div class='recipe-line'>" + esc(l) + "</div>";
    }).join("") || "<div class='muted-note'>No steps yet.</div>";
    el("btn-undo").disabled = summary.steps === 0;
  }

  var LOG_MAX = 6;
  function log(msg, important) {
    var box = el("op-log");
    var div = document.createElement("div");
    div.className = "log-line" + (important ? " log-hl" : "");
    div.textContent = msg;
    box.prepend(div);
    while (box.children.length > LOG_MAX) box.removeChild(box.lastChild);
  }

  // ---------------- op plumbing ----------------
  function applyOp(op, params) {
    var out = B.call("forge_apply", JSON.stringify({ op: op, params: params }));
    if (!out.ok) { log("Refused: " + out.error, true); return; }
    summary = out.summary;
    log(out.result.message);
    refresh();
  }

  function colsBy(kind, includeY) {
    return summary.columns.filter(function (c) {
      if (!includeY && c.is_y) return false;
      return !kind || c.kind === kind;
    }).map(function (c) { return c.name; });
  }

  function options(list) {
    if (!list.length) {
      return "<option value='' disabled selected>(no eligible columns)</option>";
    }
    return list.map(function (n) { return "<option>" + esc(n) + "</option>"; }).join("");
  }

  function populateSelectors() {
    el("mi-col").innerHTML = options(colsBy(null, false));
    el("mi-drop-col").innerHTML = "<option value=''>any column</option>" + options(colsBy(null, false));
    el("ot-col").innerHTML = options(colsBy("numeric", false));
    el("tr-col").innerHTML = options(colsBy("numeric", false));
    el("bin-col").innerHTML = options(colsBy("numeric", false));
    el("enc-col").innerHTML = options(colsBy("text", false));
    el("dp-col").innerHTML = options(colsBy("text", false));
    el("dc-cols").innerHTML = options(colsBy(null, false));
    el("tc-col").innerHTML = options(colsBy("text", true));
    el("gr-col").innerHTML = options(colsBy("text", false));
    el("rn-col").innerHTML = options(colsBy(null, true));
  }

  // ---------------- section tabs ----------------
  function showPanel(which) {
    document.querySelectorAll(".op-panel").forEach(function (p) { p.style.display = "none"; });
    document.querySelectorAll(".tab-btn").forEach(function (b) { b.classList.remove("active"); });
    el("panel-" + which).style.display = "";
    document.querySelector(".tab-btn[data-panel='" + which + "']").classList.add("active");
  }

  // ---------------- Section 2: select features (M2) ----------------
  function busyThen(outId, label, fn) {
    el("busy-label").textContent = label + " The page may pause; the spinner keeps moving while it works.";
    el("busy-overlay").style.display = "flex";
    if (outId) el(outId).innerHTML = "";
    setTimeout(function () {
      try { fn(); }
      catch (e) {
        console.error("VedaForge computation error:", e);
        if (outId) el(outId).innerHTML = "<div class='warn-note'>Computation failed: " +
          esc(e && e.message ? e.message : String(e)) + ". The browser console (F12) has the full detail.</div>";
      }
      finally { el("busy-overlay").style.display = "none"; }
    }, 90);
  }
  function secTable(headers, rows) {
    return "<table class='cols-table'><tr>" + headers.map(function (h) { return "<th>" + h + "</th>"; }).join("") + "</tr>" +
      rows.join("") + "</table>";
  }
  function dropBtn(col, reason) {
    return "<button class='btn mini-drop' data-col='" + esc(col) + "' data-reason='" + esc(reason) + "'>drop</button>";
  }
  function wireDrops(container, after) {
    container.querySelectorAll(".mini-drop").forEach(function (b) {
      b.addEventListener("click", function () {
        applyOp("drop_columns", { cols: [b.getAttribute("data-col")], reason: b.getAttribute("data-reason") });
        if (after) after();
      });
    });
  }

  function num(v) { return (v === null || v === undefined) ? "n/a" : v; }
  function runImportance() {
    var out = B.call("forge_importance", 42);
    if (!out.ok) { el("imp-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    var rows = r.rows.map(function (x) {
      return "<tr><td>" + esc(x.feature) + "</td><td>" + num(x.corr_y) + "</td><td>" + num(x.f_score) + "</td><td>" + num(x.mutual_info) +
        "</td><td>" + num(x.rf_importance) + "</td><td>" + num(x.permutation) + "</td><td>" + num(x.lasso) +
        "</td><td><strong>" + x.avg_rank + "</strong></td></tr>";
    });
    el("imp-out").innerHTML = secTable(["feature", "corr with Y", "F score", "mutual info", "RF importance", "permutation", "|lasso coef|", "avg rank"], rows) +
      "<div class='muted-note'>" + esc(r.lasso_note) +
      (r.corr_note ? " · " + esc(r.corr_note) : "") + (r.gaps_note ? " · " + esc(r.gaps_note) : "") +
      " · Permutation importance is the honest one of the tree pair: impurity importance favors high-cardinality features, permutation measures what actually breaks when a feature is shuffled.</div>";
  }

  function runVif() {
    var out = B.call("forge_vif");
    if (!out.ok) { el("vif-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var thr = parseFloat(el("vif-custom").value) || parseFloat(el("vif-thresh").value);
    var anyAbove = false;
    var rows = out.result.rows.map(function (x) {
      var v = x.vif === null ? "infinite" : x.vif;
      var above = x.vif === null || x.vif > thr;
      if (above) anyAbove = true;
      return "<tr" + (above ? " class='vif-hot'" : "") + "><td>" + esc(x.feature) + "</td><td>" + v + "</td><td>" + x.r2 + "</td><td>" +
        (above ? dropBtn(x.feature, "VIF " + v + " > threshold " + thr) : "under threshold") + "</td></tr>";
    });
    el("vif-out").innerHTML = secTable(["feature", "VIF", "R² vs the others", "action"], rows) +
      "<div class='muted-note'>" + (anyAbove
        ? "Drop the top offender and the board recomputes itself: one variable at a time, because every drop changes everyone else's VIF."
        : "Everything sits under your threshold of " + thr + ": the multicollinearity round is done.") +
      (out.result.gaps_note ? " · " + esc(out.result.gaps_note) : "") + "</div>";
    wireDrops(el("vif-out"), runVif);
  }

  function runFilter() {
    var out = B.call("forge_filter", parseFloat(el("fl-thresh").value) || 0.8);
    if (!out.ok) { el("fl-pairs").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    el("fl-pairs").innerHTML = r.pairs.length
      ? secTable(["pair", "r", "corr with Y", "action"], r.pairs.map(function (x) {
          var cy = x.a_corr_y !== undefined ? x.a + ": " + x.a_corr_y + " · " + x.b + ": " + x.b_corr_y : "";
          var act = dropBtn(x.a, "high correlation with " + x.b + " (r = " + x.r + ")") + " " +
                    dropBtn(x.b, "high correlation with " + x.a + " (r = " + x.r + ")");
          if (x.suggest_drop) act += " <span class='muted-note'>suggest: " + esc(x.suggest_drop) + "</span>";
          return "<tr><td>" + esc(x.a) + " ~ " + esc(x.b) + "</td><td>" + x.r + "</td><td>" + cy + "</td><td>" + act + "</td></tr>";
        }))
      : "<div class='muted-note'>No pair correlates beyond the threshold.</div>";
    if (r.y_note) el("fl-pairs").innerHTML += "<div class='muted-note'>" + esc(r.y_note) + "</div>";
    el("fl-var").innerHTML = secTable(["feature", "std", "CV (sd / |mean|)", "variance (min-max scaled)", "action"], r.variance.map(function (x) {
      return "<tr><td>" + esc(x.feature) + "</td><td>" + x.std + "</td><td>" + (x.cv === null ? "n/a (mean 0)" : x.cv) + "</td><td>" + x.scaled_var + "</td><td>" +
        dropBtn(x.feature, "low variation (scaled variance " + x.scaled_var + (x.cv !== null ? ", CV " + x.cv : "") + ")") + "</td></tr>";
    })) + "<div class='muted-note'>The coefficient of variation reads spread relative to the mean: a CV near zero says the column barely moves compared to its own level, whichever units it lives in.</div>";
    wireDrops(el("fl-pairs"), runFilter);
    wireDrops(el("fl-var"), runFilter);
  }

  function runSelectK() {
    var out = B.call("forge_selectk", parseInt(el("sk-k").value, 10) || 5, el("sk-score").value);
    if (!out.ok) { el("sk-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    el("sk-out").innerHTML = secTable(["feature", r.score, "verdict"], r.rows.map(function (x) {
      return "<tr" + (x.selected ? "" : " class='vif-hot'") + "><td>" + esc(x.feature) + "</td><td>" + x.score + "</td><td>" +
        (x.selected ? "keep (top " + r.k + ")" : "unselected") + "</td></tr>";
    })) + (r.gaps_note ? "<div class='muted-note'>" + esc(r.gaps_note) + "</div>" : "")
      + (r.unselected.length
      ? "<div class='rel-controls'><button class='btn' id='sk-dropall'>Drop the " + r.unselected.length + " unselected</button></div>"
      : "");
    var btn = el("sk-dropall");
    if (btn) btn.addEventListener("click", function () {
      applyOp("drop_columns", { cols: r.unselected, reason: "below top " + r.k + " by " + r.score });
      runSelectK();
    });
  }

  function runRfe() {
    var out = B.call("forge_rfe", parseInt(el("rfe-n").value, 10) || 5, 1);
    if (!out.ok) { el("rfe-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    el("rfe-out").innerHTML = secTable(["rank", "feature", "verdict"], r.rows.map(function (x) {
      return "<tr" + (x.selected ? "" : " class='vif-hot'") + "><td>" + x.rank + "</td><td>" + esc(x.feature) + "</td><td>" +
        (x.selected ? "kept" : "eliminated in round " + (x.rank - 1)) + "</td></tr>";
    })) + "<div class='muted-note'>Estimator: " + esc(r.estimator) + " on standardized features." +
      (r.gaps_note ? " · " + esc(r.gaps_note) : "") + "</div>" +
      (r.eliminated.length
        ? "<div class='rel-controls'><button class='btn' id='rfe-dropall'>Drop the " + r.eliminated.length + " eliminated</button></div>"
        : "");
    var btn = el("rfe-dropall");
    if (btn) btn.addEventListener("click", function () {
      applyOp("drop_columns", { cols: r.eliminated, reason: "eliminated by RFE keeping " + r.n_features });
      runRfe();
    });
  }

  function lassoPathSvg(path, zeroedAlpha) {
    var feats = Object.keys(path.coefs);
    var alphas = path.alphas;
    var w = 560, h = 240, padL = 46, padR = 120, padT = 10, padB = 30;
    var la = alphas.map(function (a) { return Math.log10(a); });
    var lmin = Math.min.apply(null, la), lmax = Math.max.apply(null, la);
    var cmax = 0;
    feats.forEach(function (f) { path.coefs[f].forEach(function (v) { cmax = Math.max(cmax, Math.abs(v)); }); });
    if (!cmax) cmax = 1;
    function X(l) { return padL + (lmax - l) / (lmax - lmin) * (w - padL - padR); }
    function Y(v) { return padT + (cmax - v) / (2 * cmax) * (h - padT - padB); }
    var colors = ["#e8792b", "#4f9cf0", "#4caf7d", "#d96b5b", "#b58ee0", "#d9a13b", "#7ac7d6", "#a3b34a"];
    var svg = "<svg viewBox='0 0 " + w + " " + h + "' xmlns='http://www.w3.org/2000/svg'>";
    svg += "<line class='chart-axis' x1='" + padL + "' y1='" + Y(0) + "' x2='" + (w - padR) + "' y2='" + Y(0) + "'/>";
    feats.forEach(function (f, fi) {
      var pts = la.map(function (l, i) { return X(l).toFixed(1) + "," + Y(path.coefs[f][i]).toFixed(1); }).join(" ");
      var col = colors[fi % colors.length];
      svg += "<polyline fill='none' stroke='" + col + "' stroke-width='1.6' points='" + pts + "'><title>" + esc(f) + "</title></polyline>";
      svg += "<text x='" + (w - padR + 6) + "' y='" + (Y(path.coefs[f][la.length - 1]) + 3 + fi * 2) + "' font-size='10' fill='" + col + "'>" + esc(f.length > 15 ? f.slice(0, 14) + "…" : f) + "</text>";
    });
    svg += "<text x='" + padL + "' y='" + (h - 8) + "' font-size='10' fill='currentColor' opacity='0.6'>strong penalty (features die)</text>";
    svg += "<text x='" + (w - padR) + "' y='" + (h - 8) + "' font-size='10' text-anchor='end' fill='currentColor' opacity='0.6'>weak penalty</text>";
    return svg + "</svg>";
  }

  function runLasso() {
    var raw = el("lasso-alpha").value.trim();
    var alpha = raw === "" ? -1 : parseFloat(raw);
    if (raw !== "" && (isNaN(alpha) || alpha <= 0)) {
      el("lasso-out").innerHTML = "<div class='warn-note'>Alpha must be a positive number: " +
        "zero penalty is ordinary regression, which selects nothing. Leave the box blank for the CV best.</div>";
      return;
    }
    var out = B.call("forge_lasso", alpha, 1.0);
    if (!out.ok) { el("lasso-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    var html = secTable(["feature", "coefficient (standardized)", "verdict"], r.rows.map(function (x) {
      return "<tr" + (x.zeroed ? " class='vif-hot'" : "") + "><td>" + esc(x.feature) + "</td><td>" + x.coef + "</td><td>" +
        (x.zeroed ? "zeroed by the penalty" : "survives") + "</td></tr>";
    }));
    if (r.task === "regression") {
      html = "<div class='muted-note'>Cross-validated best alpha = " + r.best_alpha + "; showing alpha = " + r.alpha_used +
        " (type a value to explore, blank uses the CV best).</div>" + html +
        "<div class='lasso-plot'>" + lassoPathSvg(r.path) + "</div>" +
        "<div class='muted-note'>The regularization path: each line is one feature's coefficient as the penalty strengthens right to left; where a line hits zero, Lasso has dropped that feature. This picture IS the argument for why L1 selects and L2 never does.</div>";
    } else {
      html = "<div class='muted-note'>" + esc(r.note) + "</div>" + html;
    }
    if (r.gaps_note) {
      html += "<div class='muted-note'>" + esc(r.gaps_note) + "</div>";
    }
    if (r.zeroed.length) {
      html += "<div class='rel-controls'><button class='btn' id='lasso-dropall'>Drop the " + r.zeroed.length + " zeroed</button></div>";
    }
    el("lasso-out").innerHTML = html;
    var btn = el("lasso-dropall");
    if (btn) btn.addEventListener("click", function () {
      applyOp("drop_columns", { cols: r.zeroed, reason: "zeroed by Lasso (alpha " + (r.alpha_used || r.C_used) + ")" });
      runLasso();
    });
  }

  function runLdaProbe() {
    var out = B.call("forge_lda_probe", parseInt(el("lda-n").value, 10) || 1);
    if (!out.ok) { el("lda-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    var comp = secTable(["discriminant", "discrimination captured %"], r.components.map(function (c) {
      return "<tr><td>" + c.ld + "</td><td>" + (c.discrimination_pct === null ? "n/a" : c.discrimination_pct) + "</td></tr>";
    }));
    var keys = Object.keys(r.coefficients[0]).filter(function (k) { return k !== "feature"; });
    var coefs = secTable(["feature"].concat(keys), r.coefficients.map(function (l) {
      return "<tr><td>" + esc(l.feature) + "</td>" + keys.map(function (k) { return "<td>" + l[k] + "</td>"; }).join("") + "</tr>";
    }));
    el("lda-out").innerHTML = "<div class='muted-note'>" + r.classes + " classes in Y, so at most " + r.max_n +
      " discriminant(s) exist (classes minus one).</div>" +
      "<h5 style='margin-top:12px'>What would be appended</h5>" + comp +
      "<h5 style='margin-top:12px'>Coefficients (each discriminant as a recipe of the features)</h5>" + coefs;
  }

  // ---------------- type casting ----------------
  function runCastProbe() {
    var col = el("tc-col").value;
    var out = B.call("forge_cast_probe", col);
    if (!out.ok) { el("tc-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; el("tc-cast").style.display = "none"; return; }
    var r = out.result;
    if (r.already_numeric) { el("tc-out").innerHTML = "<div class='muted-note'>" + esc(r.message) + "</div>"; el("tc-cast").style.display = "none"; return; }
    var html = "<div class='muted-note'>" + r.plain_ok + " of " + r.n + " values parse as numbers as-is; " +
      r.extract_ok + " would parse after extracting the number.</div>";
    if (r.blockers.length) {
      html += "<h5 style='margin-top:12px'>What is in the way</h5>" +
        secTable(["value", "occurrences"], r.blockers.map(function (b) {
          return "<tr><td>" + esc(b.value) + "</td><td>" + b.count + "</td></tr>";
        }));
    }
    if (r.preview.length) {
      html += "<h5 style='margin-top:12px'>What the cast would do</h5>" +
        secTable(["before", "after"], r.preview.map(function (p2) {
          return "<tr><td>" + esc(p2.before) + "</td><td>" + p2.after + "</td></tr>";
        }));
    }
    if (r.multi_number > 0) {
      html += "<div class='warn-note' style='margin-top:8px'>" + r.multi_number + " value(s) contain more than one number (e.g. '" +
        esc(r.multi_example) + "'): the cast keeps the FIRST. If both numbers matter (a range), consider whether that is the meaning you want.</div>";
    }
    if (r.still_failing.length) {
      html += "<div class='warn-note' style='margin-top:8px'>Values with no readable number will become missing: " +
        r.still_failing.map(function (v) { return "'" + esc(v) + "'"; }).join(", ") + "</div>";
    }
    el("tc-out").innerHTML = html;
    el("tc-cast").style.display = "";
  }

  // ---------------- column renaming ----------------
  function runNameCheck() {
    var out = B.call("forge_probe_names");
    if (!out.ok) { el("rn-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    el("rn-all").style.display = r.items.length ? "" : "none";
    if (!r.items.length) {
      el("rn-out").innerHTML = "<div class='muted-note'>All " + r.n_cols +
        " column names already follow the convention: nothing to rename.</div>";
      return;
    }
    var rows = r.items.map(function (x) {
      return "<tr><td>" + esc(x.column) + (x.is_y ? " <span class='y-tag'>Y</span>" : "") +
        "</td><td>" + esc(x.reasons) + "</td><td>" + esc(x.suggestion) +
        "</td><td><button class=\"btn mini-drop rn-one\" data-old=\"" + esc(x.column) +
        "\" data-new=\"" + esc(x.suggestion) + "\">rename</button></td></tr>";
    });
    el("rn-out").innerHTML = secTable(["column", "what breaks the convention", "suggested", "action"], rows) +
      "<div class='muted-note'>" + r.n_ok + " of " + r.n_cols + " columns already conform. " +
      "'Rename all suggested' applies the whole right-hand column as ONE recipe step; the per-row buttons rename one at a time.</div>";
    el("rn-out").querySelectorAll(".rn-one").forEach(function (b) {
      b.addEventListener("click", function () {
        var m = {};
        m[b.getAttribute("data-old")] = b.getAttribute("data-new");
        applyOp("rename", { mapping: m });
        runNameCheck();
      });
    });
    var mapping = {};
    r.items.forEach(function (x) { mapping[x.column] = x.suggestion; });
    el("rn-all").onclick = function () {
      applyOp("rename", { mapping: mapping });
      runNameCheck();
    };
  }

  // ---------------- Section 3: extraction (M3) ----------------
  function runPcaProbe() {
    var out = B.call("forge_pca_probe", parseInt(el("pca-n").value, 10) || 0);
    if (!out.ok) { el("pca-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    var comp = secTable(["component", "variance %", "cumulative %"], r.components.map(function (c) {
      return "<tr><td>" + c.pc + "</td><td>" + c.var_pct + "</td><td>" + c.cum_pct + "</td></tr>";
    }));
    var keys = Object.keys(r.loadings[0]).filter(function (k) { return k !== "feature"; });
    var loads = secTable(["feature"].concat(keys), r.loadings.map(function (l) {
      return "<tr><td>" + esc(l.feature) + "</td>" + keys.map(function (k) { return "<td>" + l[k] + "</td>"; }).join("") + "</tr>";
    }));
    var contrib = secTable(["feature", "contribution % (weighted |loadings| across your " + r.n_shown + " PCs)", "action"],
      r.contributions.map(function (c) {
        return "<tr><td>" + esc(c.feature) + "</td><td>" + c.contribution_pct + "</td><td>" +
          dropBtn(c.feature, "lowest PCA contribution (" + c.contribution_pct + "% across " + r.n_shown + " PCs)") + "</td></tr>";
      }));
    el("pca-out").innerHTML = "<h5 style='margin-top:12px'>Scree (" + r.n_shown + " of " + r.n_features + " possible components)</h5>" + comp +
      "<div class='muted-note'>Your " + r.n_shown + " component(s) capture " + r.cum_at_n + "% of the variance. Raise the dial and probe again to see more; extract when the cumulative satisfies you.</div>" +
      "<h5 style='margin-top:12px'>Loadings</h5>" + loads +
      "<h5 style='margin-top:12px'>Feature contributions (PCA as a filter)</h5>" + contrib +
      "<div class='muted-note'>Each feature's absolute loadings across your chosen components, weighted by the variance each component explains, summing to 100%. Features at the bottom contribute least to the structure PCA found: candidates to drop even without a Y, which is the filter-method use of PCA.</div>";
    wireDrops(el("pca-out"), function () { busyThen("pca-out", "Recomputing components...", runPcaProbe); });
  }
  function runFaProbe() {
    var out = B.call("forge_fa_probe", parseInt(el("fa-n").value, 10) || 2);
    if (!out.ok) { el("fa-out").innerHTML = "<div class='warn-note'>" + esc(out.error) + "</div>"; return; }
    var r = out.result;
    var keys = Object.keys(r.loadings[0]).filter(function (k) { return k !== "feature"; });
    el("fa-out").innerHTML = secTable(["feature"].concat(keys), r.loadings.map(function (l) {
      return "<tr><td>" + esc(l.feature) + "</td>" + keys.map(function (k) { return "<td>" + l[k] + "</td>"; }).join("") + "</tr>";
    }));
  }

  // ---------------- recipe import (start where you left off) ----------------
  function importRecipe(file) {
    var r = new FileReader();
    r.onload = function () {
      busyThen(null, "Executing the recipe against this dataset...", function () {
        var out = B.call("forge_apply_recipe", r.result);
        if (!out.ok) { log("Recipe refused: " + out.error, true); return; }
        summary = out.summary;
        var res = out.result;
        if (res.mode_note) log(res.mode_note, true);
        log(res.message, !!res.failure);
        refresh();
      });
    };
    r.readAsText(file);
  }

  // ---------------- exports ----------------
  function exportFile(what) {
    var out = B.call("forge_export", what);
    if (!out.ok) { log("Refused: " + out.error, true); return; }
    var blob = new Blob([out.text], { type: what === "csv" ? "text/csv" : "application/json" });
    if (window.showSaveFilePicker) {
      window.showSaveFilePicker({ suggestedName: out.filename })
        .then(function (h) { return h.createWritable().then(function (w) { return w.write(blob).then(function () { return w.close(); }); }); })
        .then(function () { log("Saved " + out.filename); })
        .catch(function (err) { if (err && err.name === "AbortError") return; fallbackDownload(blob, out.filename); });
    } else fallbackDownload(blob, out.filename);
  }
  function fallbackDownload(blob, fname) {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fname;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 5000);
    log("Downloaded " + fname);
  }

  // ---------------- wiring ----------------
  document.addEventListener("DOMContentLoaded", function () {
    el("btn-open").addEventListener("click", function () { el("file-input").click(); });
    el("btn-open-top").addEventListener("click", function () { el("file-input").click(); });
    el("file-input").addEventListener("change", function (e) {
      if (e.target.files && e.target.files[0]) loadFile(e.target.files[0]);
      e.target.value = "";
    });
    el("btn-demo").addEventListener("click", function () {
      if (!window.VF_DEMO_CSV) { alert("Demo data not found."); return; }
      loadCsvText(window.VF_DEMO_CSV, window.VF_DEMO_NAME);
    });
    el("btn-mode-ok").addEventListener("click", confirmMode);
    document.querySelectorAll("input[name='vf-mode']").forEach(function (r) {
      r.addEventListener("change", function () {
        el("mode-y-wrap").style.display = r.value === "supervised" && r.checked ? "" : "none";
        yConsent = { given: false, forY: "" };
        el("btn-mode-ok").textContent = "Continue";
        el("mode-note").innerHTML = "";
      });
    });
    el("mode-y-select").addEventListener("change", function () {
      yConsent = { given: false, forY: "" };
      el("btn-mode-ok").textContent = "Continue";
      el("mode-note").innerHTML = "";
    });
    el("btn-undo").addEventListener("click", function () {
      var out = B.call("forge_undo");
      if (!out.ok) { log("Refused: " + out.error, true); return; }
      summary = out.summary;
      log(out.result.message);
      refresh();
    });
    el("btn-export-csv").addEventListener("click", function () { exportFile("csv"); });
    el("btn-export-recipe").addEventListener("click", function () { exportFile("recipe"); });
    el("btn-import-recipe").addEventListener("click", function () { el("recipe-input").click(); });
    el("recipe-input").addEventListener("change", function (e) {
      if (e.target.files && e.target.files[0]) importRecipe(e.target.files[0]);
      e.target.value = "";
    });
    document.querySelectorAll(".tab-btn").forEach(function (b) {
      b.addEventListener("click", function () { showPanel(b.getAttribute("data-panel")); });
    });
    document.querySelectorAll(".sec-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll(".sec-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        var sec = b.getAttribute("data-section");
        el("tabs-clean").style.display = sec === "clean" ? "" : "none";
        el("tabs-select").style.display = sec === "select" ? "" : "none";
        el("tabs-extract").style.display = sec === "extract" ? "" : "none";
        showPanel(sec === "clean" ? "rename" : sec === "select" ? "importance" : "pca");
      });
    });
    el("otb-apply").addEventListener("click", function () {
      applyOp("treat_outliers_bulk", { k: parseFloat(el("otb-k").value), action: el("otb-action").value });
    });
    el("gr-apply").addEventListener("click", function () {
      var params = { col: el("gr-col").value, other: el("gr-other").value || "Other" };
      if (el("gr-mode").value === "top") params.keep_top = parseInt(el("gr-n").value, 10) || 5;
      else params.min_share = parseFloat(el("gr-n").value) || 5;
      applyOp("group_categories", params);
    });
    el("pca-probe").addEventListener("click", function () { busyThen("pca-out", "Computing components...", runPcaProbe); });
    el("pca-apply").addEventListener("click", function () {
      applyOp("pca", { n: parseInt(el("pca-n").value, 10) || 2, action: el("pca-action").value });
    });
    el("fa-probe").addEventListener("click", function () { busyThen("fa-out", "Fitting the factor model...", runFaProbe); });
    el("fa-apply").addEventListener("click", function () {
      applyOp("fa", { n: parseInt(el("fa-n").value, 10) || 2, action: el("fa-action").value });
    });
    el("lda-probe").addEventListener("click", function () { busyThen("lda-out", "Fitting the discriminants...", runLdaProbe); });
    el("lda-apply").addEventListener("click", function () {
      applyOp("lda", { n: parseInt(el("lda-n").value, 10) || 1, action: el("lda-action").value });
    });
    el("tc-probe").addEventListener("click", runCastProbe);
    el("tc-cast").addEventListener("click", function () {
      applyOp("cast_numeric", { col: el("tc-col").value });
      el("tc-cast").style.display = "none";
      el("tc-out").innerHTML = "";
    });
    el("rn-check").addEventListener("click", runNameCheck);
    el("rn-apply").addEventListener("click", function () {
      var nn = el("rn-new").value.trim();
      if (!nn) { log("Type the new name first", true); return; }
      var m = {};
      m[el("rn-col").value] = nn;
      applyOp("rename", { mapping: m });
      el("rn-new").value = "";
      if (el("rn-out").innerHTML) runNameCheck();
    });
    el("imp-run").addEventListener("click", function () { busyThen("imp-out", "Computing six importance lenses (forest, permutation, Lasso and friends)...", runImportance); });
    el("vif-run").addEventListener("click", function () { busyThen("vif-out", "Computing VIF for every numeric feature...", runVif); });
    el("vif-thresh").addEventListener("change", function () { if (el("vif-out").innerHTML) runVif(); });
    el("fl-run").addEventListener("click", function () { busyThen("fl-pairs", "Scanning correlation pairs and variance...", runFilter); });
    el("sk-run").addEventListener("click", function () { busyThen("sk-out", "Scoring features (mutual information takes a moment)...", runSelectK); });
    el("rfe-run").addEventListener("click", function () { busyThen("rfe-out", "Running recursive elimination...", runRfe); });
    el("lasso-run").addEventListener("click", function () { busyThen("lasso-out", "Fitting the Lasso path...", runLasso); });
    el("btn-theme").addEventListener("click", function () {
      var root = document.documentElement;
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("vf-theme", next); } catch (e) {}
    });

    // ---- outlier method explanations (owner ask: say how each works) ----
    var OT_EXPLAIN = {
      iqr: "IQR fences: take the middle half of the data (Q1 to Q3); anything below Q1 minus k times that spread, or above Q3 plus it, is treated. k = 1.5 is Tukey's convention; k = 3 touches only the extreme tail. Robust, because quartiles ignore how wild the outliers themselves are.",
      z: "z-score bounds: anything more than the chosen number of standard deviations from the mean is treated. Assumes rough normality, and the outliers themselves inflate the sd, so heavy tails make this method blind to all but the worst offenders.",
      percentile: "Percentile bounds: everything below the lower and above the upper percentile is treated, no distribution assumed. P1 to P99 means exactly 2% of values get treated, always: you choose HOW MUCH gets treated rather than a statistical definition of extreme."
    };
    function updateOtExplain() { el("ot-explain").textContent = OT_EXPLAIN[el("ot-method").value]; }
    el("ot-method").addEventListener("change", updateOtExplain);
    updateOtExplain();

    // ---- bulk imputation ----
    el("mi-bulk-num").addEventListener("click", function () {
      applyOp("impute_bulk", { scope: "numeric", method: el("mi-bulk-num-method").value });
    });
    el("mi-bulk-cat").addEventListener("click", function () {
      applyOp("impute_bulk", { scope: "text", method: "mode" });
    });

    // ---- binning label semantics ----
    el("bin-method").addEventListener("change", function () {
      el("bin-k-label").textContent = el("bin-method").value === "freq" ? "q" : "bins";
    });

    // ---- ordinal label-encoding mapping ----
    function refreshEncodeUi() {
      var isLabel = el("enc-method").value === "label";
      el("enc-cap-wrap").style.display = isLabel ? "none" : "";
      var map = el("enc-map");
      if (!isLabel) { map.style.display = "none"; map.innerHTML = ""; return; }
      var out = B.call("forge_levels", el("enc-col").value);
      if (!out.ok) { map.style.display = "none"; return; }
      if (out.n > 10) {
        map.style.display = "";
        map.innerHTML = "<span class='warn-note'>" + out.n + " unique categories is too many to code by hand: bin or group them first, then retry the encoding.</span>";
        return;
      }
      map.style.display = "";
      map.innerHTML = "<span class='muted-note'>Give each category its number (the order is yours):</span>" +
        out.values.map(function (v, i) {
          return "<label>" + esc(v) + " = <input type='number' class='enc-code' data-val='" + esc(v) + "' value='" + (i + 1) + "' style='width:58px'></label>";
        }).join("");
    }
    el("enc-method").addEventListener("change", refreshEncodeUi);
    el("enc-col").addEventListener("change", function () { if (el("enc-method").value === "label") refreshEncodeUi(); });

    // ---- missing values (grouped by the imputation-taxonomy headings) ----
    el("mi-drop-rows").addEventListener("click", function () {
      var col = el("mi-drop-col").value;
      applyOp("drop_missing_rows", col ? { cols: [col] } : {});
    });
    el("mi-drop-cols").addEventListener("click", function () {
      applyOp("drop_columns_by_missing", { threshold: parseFloat(el("mi-thresh").value) / 100 });
    });
    el("mi-apply").addEventListener("click", function () {
      var method = el("mi-method").value;
      var params = { col: el("mi-col").value, method: method };
      if (method === "constant") params.value = el("mi-const").value;
      applyOp("impute_simple", params);
    });
    el("mi-method").addEventListener("change", function () {
      el("mi-const").style.display = el("mi-method").value === "constant" ? "" : "none";
    });
    el("mi-knn").addEventListener("click", function () {
      applyOp("impute_knn", { k: parseInt(el("mi-k").value, 10) || 5, weights: el("mi-weights").value });
    });
    el("mi-iter").addEventListener("click", function () {
      applyOp("impute_iterative", { max_iter: parseInt(el("mi-maxiter").value, 10) || 10, seed: 42 });
    });

    // ---- outliers ----
    el("ot-method").addEventListener("change", function () {
      var m = el("ot-method").value;
      el("ot-k-wrap").style.display = m === "iqr" ? "" : "none";
      el("ot-t-wrap").style.display = m === "z" ? "" : "none";
      el("ot-p-wrap").style.display = m === "percentile" ? "" : "none";
    });
    el("ot-apply").addEventListener("click", function () {
      applyOp("treat_outliers", {
        col: el("ot-col").value, method: el("ot-method").value,
        k: parseFloat(el("ot-k").value), t: parseFloat(el("ot-t").value),
        lo: parseFloat(el("ot-lo").value), hi: parseFloat(el("ot-hi").value),
        action: el("ot-action").value
      });
    });

    // ---- transform ----
    el("tr-apply").addEventListener("click", function () {
      applyOp("transform", { col: el("tr-col").value, kind: el("tr-kind").value, replace: el("tr-replace").checked });
    });

    // ---- construct ----
    el("bin-apply").addEventListener("click", function () {
      var params = { col: el("bin-col").value, method: el("bin-method").value, k: parseInt(el("bin-k").value, 10) || 5 };
      var raw = el("bin-labels").value.trim();
      if (raw) params.labels = raw.split(",").map(function (x) { return x.trim(); }).filter(Boolean);
      applyOp("bin", params);
    });
    el("enc-apply").addEventListener("click", function () {
      var params = { col: el("enc-col").value, method: el("enc-method").value, cap: parseInt(el("enc-cap").value, 10) || 15, replace: el("enc-replace").checked };
      if (params.method === "label") {
        var mapping = {};
        document.querySelectorAll(".enc-code").forEach(function (inp) {
          mapping[inp.getAttribute("data-val")] = parseFloat(inp.value);
        });
        params.mapping = mapping;
      }
      applyOp("encode", params);
    });
    el("dp-apply").addEventListener("click", function () {
      applyOp("dateparts", { col: el("dp-col").value, dayfirst: el("dp-dayfirst").checked });
    });

    // ---- rows and columns ----
    el("rc-dedup").addEventListener("click", function () { applyOp("drop_duplicates", { keep: el("rc-keep").value }); });
    el("dc-apply").addEventListener("click", function () {
      var picked = Array.prototype.filter.call(el("dc-cols").options, function (o) { return o.selected; })
        .map(function (o) { return o.value; });
      if (!picked.length) { log("Pick at least one column to drop", true); return; }
      applyOp("drop_columns", { cols: picked });
    });
  });
})();
