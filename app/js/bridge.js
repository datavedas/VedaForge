/* VedaForge bridge: boots Pyodide (CPython in WebAssembly), loads the real
   pandas and scikit-learn, injects py/forge.py, and exposes call().
   The dataset never leaves the browser; the runtime and libraries are
   fetched once from the CDN and cached by the browser afterward. */
window.ForgeBridge = (function () {
  "use strict";
  var pyodide = null;

  async function boot(onStatus) {
    onStatus("Loading the Python runtime (WebAssembly). First visit fetches it once; afterward it comes from cache...");
    pyodide = await loadPyodide({ indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/" });
    onStatus("Loading pandas, numpy and scikit-learn (the real libraries, a few tens of MB, one time)...");
    await pyodide.loadPackage(["numpy", "pandas", "scikit-learn"]);
    onStatus("Starting the VedaForge engine...");
    var resp = await fetch("py/forge.py?v=" + Date.now()); // cache-buster: always run the current engine
    if (!resp.ok) throw new Error("could not fetch py/forge.py (" + resp.status + "). VedaForge must be served over http; use run-local.bat or the hosted copy.");
    var code = await resp.text();
    pyodide.runPython(code);
    onStatus("Ready.");
    return true;
  }

  /* Call a module-level forge_* function with string args; returns parsed
     JSON. Never throws: a Python error or a bad payload comes back as
     {ok:false, error} so the UI can always show SOMETHING instead of
     failing silently. */
  function call(fn) {
    var args = Array.prototype.slice.call(arguments, 1);
    var f = null;
    try {
      f = pyodide.globals.get(fn);
      if (!f) return { ok: false, error: "engine function '" + fn + "' not found (old cached engine? hard-refresh with Ctrl+F5)" };
      var raw = f.apply(null, args);
      return JSON.parse(raw);
    } catch (e) {
      console.error("VedaForge bridge error in", fn, e);
      var msg = e && e.message ? String(e.message) : String(e);
      var lines = msg.split("\n").filter(function (l) { return l.trim(); });
      return { ok: false, error: lines.slice(-2).join(" · ") || "unknown engine error (see the browser console, F12)" };
    } finally {
      if (f && f.destroy) f.destroy();
    }
  }

  return { boot: boot, call: call, ready: function () { return !!pyodide; } };
})();
