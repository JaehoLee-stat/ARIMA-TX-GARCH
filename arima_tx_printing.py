import math
import numpy as np

__all__ = ['render_coef_table', 'show_olse_result', 'show_wlse_result', 'show_garch_result']

def _fmt_num(x, width=10, prec=6, sci_min=1e-4, sci_max=1e6):
    try:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return " " * (width - 3) + "NaN"
        ax = abs(float(x))
        if (ax != 0 and ax < sci_min) or (ax >= sci_max):
            s = f"{float(x):.{prec-2}e}"
        else:
            s = f"{float(x):.{prec}f}"
        return s.rjust(width)
    except Exception:
        return str(x).rjust(width)

def _fmt_int(x, width=6):
    try:
        return f"{int(x):d}".rjust(width)
    except Exception:
        return str(x).rjust(width)

def _fmt_pval(p, width=10):
    try:
        if p is None or (isinstance(p, float) and (np.isnan(p) or np.isinf(p))):
            return " " * (width - 3) + "NaN"
        p = float(p)
        if p < 1e-99:
            return ("<1e-99").rjust(width)
        if p < 1e-4:
            return f"{p:.2e}".rjust(width)
        return f"{p:.5f}".rjust(width)
    except Exception:
        return str(p).rjust(width)

def _line(c='-', n=79):
    return c * n

def _section(title):
    print(title); print(_line('='))

def _subsection(title):
    print(title); print(_line('-'))

def _kv(label, value, pad=28):
    print(label.ljust(pad) + str(value))

def _first_key(d, candidates):
    for k in candidates:
        if k in d and d[k] is not None:
            return k
    return None

def _to_float(v):
    try:

        a = np.asarray(v).ravel()
        return float(a[0])
    except Exception:
        return float('nan')

def _normal_p_two_sided(z):

    if not np.isfinite(z):
        return float('nan')
    return float(math.erfc(abs(z)/math.sqrt(2.0)))

def render_coef_table(
    rows,
    stat_label="t-stat",
    header_note=None,
    prefer_keys=None,
    fallback_compute_stat=True
):
    if not rows:
        print("(no coefficients)"); print(); return

    r0 = rows[0]

    k_param = _first_key(r0, ["param", "name", "variable", "Parameter", "var"])
    if k_param is None: k_param = "param"

    k_coef = _first_key(r0, ["coef", "coefficient", "estimate", "est", "Coef.", "beta"])
    if k_coef is None: k_coef = "coef"

    k_se = _first_key(r0, ["std_err", "se", "stderr", "std", "std.error", "Std. Err.", "std_err_robust"])
    if k_se is None: k_se = "std_err"

    if stat_label.lower().startswith('t'):
        stat_candidates = ["t_stat", "t", "tvalue", "t-stat", "t_statistic"]
    else:
        stat_candidates = ["z_stat", "z", "zvalue", "z-stat", "z_statistic"]
    k_stat = _first_key(r0, stat_candidates)
    if k_stat is None:

        k_stat = _first_key(r0, ["t_stat", "t", "tvalue", "z_stat", "z", "stat"])

    k_p = _first_key(r0, ["p_value", "p", "pval", "p-value", "P>|t|", "P>|z|", "p>|t|", "p>|z|"])
    if k_p is None: k_p = "p_value"

    if isinstance(prefer_keys, dict):
        k_param = prefer_keys.get("param", k_param)
        k_coef  = prefer_keys.get("coef", k_coef)
        k_se    = prefer_keys.get("std_err", k_se)
        k_stat  = prefer_keys.get("stat", k_stat)
        k_p     = prefer_keys.get("p_value", k_p)

    if header_note: print(header_note)
    header = ("Parameter".ljust(24) + "Coef.".rjust(14) +
              "Std. Err.".rjust(16) + stat_label.rjust(14) + "p-value".rjust(14))
    print(header)

    for r in rows:
        nm = str(r.get(k_param, ""))
        cf = _to_float(r.get(k_coef, np.nan))
        se = _to_float(r.get(k_se, np.nan))
        st = _to_float(r.get(k_stat, np.nan))
        pv = r.get(k_p, np.nan)

        if (not np.isfinite(st)) and fallback_compute_stat and np.isfinite(cf) and np.isfinite(se) and se > 0:
            st = cf / se

            if (not np.isfinite(_to_float(pv))) and stat_label.lower().startswith('z'):
                pv = _normal_p_two_sided(st)

        line = (
            nm.ljust(24) +
            _fmt_num(cf, width=14, prec=6) +
            _fmt_num(se, width=16, prec=7) +
            _fmt_num(st, width=14, prec=3) +
            _fmt_pval(_to_float(pv), width=14)
        )
        print(line)
    print()

def show_olse_result(res_olse: dict, *, ell: int, rho0: float, lag: int,
                     cov_name=None, model_name="ARMA(2,0)-TX on ΔY"):
    nobs = res_olse.get("nobs", None)
    aic  = res_olse.get("AIC", None)
    bic  = res_olse.get("BIC", None)
    llf  = res_olse.get("LLF", None)
    rmse = res_olse.get("RMSE", None)
    mae  = res_olse.get("MAE", None)
    k    = res_olse.get("k", None)
    covt = cov_name or res_olse.get("cov_type", "nonrobust")

    HQIC = None
    try:
        if (nobs is not None) and (k is not None) and (llf is not None):
            HQIC = (-2.0 * float(llf)) + 2.0 * float(k) * math.log(math.log(int(nobs)))
    except Exception:
        HQIC = None

    print("########################################################################################")
    print(f"# TX decomposition & OLSE/WLSE & GARCH for (ell={ell}, rho0={rho0}, lag={lag})")
    print("########################################################################################")

    _section(f"[OLSE] {model_name}  (ell={ell}, rho0={rho0})")
    _kv("No. Observations:", _fmt_int(nobs) if nobs else "")
    _kv("Covariance Type:", covt)
    _kv("Log Likelihood :", _fmt_num(llf, prec=2) if llf else "")
    _kv("AIC            :", _fmt_num(aic, prec=2) if aic else "")
    _kv("BIC            :", _fmt_num(bic, prec=2) if bic else "")
    if HQIC is not None:
        _kv("HQIC           :", _fmt_num(HQIC, prec=2))
    _kv("Df Residuals   :", _fmt_int(nobs - k) if nobs and k else "")
    _kv("Df Model:      :", _fmt_int(k - 1) if k else "")
    sigma2 = (rmse ** 2) if rmse else None
    _kv("sigma2 (MLE)   :", _fmt_num(sigma2, prec=5) if sigma2 else "")
    if mae and rmse:
        _kv("MAE / RMSE     :", f"{_fmt_num(mae,prec=6).strip()} / {_fmt_num(rmse,prec=6).strip()}")
    print()

    _subsection("[OLSE] Coefficients (" + covt + ")")
    rows = res_olse.get("coef_table", [])

    render_coef_table(rows, stat_label="t-stat", fallback_compute_stat=True)

def show_wlse_result(res_wlse: dict, *, ell: int, rho0: float, lag: int,
                     cov_name="nonrobust", model_name="AR(2)-TX (tilde) on ΔY"):
    nobs = res_wlse.get("nobs", None)
    aic  = res_wlse.get("AIC", None)
    bic  = res_wlse.get("BIC", None)
    llf  = res_wlse.get("LLF", None)
    rmse = res_wlse.get("RMSE", None)
    mae  = res_wlse.get("MAE", None)
    k    = res_wlse.get("k", None)
    w    = res_wlse.get("weights", {})

    HQIC = None
    try:
        if (nobs and k and llf):
            HQIC = (-2.0 * float(llf)) + 2.0 * float(k) * math.log(math.log(int(nobs)))
    except Exception:
        HQIC = None

    _section(f"[WLSE] {model_name}  (ell={ell}, rho0={rho0})")
    _kv("No. Observations:", _fmt_int(nobs) if nobs else "")
    _kv("Covariance Type:", cov_name)
    _kv("Log Likelihood :", _fmt_num(llf, prec=2) if llf else "")
    _kv("AIC            :", _fmt_num(aic, prec=2) if aic else "")
    _kv("BIC            :", _fmt_num(bic, prec=2) if bic else "")
    if HQIC is not None:
        _kv("HQIC           :", _fmt_num(HQIC, prec=2))
    _kv("Df Residuals   :", _fmt_int(nobs - k) if nobs and k else "")
    _kv("Df Model:      :", _fmt_int(k - 1) if k else "")
    sigma2 = (rmse ** 2) if rmse else None
    _kv("sigma2 (MLE)   :", _fmt_num(sigma2, prec=5) if sigma2 else "")
    if mae and rmse:
        _kv("MAE / RMSE     :", f"{_fmt_num(mae,prec=6).strip()} / {_fmt_num(rmse,prec=6).strip()}")
    print()

    if w:
        q1, q2, n1, n2, n = (w.get("q1", np.nan), w.get("q2", np.nan),
                             w.get("n1", None), w.get("n2", None), w.get("n", None))
        print(f"[WLSE] regime weights: q1={q1:.4f} (n1={n1}), q2={q2:.4f} (n2={n2}), total n={n}")
    print()

    _subsection("[WLSE] Tilde parameters (approx. SE)")
    rows_tilde = res_wlse.get("coef_table_tilde", [])

    render_coef_table(rows_tilde, stat_label="z-stat", fallback_compute_stat=True)

    reg = res_wlse.get("coef_tables_regime", {})
    if "T1" in reg:
        _subsection("[WLSE] Regime T1 coefficients")
        render_coef_table(reg["T1"], stat_label="t-stat", fallback_compute_stat=True)
    if "T2" in reg:
        _subsection("[WLSE] Regime T2 coefficients")
        render_coef_table(reg["T2"], stat_label="t-stat", fallback_compute_stat=True)
    if "cross" in reg:
        _subsection("[WLSE] Cross adjustments (c1, c2)")
        render_coef_table(reg["cross"], stat_label="z-stat", fallback_compute_stat=True)

def show_garch_result(arch_res, label_prefix="[OLSE]", dist_name="Normal"):
    print(f">>> Fitting GARCH(1,1) on {label_prefix.split()[0][1:-1]} residuals")
    print(_line('-'))
    try:
        print(arch_res.summary())
    except Exception as e:
        print("(arch summary unavailable) ->", str(e))
    print()
