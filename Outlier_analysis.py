import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from arch import arch_model
from scipy.stats import norm
from scipy.stats import t as student_t

def _prepare_series(eps_hat):
    if isinstance(eps_hat, pd.Series):
        y = eps_hat.copy()
    else:
        y = pd.Series(eps_hat, name="eps_hat")

    y = pd.to_numeric(y, errors="raise").astype(float)

    if y.empty:
        raise ValueError("eps_hat is empty.")
    if y.isna().any():
        raise ValueError(
            "eps_hat contains existing missing values. "
            "Handle existing missing values before running."
        )
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("eps_hat contains inf or -inf.")
    if not y.index.is_unique:
        raise ValueError("The index of eps_hat must be unique.")

    return y

def _normalize_distribution(dist):
    key = (
        str(dist)
        .lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )

    if key in {"normal", "gaussian", "norm"}:
        return "normal", "Gaussian"

    if key in {"t", "student", "studentt", "studentst"}:
        return "t", "Student-t"

    raise ValueError("dist must be 'normal'/'gaussian' or 't'/'student-t'.")

def _to_series(values, index, name):
    if isinstance(values, pd.Series):
        result = values.reindex(index).astype(float)
    else:
        array = np.asarray(values, dtype=float)
        if len(array) != len(index):
            raise ValueError(f"The length of {name} does not match eps_hat.")
        result = pd.Series(array, index=index, dtype=float)

    result.name = name
    return result

def fit_garch11(eps_hat, dist="normal", rescale=False):
    y = _prepare_series(eps_hat)
    arch_dist, _ = _normalize_distribution(dist)

    model = arch_model(
        y,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist=arch_dist,
        rescale=rescale,
    )

    return model.fit(disp="off", show_warning=False)

def detect_garch_outliers(
    eps_hat,
    fitted_result,
    dist="normal",
    alpha=0.05,
    correction="bonferroni",
):
    y = _prepare_series(eps_hat)
    arch_dist, dist_label = _normalize_distribution(dist)

    std_resid = _to_series(
        fitted_result.std_resid,
        y.index,
        "standardized_residual",
    )
    conditional_volatility = _to_series(
        fitted_result.conditional_volatility,
        y.index,
        "conditional_volatility",
    )

    valid_n = int(std_resid.notna().sum())
    if valid_n == 0:
        raise ValueError("No valid standardized residuals are available.")

    correction_key = correction.lower().strip()
    if correction_key == "bonferroni":
        local_alpha = alpha / valid_n
    elif correction_key == "none":
        local_alpha = alpha
    else:
        raise ValueError("correction must be 'bonferroni' or 'none'.")

    probability = 1.0 - local_alpha / 2.0
    abs_std_resid = std_resid.abs()

    if arch_dist == "normal":
        cutoff = float(norm.ppf(probability))
        p_values = pd.Series(
            2.0 * norm.sf(abs_std_resid.to_numpy()),
            index=y.index,
            name="two_sided_p",
        )
        nu = None
    else:
        if "nu" not in fitted_result.params.index:
            raise ValueError("Student-t degrees of freedom nu were not found.")

        nu = float(fitted_result.params["nu"])
        if nu <= 2:
            raise ValueError(f"Student-t degrees of freedom must exceed 2. Estimate: {nu}")

        scale = np.sqrt((nu - 2.0) / nu)
        cutoff = float(student_t.ppf(probability, df=nu) * scale)
        p_values = pd.Series(
            2.0 * student_t.sf(abs_std_resid.to_numpy() / scale, df=nu),
            index=y.index,
            name="two_sided_p",
        )

    outlier_mask = abs_std_resid > cutoff
    outlier_labels = y.index[outlier_mask.fillna(False)]
    positions = np.flatnonzero(outlier_mask.fillna(False).to_numpy()) + 1

    outlier_table = pd.DataFrame(
        {
            "position_in_eps_hat": positions,
            "series_index": outlier_labels,
            "original_value": y.loc[outlier_labels].to_numpy(),
            "standardized_residual": std_resid.loc[outlier_labels].to_numpy(),
            "conditional_volatility": conditional_volatility.loc[outlier_labels].to_numpy(),
            "two_sided_p": p_values.loc[outlier_labels].to_numpy(),
        }
    )

    if correction_key == "bonferroni" and not outlier_table.empty:
        outlier_table["bonferroni_p"] = np.minimum(
            outlier_table["two_sided_p"] * valid_n,
            1.0,
        )

    information = {
        "distribution": dist_label,
        "arch_distribution": arch_dist,
        "cutoff": cutoff,
        "nu": nu,
        "alpha": alpha,
        "local_alpha": local_alpha,
        "correction": correction_key,
        "n_valid": valid_n,
        "std_resid": std_resid,
        "conditional_volatility": conditional_volatility,
    }

    return outlier_table, information

def interpolate_outliers(
    eps_hat,
    outlier_table,
    method="auto",
    edge_policy="nearest",
):
    y = _prepare_series(eps_hat)

    if outlier_table.empty:
        return y.copy(), outlier_table.copy()

    labels = pd.Index(outlier_table["series_index"])
    adjusted = y.copy()
    adjusted.loc[labels] = np.nan

    if method == "auto":
        interpolation_method = "time" if isinstance(y.index, pd.DatetimeIndex) else "linear"
    else:
        interpolation_method = method

    adjusted = adjusted.interpolate(
        method=interpolation_method,
        limit_area="inside",
    )

    unresolved = adjusted.loc[labels].isna()
    edge_labels = labels[unresolved.to_numpy()]

    if len(edge_labels) > 0:
        if edge_policy == "nearest":
            adjusted = adjusted.bfill().ffill()
            warnings.warn(
                "Boundary outliers cannot be interpolated from both sides; "
                "they were replaced with the nearest non-outlier value.",
                RuntimeWarning,
            )
        elif edge_policy == "keep":
            adjusted.loc[edge_labels] = y.loc[edge_labels]
        elif edge_policy == "raise":
            raise ValueError("First/last observations cannot be interpolated from both sides.")
        else:
            raise ValueError("edge_policy must be 'nearest', 'keep' or 'raise'.")

    changes = outlier_table.copy()
    changes["replacement_value"] = adjusted.loc[labels].to_numpy()
    changes["change"] = changes["replacement_value"] - changes["original_value"]
    changes["absolute_change"] = changes["change"].abs()
    changes["replacement_method"] = interpolation_method

    if len(edge_labels) > 0 and edge_policy == "nearest":
        edge_mask = changes["series_index"].isin(edge_labels)
        changes.loc[edge_mask, "replacement_method"] = "nearest-edge-fill"

    return adjusted, changes

def calculate_garch_metrics(eps_hat, fitted_result):
    y = _prepare_series(eps_hat)

    residual = _to_series(fitted_result.resid, y.index, "residual")
    conditional_volatility = _to_series(
        fitted_result.conditional_volatility,
        y.index,
        "conditional_volatility",
    )

    realized_variance = residual.pow(2)
    fitted_variance = conditional_volatility.pow(2)

    valid = (
        realized_variance.notna()
        & fitted_variance.notna()
        & np.isfinite(realized_variance)
        & np.isfinite(fitted_variance)
        & (fitted_variance > 0)
    )

    rv = realized_variance.loc[valid].to_numpy()
    hv = fitted_variance.loc[valid].to_numpy()
    variance_error = rv - hv

    mse = float(np.mean(variance_error**2))
    mae = float(np.mean(np.abs(variance_error)))
    rmse = float(np.sqrt(mse))
    hmae = float(np.mean(np.abs(rv / hv - 1.0)))
    qlike = float(np.mean(rv / hv - np.log(hv)))

    return pd.Series(
        {
            "N": int(valid.sum()),
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "HMAE": hmae,
            "QLIKE": qlike,
            "LogLik": float(fitted_result.loglikelihood),
            "AIC": float(fitted_result.aic),
            "BIC": float(fitted_result.bic),
        }
    )

def compare_garch_parameters(original_fit, adjusted_fit):
    original = original_fit.params.astype(float).copy()
    adjusted = adjusted_fit.params.astype(float).copy()

    if {"alpha[1]", "beta[1]"}.issubset(original.index):
        original.loc["alpha[1]+beta[1]"] = (
            original.loc["alpha[1]"] + original.loc["beta[1]"]
        )

    if {"alpha[1]", "beta[1]"}.issubset(adjusted.index):
        adjusted.loc["alpha[1]+beta[1]"] = (
            adjusted.loc["alpha[1]"] + adjusted.loc["beta[1]"]
        )

    table = pd.concat(
        [original.rename("Original"), adjusted.rename("Interpolated")],
        axis=1,
    )
    table["Difference"] = table["Interpolated"] - table["Original"]

    denominator = table["Original"].abs()
    table["Percent_change"] = np.where(
        denominator > np.finfo(float).eps,
        100.0 * table["Difference"] / denominator,
        np.nan,
    )

    return table

def _place_legend_below(
    ax,
    fig,
    max_columns=4,
    bottom=0.34,
    anchor_y=-0.24,
    fontsize=9,
):
    handles, labels = ax.get_legend_handles_labels()

    if handles:
        ncol = min(len(handles), max_columns)

        legend = ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, anchor_y),
            ncol=ncol,
            fontsize=fontsize,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            facecolor="white",
            edgecolor="0.8",
            borderaxespad=0.0,
            borderpad=0.6,
            columnspacing=1.5,
            handlelength=2.5,
            handletextpad=0.7,
        )

        legend.get_frame().set_linewidth(0.5)

    fig.subplots_adjust(bottom=bottom)

def _save_figure(fig, save_directory, filename, dpi):
    if save_directory is None:
        return None

    path = save_directory / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return str(path)

def _register_figure(
    figures,
    saved_paths,
    key,
    fig,
    save_directory,
    filename,
    dpi,
):
    figures[key] = fig
    saved_path = _save_figure(
        fig=fig,
        save_directory=save_directory,
        filename=filename,
        dpi=dpi,
    )

    if saved_path is not None:
        saved_paths[key] = saved_path

def _plot_fit_envelope(
    series,
    sigma,
    cutoff,
    distribution_label,
    stage_label,
    residual_label,
    changes,
    envelope_mode,
    figsize,
    save_directory,
    file_label,
    figures,
    saved_paths,
    dpi,
):
    valid_modes = {"sigma", "critical", "combined"}
    if envelope_mode not in valid_modes:
        raise ValueError(
            "envelope_mode must be 'sigma', 'critical' or 'combined'."
        )

    residual_color = "skyblue"
    outlier_color = "red"
    interpolation_color = "green"
    sigma_color = "black"
    critical_color = "gray"
    zero_line_color = "gray"

    residual_linewidth = 1.0
    envelope_linewidth = 1.2
    marker_size = 80

    is_original = stage_label == "original"
    outlier_index = (
        pd.Index(changes["series_index"])
        if not changes.empty
        else pd.Index([])
    )

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        series.index,
        series.to_numpy(),
        color=residual_color,
        linewidth=residual_linewidth,
        label=residual_label,
    )

    if envelope_mode in {"sigma", "combined"}:
        ax.plot(
            sigma.index,
            sigma.to_numpy(),
            color=sigma_color,
            linewidth=envelope_linewidth,
            linestyle="-",
            label=r"$\pm\widehat{\sigma}_t$",
        )
        ax.plot(
            sigma.index,
            -sigma.to_numpy(),
            color=sigma_color,
            linewidth=envelope_linewidth,
            linestyle="-",
            label="_nolegend_",
        )

    if envelope_mode in {"critical", "combined"}:
        critical_envelope = cutoff * sigma
        ax.plot(
            critical_envelope.index,
            critical_envelope.to_numpy(),
            color=critical_color,
            linewidth=envelope_linewidth,
            linestyle="--",
            label=rf"$\pm c\widehat{{\sigma}}_t$ ($c={cutoff:.4f}$)",
        )
        ax.plot(
            critical_envelope.index,
            -critical_envelope.to_numpy(),
            color=critical_color,
            linewidth=envelope_linewidth,
            linestyle="--",
            label="_nolegend_",
        )

    if not changes.empty:
        if is_original:
            ax.scatter(
                outlier_index,
                changes["original_value"],
                color=outlier_color,
                marker="x",
                s=marker_size,
                linewidths=1.8,
                label="Detected outliers",
                zorder=5,
            )
        else:
            ax.scatter(
                outlier_index,
                changes["replacement_value"],
                facecolors="none",
                edgecolors=interpolation_color,
                marker="o",
                s=marker_size,
                linewidths=1.8,
                label="Interpolated values",
                zorder=5,
            )

    ax.axhline(
        0.0,
        color=zero_line_color,
        linewidth=0.8,
        alpha=0.6,
    )

    if stage_label == "original":
        stage_title = "Original GARCH fit before outlier adjustment"
        file_stage = "original_fit"
    elif changes.empty:
        stage_title = "GARCH fit without outlier adjustment"
        file_stage = "unchanged_fit"
    else:
        stage_title = "GARCH fit after outlier interpolation"
        file_stage = "adjusted_fit"

    if envelope_mode == "sigma":
        envelope_title = r"with $\pm\widehat{\sigma}_t$"
        mode_file = "sigma"
        mode_key = "sigma"
    elif envelope_mode == "critical":
        envelope_title = r"with $\pm c\widehat{\sigma}_t$"
        mode_file = "critical"
        mode_key = "critical"
    else:
        envelope_title = (
            r"with $\pm\widehat{\sigma}_t$ and "
            r"$\pm c\widehat{\sigma}_t$"
        )
        mode_file = "combined"
        mode_key = "combined"

    ax.set_title(
        f"{stage_title} {envelope_title} ({distribution_label})"
    )
    ax.set_xlabel("Time", labelpad=8)
    ax.set_ylabel("Residual and conditional-volatility envelope")
    ax.grid(alpha=0.25)

    legend_columns = 2 if envelope_mode == "combined" else 3
    legend_bottom = 0.37 if envelope_mode == "combined" else 0.34
    legend_anchor = -0.25 if envelope_mode == "combined" else -0.24

    _place_legend_below(
        ax=ax,
        fig=fig,
        max_columns=legend_columns,
        bottom=legend_bottom,
        anchor_y=legend_anchor,
    )

    key = f"{file_stage}_{mode_key}"
    filename = f"{file_stage}_{mode_file}_{file_label}.png"

    _register_figure(
        figures=figures,
        saved_paths=saved_paths,
        key=key,
        fig=fig,
        save_directory=save_directory,
        filename=filename,
        dpi=dpi,
    )

def plot_garch_outliers_and_fits(
    original_series,
    adjusted_series,
    changes,
    detection_std_resid,
    adjusted_std_resid,
    original_cutoff,
    adjusted_cutoff,
    distribution_label,
    original_fit,
    adjusted_fit,
    figsize=(13, 5),
    save_dir=None,
    show_plot=True,
    dpi=300,
    include_identical_adjusted_plots=False,
):
    y = _prepare_series(original_series)
    y_adj = _prepare_series(adjusted_series)

    detection_std_resid = _to_series(
        detection_std_resid,
        y.index,
        "detection_std_resid",
    )
    adjusted_std_resid = _to_series(
        adjusted_std_resid,
        y_adj.index,
        "adjusted_std_resid",
    )

    sigma_original = _to_series(
        original_fit.conditional_volatility,
        y.index,
        "sigma_original",
    )
    sigma_adjusted = _to_series(
        adjusted_fit.conditional_volatility,
        y_adj.index,
        "sigma_adjusted",
    )

    figures = {}
    saved_paths = {}

    if save_dir is not None and str(save_dir).strip():
        save_directory = Path(save_dir).expanduser()
        save_directory.mkdir(parents=True, exist_ok=True)
    else:
        save_directory = None

    file_label = (
        distribution_label
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    residual_color = "skyblue"
    outlier_color = "red"
    interpolation_color = "green"
    critical_color = "gray"
    zero_line_color = "gray"

    residual_linewidth = 1.0
    outlier_marker_size = 80
    interpolation_marker_size = 80

    outlier_index = (
        pd.Index(changes["series_index"])
        if not changes.empty
        else pd.Index([])
    )

    fig1, ax1 = plt.subplots(figsize=figsize)

    ax1.plot(
        y.index,
        y.to_numpy(),
        color=residual_color,
        linewidth=residual_linewidth,
        label="Original residuals",
    )

    if not changes.empty:
        ax1.scatter(
            outlier_index,
            changes["original_value"],
            color=outlier_color,
            marker="x",
            s=outlier_marker_size,
            linewidths=1.8,
            label="Detected outliers",
            zorder=5,
        )
        ax1.scatter(
            outlier_index,
            changes["replacement_value"],
            facecolors="none",
            edgecolors=interpolation_color,
            marker="o",
            s=interpolation_marker_size,
            linewidths=1.8,
            label="Interpolated values",
            zorder=6,
        )

    ax1.axhline(
        0.0,
        color=zero_line_color,
        linewidth=0.8,
        linestyle="--",
        alpha=0.6,
    )
    ax1.set_title(
        "Original residuals with detected outliers and interpolated values "
        f"({distribution_label})"
    )
    ax1.set_xlabel("Time", labelpad=8)
    ax1.set_ylabel("Residual")
    ax1.grid(alpha=0.25)

    _place_legend_below(
        ax=ax1,
        fig=fig1,
        max_columns=3,
        bottom=0.34,
        anchor_y=-0.24,
    )

    _register_figure(
        figures=figures,
        saved_paths=saved_paths,
        key="raw_residuals",
        fig=fig1,
        save_directory=save_directory,
        filename=f"raw_residuals_{file_label}.png",
        dpi=dpi,
    )

    fig2, ax2 = plt.subplots(figsize=figsize)

    ax2.plot(
        detection_std_resid.index,
        detection_std_resid.to_numpy(),
        color=residual_color,
        linewidth=residual_linewidth,
        label="Original standardized residuals",
    )
    ax2.axhline(
        original_cutoff,
        color=critical_color,
        linestyle="--",
        linewidth=1.0,
        label=rf"Bonferroni cutoffs: $\pm {original_cutoff:.4f}$",
    )
    ax2.axhline(
        -original_cutoff,
        color=critical_color,
        linestyle="--",
        linewidth=1.0,
        label="_nolegend_",
    )
    ax2.axhline(
        0.0,
        color=zero_line_color,
        linewidth=0.8,
        alpha=0.6,
    )

    if not changes.empty:
        ax2.scatter(
            outlier_index,
            changes["standardized_residual"],
            color=outlier_color,
            marker="x",
            s=outlier_marker_size,
            linewidths=1.8,
            label="Standardized residuals identified as outliers",
            zorder=5,
        )
        ax2.scatter(
            outlier_index,
            adjusted_std_resid.loc[outlier_index].to_numpy(),
            facecolors="none",
            edgecolors=interpolation_color,
            marker="o",
            s=interpolation_marker_size,
            linewidths=1.8,
            label="Standardized residuals after interpolation and refitting",
            zorder=6,
        )

    ax2.set_title(
        "Standardized residuals and outlier locations "
        f"({distribution_label})"
    )
    ax2.set_xlabel("Time", labelpad=8)
    ax2.set_ylabel("Standardized residual")
    ax2.grid(alpha=0.25)

    _place_legend_below(
        ax=ax2,
        fig=fig2,
        max_columns=2,
        bottom=0.39,
        anchor_y=-0.25,
    )

    _register_figure(
        figures=figures,
        saved_paths=saved_paths,
        key="standardized_residuals",
        fig=fig2,
        save_directory=save_directory,
        filename=f"standardized_residuals_{file_label}.png",
        dpi=dpi,
    )

    for mode in ("sigma", "critical", "combined"):
        _plot_fit_envelope(
            series=y,
            sigma=sigma_original,
            cutoff=original_cutoff,
            distribution_label=distribution_label,
            stage_label="original",
            residual_label="Original residuals",
            changes=changes,
            envelope_mode=mode,
            figsize=figsize,
            save_directory=save_directory,
            file_label=file_label,
            figures=figures,
            saved_paths=saved_paths,
            dpi=dpi,
        )

    create_adjusted_plots = (
        not changes.empty
        or include_identical_adjusted_plots
    )

    if create_adjusted_plots:
        adjusted_residual_label = (
            "Interpolated residuals"
            if not changes.empty
            else "Residuals"
        )

        for mode in ("sigma", "critical", "combined"):
            _plot_fit_envelope(
                series=y_adj,
                sigma=sigma_adjusted,
                cutoff=adjusted_cutoff,
                distribution_label=distribution_label,
                stage_label="adjusted",
                residual_label=adjusted_residual_label,
                changes=changes,
                envelope_mode=mode,
                figsize=figsize,
                save_directory=save_directory,
                file_label=file_label,
                figures=figures,
                saved_paths=saved_paths,
                dpi=dpi,
            )

    if show_plot:
        plt.show()

    return figures, saved_paths

def garch_outlier_sensitivity(
    eps_hat,
    dist="normal",
    alpha=0.05,
    correction="bonferroni",
    rescale=False,
    interpolation="auto",
    edge_policy="nearest",
    plot=True,
    figsize=(13, 5),
    save_dir=None,
    show_plot=True,
    dpi=300,
    include_identical_adjusted_plots=False,
):
    y = _prepare_series(eps_hat)
    arch_dist, dist_label = _normalize_distribution(dist)

    original_fit = fit_garch11(
        y,
        dist=arch_dist,
        rescale=rescale,
    )

    outlier_table, detection_info = detect_garch_outliers(
        y,
        fitted_result=original_fit,
        dist=arch_dist,
        alpha=alpha,
        correction=correction,
    )

    print("\n" + "=" * 90)
    print(f"GARCH(1,1)-{dist_label} outlier sensitivity analysis")
    print("=" * 90)
    print(f"Observations                  : {len(y)}")
    print(f"Outlier correction            : {detection_info['correction']}")
    print(f"Overall alpha                 : {alpha:.8g}")
    print(f"Per-observation alpha         : {detection_info['local_alpha']:.10g}")
    print(f"Absolute standardized cutoff  : {detection_info['cutoff']:.6f}")

    if detection_info["nu"] is not None:
        print(f"Student-t degrees of freedom  : {detection_info['nu']:.6f}")

    print(f"Detected outliers             : {len(outlier_table)}")

    print("\n" + "=" * 90)
    print(f"[GARCH(1,1)-{dist_label} fit before outlier adjustment]")
    print("=" * 90)
    print(original_fit.summary())

    if outlier_table.empty:
        adjusted_y = y.copy()
        changes = outlier_table.copy()
        adjusted_fit = fit_garch11(
            adjusted_y,
            dist=arch_dist,
            rescale=rescale,
        )

        print("\nNo outliers were detected under this criterion.")
        print("No data values were modified by interpolation.")
    else:
        adjusted_y, changes = interpolate_outliers(
            y,
            outlier_table,
            method=interpolation,
            edge_policy=edge_policy,
        )
        adjusted_fit = fit_garch11(
            adjusted_y,
            dist=arch_dist,
            rescale=rescale,
        )

        print("\n[Detected outliers and replacement values]")
        print_columns = [
            "position_in_eps_hat",
            "series_index",
            "original_value",
            "replacement_value",
            "standardized_residual",
            "conditional_volatility",
            "two_sided_p",
        ]
        if "bonferroni_p" in changes.columns:
            print_columns.append("bonferroni_p")
        print_columns.extend(
            ["change", "absolute_change", "replacement_method"]
        )
        print(
            changes[print_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    print("\n" + "=" * 90)
    print(f"[GARCH(1,1)-{dist_label} fit after outlier adjustment]")
    print("=" * 90)
    print(adjusted_fit.summary())

    _, adjusted_detection_info = detect_garch_outliers(
        adjusted_y,
        fitted_result=adjusted_fit,
        dist=arch_dist,
        alpha=alpha,
        correction=correction,
    )

    metric_table = pd.DataFrame(
        {
            "Original": calculate_garch_metrics(y, original_fit),
            "Interpolated": calculate_garch_metrics(adjusted_y, adjusted_fit),
        }
    ).T

    parameter_table = compare_garch_parameters(
        original_fit,
        adjusted_fit,
    )

    print("\n[Fit and volatility-loss comparison]")
    print(metric_table.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\n[GARCH parameter changes]")
    print(parameter_table.to_string(float_format=lambda value: f"{value:.6f}"))

    figures = {}
    saved_paths = {}

    if plot:
        adjusted_std_resid = _to_series(
            adjusted_fit.std_resid,
            adjusted_y.index,
            "adjusted_std_resid",
        )

        figures, saved_paths = plot_garch_outliers_and_fits(
            original_series=y,
            adjusted_series=adjusted_y,
            changes=changes,
            detection_std_resid=detection_info["std_resid"],
            adjusted_std_resid=adjusted_std_resid,
            original_cutoff=detection_info["cutoff"],
            adjusted_cutoff=adjusted_detection_info["cutoff"],
            distribution_label=dist_label,
            original_fit=original_fit,
            adjusted_fit=adjusted_fit,
            figsize=figsize,
            save_dir=save_dir,
            show_plot=show_plot,
            dpi=dpi,
            include_identical_adjusted_plots=include_identical_adjusted_plots,
        )

    return {
        "distribution": dist_label,
        "original_series": y,
        "adjusted_series": adjusted_y,
        "outliers": changes,
        "original_fit": original_fit,
        "adjusted_fit": adjusted_fit,
        "metric_comparison": metric_table,
        "parameter_comparison": parameter_table,
        "detection_info": detection_info,
        "adjusted_detection_info": adjusted_detection_info,
        "figures": figures,
        "saved_paths": saved_paths,
    }
