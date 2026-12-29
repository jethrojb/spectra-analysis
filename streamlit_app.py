"""
Streamlit Web Application (`streamlit_app.py`) for UV-Vis Spectral Analysis.

Launch locally with:
    .\\env\\Scripts\\streamlit.exe run streamlit_app.py
or double-click `run_app.bat`.
"""

from __future__ import annotations

import datetime
import importlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import uvvis_spectra

# Ensure hot-reloads on Streamlit Cloud pick up updated module attributes
if not hasattr(uvvis_spectra, "create_notebook_summary_figure") or not hasattr(
    uvvis_spectra.ConcentrationResult, "to_latex"
):
    importlib.reload(uvvis_spectra)

from uvvis_spectra import (
    ConcentrationResult,
    SpectraDataset,
    create_notebook_summary_figure,
    load_spectra,
    plot_interactive,
    plot_publication,
)


def _format_concentration_latex(
    res: ConcentrationResult,
    is_difference: bool = False,
    target_window: tuple[float, float] | None = None,
) -> str:
    """Renders the LaTeX equation for a ConcentrationResult (safe across Streamlit hot-reloads)."""
    if hasattr(res, "to_latex"):
        return res.to_latex(is_difference=is_difference, target_window=target_window)

    abs_sym = r"\Delta A" if is_difference else "A"
    t_wl = f"{res.target_wavelength_nm:g}"
    if target_window is not None:
        w_min, w_max = min(target_window), max(target_window)
        target_sym = (
            rf"{abs_sym}_{{\text{{peak}} [{w_min:g}\text{{--}}{w_max:g}\text{{ nm}}]"
            rf" \, ({t_wl}\text{{ nm}})}}"
        )
    else:
        target_sym = rf"{abs_sym}_{{{t_wl}\text{{ nm}}}}"

    if res.reference_wavelength_nm is not None:
        r_wl = f"{res.reference_wavelength_nm:g}"
        ref_sym = rf"{abs_sym}_{{{r_wl}\text{{ nm}}}}"
        num_sym = rf"{target_sym} - {ref_sym}"
        ref_val_str = (
            f"({res.reference_absorbance:.5f})"
            if res.reference_absorbance < 0
            else f"{res.reference_absorbance:.5f}"
        )
        num_val = f"{res.target_absorbance:.5f} - {ref_val_str}"
    else:
        num_sym = target_sym
        num_val = f"{res.target_absorbance:.5f}"

    if res.extinction_coeff_unit == "mM^-1 cm^-1":
        eps_sym = r"(\varepsilon \times 10^{3})"
        eps_val = (
            rf"\left({res.extinction_coeff:,.4g}\ \text{{mM}}^{{-1}}\text{{cm}}^{{-1}}"
            rf" \times 10^{{3}}\right)"
        )
    else:
        eps_sym = r"\varepsilon"
        eps_val = rf"\left({res.extinction_coeff:,.6g}\ \text{{M}}^{{-1}}\text{{cm}}^{{-1}}\right)"

    unit_latex = r"\mu\text{M}" if res.unit == "uM" else rf"\text{{{res.unit}}}"
    if res.unit == "uM":
        scale_sym = r" \times 10^{6}"
        scale_val = r" \times 10^{6}\ \mu\text{M}\cdot\text{M}^{-1}"
    elif res.unit == "mM":
        scale_sym = r" \times 10^{3}"
        scale_val = r" \times 10^{3}\ \text{mM}\cdot\text{M}^{-1}"
    else:
        scale_sym = ""
        scale_val = ""

    df_sym = r"\text{DF} \times " if res.dilution_factor != 1.0 else ""
    df_val = f"{res.dilution_factor:g} \\times " if res.dilution_factor != 1.0 else ""
    conc_str = (
        f"{res.concentration:.2f}"
        if abs(res.concentration) >= 1.0
        else f"{res.concentration:.4g}"
    )

    return (
        r"\begin{aligned}" + "\n"
        rf"C &= {df_sym}\frac{{{num_sym}}}{{{eps_sym} \cdot l}}{scale_sym} \\[8pt]" + "\n"
        rf"&= {df_val}\frac{{{num_val}}}{{{eps_val} \cdot \left({res.pathlength_cm:g}\ \text{{cm}}\right)}}{scale_val} "
        rf"= \mathbf{{{conc_str}\ {unit_latex}}}" + "\n"
        r"\end{aligned}"
    )


def _compute_padded_y_bounds(
    ds: SpectraDataset,
    sample_list: list[str] | None,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Computes rounded min/max bounds with ~5% padding for selected columns."""
    vals_min: list[float] = []
    vals_max: list[float] = []
    for col in sample_list or []:
        if col in ds.df.columns and col != "wavelength":
            arr = ds.df[col].to_numpy()
            if len(arr) > 0 and not np.all(np.isnan(arr)):
                vals_min.append(float(np.nanmin(arr)))
                vals_max.append(float(np.nanmax(arr)))
    if not vals_min:
        return fallback
    lo, hi = min(vals_min), max(vals_max)
    span = hi - lo if hi > lo else 0.1
    pad = 0.05 * span
    return (round(lo - pad, 3), round(hi + pad, 3))


def _render_axis_controls(
    ds: SpectraDataset,
    key_prefix: str,
    top_samples: list[str] | None,
    diff_samples: list[str] | None = None,
) -> tuple[
    tuple[float, float] | None,
    tuple[float, float] | None,
    tuple[float, float] | None,
]:
    """Renders reusable X, Y, and ΔY axis range controls and validates non-degenerate bounds."""
    wl_min = float(ds.df["wavelength"].min())
    wl_max = float(ds.df["wavelength"].max())

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    diff_ylim: tuple[float, float] | None = None

    use_xlim = st.checkbox(
        "Custom X-Axis (Wavelength) Range",
        value=False,
        key=f"{key_prefix}_use_xlim",
    )
    if use_xlim:
        xc1, xc2 = st.columns(2)
        x_lo = xc1.number_input(
            "X Min (nm)", value=wl_min, step=5.0, format="%.1f", key=f"{key_prefix}_x_min"
        )
        x_hi = xc2.number_input(
            "X Max (nm)", value=wl_max, step=5.0, format="%.1f", key=f"{key_prefix}_x_max"
        )
        if x_lo != x_hi:
            xlim = (min(x_lo, x_hi), max(x_lo, x_hi))
        else:
            st.warning("X Min and X Max must differ; using auto X-axis range.")

    if top_samples is not None:
        use_ylim = st.checkbox(
            "Custom Y-Axis (Absorbance) Range",
            value=False,
            key=f"{key_prefix}_use_ylim",
        )
        if use_ylim:
            def_y_lo, def_y_hi = _compute_padded_y_bounds(ds, top_samples, (0.0, 1.0))
            yc1, yc2 = st.columns(2)
            y_lo = yc1.number_input(
                "Y Min", value=def_y_lo, step=0.05, format="%.3f", key=f"{key_prefix}_y_min"
            )
            y_hi = yc2.number_input(
                "Y Max", value=def_y_hi, step=0.05, format="%.3f", key=f"{key_prefix}_y_max"
            )
            if y_lo != y_hi:
                ylim = (min(y_lo, y_hi), max(y_lo, y_hi))
            else:
                st.warning("Y Min and Y Max must differ; using auto Y-axis range.")

    if diff_samples is not None:
        use_dylim = st.checkbox(
            "Custom Δ Absorbance Y-Axis Range",
            value=False,
            key=f"{key_prefix}_use_dylim",
        )
        if use_dylim:
            def_dy_lo, def_dy_hi = _compute_padded_y_bounds(ds, diff_samples, (-0.2, 0.4))
            dyc1, dyc2 = st.columns(2)
            dy_lo = dyc1.number_input(
                "ΔY Min",
                value=def_dy_lo,
                step=0.05,
                format="%.3f",
                key=f"{key_prefix}_dy_min",
            )
            dy_hi = dyc2.number_input(
                "ΔY Max",
                value=def_dy_hi,
                step=0.05,
                format="%.3f",
                key=f"{key_prefix}_dy_max",
            )
            if dy_lo != dy_hi:
                diff_ylim = (min(dy_lo, dy_hi), max(dy_lo, dy_hi))
            else:
                st.warning("ΔY Min and ΔY Max must differ; using auto ΔY-axis range.")

    return xlim, ylim, diff_ylim


def _default_summary_date(ds: SpectraDataset) -> str:
    """Extracts YYYY-MM-DD from metadata Collection Time if available, else today."""
    for meta in ds.sample_metadata.values():
        ct = meta.get("Collection Time", "").strip()
        if len(ct) >= 10 and ct[4] == "-" and ct[7] == "-":
            return ct[:10]
    return datetime.date.today().isoformat()


def _format_conc_label(entry: dict) -> str:
    """Builds a concise display label for a saved concentration calculation entry."""
    res: ConcentrationResult = entry["result"]
    unit_disp = "µM" if res.unit == "uM" else res.unit
    conc_disp = (
        f"{res.concentration:.2f}"
        if abs(res.concentration) >= 1.0
        else f"{res.concentration:.4g}"
    )
    if res.reference_wavelength_nm is not None:
        wl_part = f"{res.target_wavelength_nm:g}−{res.reference_wavelength_nm:g} nm"
    else:
        wl_part = f"{res.target_wavelength_nm:g} nm"
    return f"{res.spectrum_name} ({wl_part}, ε={res.extinction_coeff:g}) → {conc_disp} {unit_disp}"


st.set_page_config(
    page_title="UV-Vis Spectral Analyzer",
    page_icon="📈",
    layout="wide",
)

st.title("📈 UV-Vis Spectral Analyzer")
st.caption(
    "Auto-parses spectrophotometer CSV exports (Full Report & Table-Only formats) with Polars • "
    "Interactive Peak/Trough Inspection • Difference Spectra • Protein Concentration • Publication & Lab Notebook PDFs"
)

# --- Session State Initialization ---
if "current_file_id" not in st.session_state:
    st.session_state.current_file_id = None
if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "saved_concentrations" not in st.session_state:
    st.session_state.saved_concentrations = []
if "latest_concentration" not in st.session_state:
    st.session_state.latest_concentration = None

# --- Sidebar: Data Loading & Global Settings ---
with st.sidebar:
    st.header("1. Load CSV Data")
    uploaded_file = st.file_uploader(
        "Upload Spectrophotometer CSV",
        type=["csv"],
        help="Supports both Full Report CSVs (with METHOD/SAMPLES blocks) and Table-Only Export CSVs.",
    )

    local_csvs = sorted(
        [
            p.name
            for p in Path(".").glob("*.csv")
            if not p.name.endswith("_with_difference.csv")
        ]
    )
    if local_csvs:
        selected_local = st.selectbox(
            "Or select a local CSV in workspace:",
            options=["(None)"] + local_csvs,
            index=1,
        )
    else:
        selected_local = "(None)"

    source_id: str | None = None
    raw_ds: SpectraDataset | None = None

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        source_id = f"upload:{uploaded_file.name}:{len(file_bytes)}"
        if st.session_state.current_file_id != source_id:
            try:
                raw_ds = load_spectra(
                    file_bytes, source_name=Path(uploaded_file.name).stem
                )
                st.session_state.dataset = raw_ds
                st.session_state.current_file_id = source_id
                st.session_state.saved_concentrations = []
                st.session_state.latest_concentration = None
            except Exception as exc:
                st.error(f"Could not parse uploaded file: {exc}")
    elif selected_local != "(None)":
        source_id = f"local:{selected_local}"
        if st.session_state.current_file_id != source_id:
            try:
                raw_ds = load_spectra(selected_local)
                st.session_state.dataset = raw_ds
                st.session_state.current_file_id = source_id
                st.session_state.saved_concentrations = []
                st.session_state.latest_concentration = None
            except Exception as exc:
                st.error(f"Could not parse {selected_local}: {exc}")

    if st.session_state.dataset is not None and st.button(
        "🔄 Reset / Reload Original File", use_container_width=True
    ):
        st.session_state.current_file_id = None
        st.session_state.saved_concentrations = []
        st.session_state.latest_concentration = None
        st.rerun()

    st.divider()
    st.header("2. Baseline & Peak Settings")
    apply_zero = st.checkbox(
        "Zero spectra at reference wavelength",
        value=False,
        help="Subtracts A(λ_ref) from each spectrum so A(λ_ref) = 0.",
    )
    zero_ref_wl = st.number_input(
        "Zero reference wavelength (nm)",
        min_value=200.0,
        max_value=900.0,
        value=490.0,
        step=1.0,
        disabled=not apply_zero,
    )

    peak_prominence = st.slider(
        "Peak / Trough Prominence",
        min_value=0.001,
        max_value=0.100,
        value=0.005,
        step=0.001,
        format="%.3f",
        help="Minimum vertical prominence required for scipy.signal.find_peaks to mark a peak or trough.",
    )
    col_pk, col_tr = st.columns(2)
    mark_peaks = col_pk.checkbox("Mark Peaks (▲)", value=True)
    mark_troughs = col_tr.checkbox("Mark Troughs (▼)", value=True)

ds_base: SpectraDataset | None = st.session_state.dataset
if ds_base is None:
    st.info("👈 Upload or select a UV-Vis CSV file in the sidebar to begin.")
    st.stop()

# Apply non-destructive baseline zeroing if toggled
active_ds = (
    ds_base.zero_spectra(reference_wl=zero_ref_wl, in_place=False)
    if apply_zero
    else ds_base.copy()
)

# Info bar
info_cols = st.columns(4)
info_cols[0].metric("Dataset", active_ds.source_name)
info_cols[1].metric(
    "CSV Format",
    "Full Report" if active_ds.format_type == "full_report" else "Table Export",
)
info_cols[2].metric(
    "Wavelength Range",
    f"{active_ds.df['wavelength'].min():.0f}–{active_ds.df['wavelength'].max():.0f} nm",
)
info_cols[3].metric(
    "Spectra Count",
    f"{len(active_ds.raw_sample_names)} raw, {len(active_ds.difference_columns)} diff",
)

tab_inspect, tab_diff, tab_pub, tab_notebook = st.tabs(
    [
        "🔍 Step 1: Inspect & Rename Spectra",
        "➖ Step 2: Difference Spectra & Concentration",
        "📄 Step 3: Publication Plot Export",
        "📓 Step 4: Lab Notebook PDF Summary",
    ]
)

# ==============================================================================
# TAB 1: INSPECT & RENAME SPECTRA
# ==============================================================================
with tab_inspect:
    col_sel, col_ren = st.columns([2, 1])
    with col_sel:
        selected_inspect_samples = st.multiselect(
            "Select spectra to display:",
            options=active_ds.sample_names,
            default=active_ds.sample_names,
        )

    with col_ren:
        with st.expander("✏️ Rename Sample Labels"):
            st.caption("Give generic samples descriptive names (e.g., Fe(III), Fe(II), CO):")
            rename_map: dict[str, str] = {}
            for s_name in ds_base.raw_sample_names:
                new_val = st.text_input(
                    f"Rename '{s_name}'", value=s_name, key=f"ren_{s_name}"
                )
                if new_val.strip() and new_val.strip() != s_name:
                    rename_map[s_name] = new_val.strip()
            if st.button("Apply New Names", type="primary"):
                ds_base.rename_samples(rename_map, in_place=True)
                for entry in st.session_state.saved_concentrations:
                    old_name = entry["result"].spectrum_name
                    if old_name in rename_map:
                        entry["result"].spectrum_name = rename_map[old_name]
                        entry["label"] = _format_conc_label(entry)
                st.rerun()

    with st.expander("📏 Edit X & Y Axis Ranges", expanded=False):
        t1_xlim, t1_ylim, _ = _render_axis_controls(
            active_ds, "tab1", selected_inspect_samples, None
        )

    fig_interactive = plot_interactive(
        active_ds,
        samples=selected_inspect_samples,
        difference_samples=None,
        title=f"Interactive Spectra — {active_ds.source_name}",
        mark_peaks=mark_peaks,
        mark_troughs=mark_troughs,
        peak_prominence=peak_prominence,
        xlim=t1_xlim,
        ylim=t1_ylim,
    )
    st.plotly_chart(fig_interactive, use_container_width=True)

    html_buf = fig_interactive.to_html(include_plotlyjs="cdn")
    st.download_button(
        "⬇️ Download Interactive Plot (.html)",
        data=html_buf,
        file_name=f"{active_ds.source_name}_interactive.html",
        mime="text/html",
    )

    col_ext, col_df = st.columns(2)
    with col_ext:
        st.subheader("Detected Peaks (▲) & Troughs (▼)")
        extrema_df = active_ds.detect_extrema(
            samples=selected_inspect_samples,
            prominence=peak_prominence,
            wavelength_range=t1_xlim,
            find_positive_peaks=mark_peaks,
            find_negative_troughs=mark_troughs,
        )
        st.dataframe(extrema_df, use_container_width=True)

    with col_df:
        st.subheader("Polars DataFrame Preview")
        st.dataframe(active_ds.df, use_container_width=True)

# ==============================================================================
# TAB 2: DIFFERENCE SPECTRA & PROTEIN CONCENTRATION
# ==============================================================================
with tab_diff:
    st.subheader("Compute & Store Difference Spectrum (Sample A − Sample B)")
    d_col1, d_col2, d_col3, d_col4 = st.columns([1.2, 1.2, 1.4, 1.0])

    all_cols = active_ds.sample_names
    default_a = min(2, len(all_cols) - 1) if len(all_cols) > 1 else 0
    default_b = min(1, len(all_cols) - 1) if len(all_cols) > 1 else 0

    minuend = d_col1.selectbox(
        "Minuend (Sample A)", options=all_cols, index=default_a
    )
    subtrahend = d_col2.selectbox(
        "Subtrahend (Sample B)", options=all_cols, index=default_b
    )
    custom_diff_name = d_col3.text_input(
        "Difference Spectrum Label",
        value=f"{minuend} - {subtrahend}",
    )
    zero_diff_opt = d_col4.checkbox("Zero diff at 490 nm", value=False)

    if st.button("➕ Compute & Store Difference Spectrum", type="primary"):
        diff_col_created = ds_base.compute_difference(
            minuend=minuend,
            subtrahend=subtrahend,
            name=custom_diff_name,
            zero_at=490.0 if zero_diff_opt else None,
        )
        st.success(f"Stored difference spectrum: **{diff_col_created}**")
        st.rerun()

    # Refresh active_ds after any stored differences
    active_ds = (
        ds_base.zero_spectra(reference_wl=zero_ref_wl, in_place=False)
        if apply_zero
        else ds_base.copy()
    )

    if active_ds.difference_columns:
        st.markdown("#### Interactive Difference Plot")
        show_raw_with_diff = st.checkbox(
            "Show two-panel view (Raw spectra on top, Difference spectra on bottom)",
            value=True,
        )
        raw_for_diff_plot = (
            st.multiselect(
                "Raw spectra to show in top panel:",
                options=active_ds.raw_sample_names,
                default=[
                    s
                    for s in (minuend, subtrahend)
                    if s in active_ds.raw_sample_names
                ]
                or active_ds.raw_sample_names[:2],
            )
            if show_raw_with_diff
            else None
        )
        selected_diffs = st.multiselect(
            "Difference spectra to plot:",
            options=active_ds.difference_columns,
            default=active_ds.difference_columns,
        )

        with st.expander("📏 Edit X & Y Axis Ranges", expanded=False):
            t2_xlim, t2_ylim, t2_dylim = _render_axis_controls(
                active_ds,
                "tab2",
                raw_for_diff_plot if show_raw_with_diff else None,
                selected_diffs,
            )

        fig_diff_int = plot_interactive(
            active_ds,
            samples=raw_for_diff_plot if show_raw_with_diff else None,
            difference_samples=selected_diffs,
            title=f"Difference Spectra — {active_ds.source_name}",
            mark_peaks=mark_peaks,
            mark_troughs=mark_troughs,
            peak_prominence=peak_prominence,
            xlim=t2_xlim,
            ylim=t2_ylim,
            diff_ylim=t2_dylim,
        )
        st.plotly_chart(fig_diff_int, use_container_width=True)

        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            "⬇️ Download Difference Interactive Plot (.html)",
            data=fig_diff_int.to_html(include_plotlyjs="cdn"),
            file_name=f"{active_ds.source_name}_difference.html",
            mime="text/html",
        )
        csv_bytes = active_ds.df.write_csv().encode("utf-8")
        dl_col2.download_button(
            "⬇️ Download Polars Dataset with Differences (.csv)",
            data=csv_bytes,
            file_name=f"{active_ds.source_name}_with_differences.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("🧪 Protein Concentration Calculator")
    st.caption(
        r"Calculates $C = \text{dilution} \times \frac{A(\lambda_{\text{target}}) - A(\lambda_{\text{ref}})}{\varepsilon \cdot l}$ "
        r"(or single-wavelength $\frac{A(\lambda_{\text{target}})}{\varepsilon \cdot l}$ if reference subtraction is unchecked). "
        "Works on either a difference spectrum or a raw sample spectrum."
    )

    c_col1, c_col2, c_col3 = st.columns(3)

    # Default to the most recently added difference spectrum if available
    conc_options = (
        list(reversed(active_ds.difference_columns)) + active_ds.raw_sample_names
    )
    conc_spectrum = c_col1.selectbox(
        "Spectrum to analyze:", options=conc_options, index=0
    )

    eps_preset = c_col1.selectbox(
        "Extinction Coefficient (ε) Preset:",
        options=[
            "P450 CO-Difference (91,000 M⁻¹cm⁻¹)",
            "Heme / P420 (44,500 M⁻¹cm⁻¹)",
            "Custom",
        ],
    )
    default_eps = (
        91000.0
        if "91,000" in eps_preset
        else (44500.0 if "44,500" in eps_preset else 91000.0)
    )
    ext_coeff_val = c_col1.number_input(
        "Extinction Coefficient (ε)",
        min_value=1.0,
        value=default_eps,
        step=500.0,
    )
    ext_coeff_unit = c_col1.selectbox(
        "ε Units:", options=["M^-1 cm^-1", "mM^-1 cm^-1"], index=0
    )

    target_mode = c_col2.radio(
        "Target Wavelength Selection:",
        options=["Peak in Wavelength Window", "Exact Wavelength"],
        index=0,
    )
    if target_mode == "Peak in Wavelength Window":
        w_col_a, w_col_b = c_col2.columns(2)
        win_min = w_col_a.number_input("Window Min (nm)", value=445.0, step=1.0)
        win_max = w_col_b.number_input("Window Max (nm)", value=455.0, step=1.0)
        target_wl_arg: float | tuple[float, float] = (win_min, win_max)
    else:
        exact_wl = c_col2.number_input(
            "Target Wavelength (nm)", value=450.0, step=1.0
        )
        target_wl_arg = exact_wl

    use_ref_wl = c_col2.checkbox(
        "Subtract baseline reference wavelength (A_ref)", value=True
    )
    ref_wl_val = c_col2.number_input(
        "Reference Wavelength (nm)",
        value=490.0,
        step=1.0,
        disabled=not use_ref_wl,
    )

    dilution_val = c_col3.number_input(
        "Dilution Factor (e.g. 50 for 1:50)", min_value=0.001, value=50.0, step=1.0
    )
    pathlength_val = c_col3.number_input(
        "Pathlength (cm)", min_value=0.01, value=1.0, step=0.1
    )
    out_unit = c_col3.selectbox("Output Concentration Unit:", options=["uM", "mM", "M"], index=0)

    try:
        conc_res = active_ds.calculate_concentration(
            spectrum=conc_spectrum,
            extinction_coeff=ext_coeff_val,
            target_wl=target_wl_arg,
            reference_wl=ref_wl_val if use_ref_wl else None,
            dilution_factor=dilution_val,
            pathlength_cm=pathlength_val,
            extinction_coeff_unit=ext_coeff_unit,  # type: ignore[arg-type]
            unit=out_unit,  # type: ignore[arg-type]
        )

        is_diff_spec = conc_spectrum in active_ds.difference_columns
        target_win = target_wl_arg if isinstance(target_wl_arg, tuple) else None
        latest_entry = {
            "result": conc_res,
            "is_difference": is_diff_spec,
            "target_window": target_win,
        }
        latest_entry["label"] = _format_conc_label(latest_entry)
        st.session_state.latest_concentration = latest_entry

        spec_badge = "Difference Spectrum (ΔA)" if is_diff_spec else "Single Sample Spectrum (A)"
        st.markdown(
            f"**Active Calculation Equation** — *{conc_spectrum}* (`{spec_badge}`):"
        )
        st.latex(
            _format_concentration_latex(
                conc_res,
                is_difference=is_diff_spec,
                target_window=target_win,
            )
        )

        res_col1, res_col2, res_col3, res_col4 = st.columns(4)
        unit_disp = "µM" if conc_res.unit == "uM" else conc_res.unit
        conc_disp = (
            f"{conc_res.concentration:.2f}"
            if abs(conc_res.concentration) >= 1.0
            else f"{conc_res.concentration:.4g}"
        )
        res_col1.metric(
            "Calculated Concentration",
            f"{conc_disp} {unit_disp}",
        )
        res_col2.metric(
            f"{'ΔA' if is_diff_spec else 'A'}({conc_res.target_wavelength_nm:.0f} nm)",
            f"{conc_res.target_absorbance:.5f}",
        )
        if conc_res.reference_wavelength_nm is not None:
            res_col3.metric(
                f"{'ΔA' if is_diff_spec else 'A'}({conc_res.reference_wavelength_nm:.0f} nm)",
                f"{conc_res.reference_absorbance:.5f}",
            )
        else:
            res_col3.metric("Reference Subtracted", "None")
        res_col4.metric("Net Absorbance Term", f"{conc_res.delta_absorbance:.5f}")

        pin_col1, pin_col2 = st.columns([2.2, 1.0])
        if pin_col1.button(
            "📌 Add / Pin Calculation to Lab Notebook PDF",
            key="pin_conc_btn",
            use_container_width=True,
        ):
            existing_labels = [e["label"] for e in st.session_state.saved_concentrations]
            if latest_entry["label"] in existing_labels:
                idx_existing = existing_labels.index(latest_entry["label"])
                st.session_state.saved_concentrations[idx_existing] = latest_entry
                st.info("Updated existing pinned calculation.")
            else:
                st.session_state.saved_concentrations.append(latest_entry)
                st.success(f"Pinned: **{latest_entry['label']}**")

        if st.session_state.saved_concentrations and pin_col2.button(
            "🗑️ Clear Pinned", key="clear_pinned_conc_btn", use_container_width=True
        ):
            st.session_state.saved_concentrations = []
            st.rerun()

        if st.session_state.saved_concentrations:
            st.caption(
                f"{len(st.session_state.saved_concentrations)} calculation(s) pinned for "
                "**Step 4: Lab Notebook PDF Summary**:"
            )
            for pinned in st.session_state.saved_concentrations:
                st.markdown(f"- `{pinned['label']}`")

        with st.expander("📋 Copyable Text Summary"):
            st.code(conc_res.summary(), language="text")
    except Exception as exc:
        st.warning(f"Could not compute concentration: {exc}")

# ==============================================================================
# TAB 3: PUBLICATION PLOT EXPORT
# ==============================================================================
with tab_pub:
    st.subheader("Minimal Scientific Publication Plot (No Grid, Despined)")

    p_col1, p_col2 = st.columns([1.1, 1.9])
    with p_col1:
        pub_layout = st.radio(
            "Panel Layout:",
            options=[
                "Two-Panel (Raw + Difference)"
                if active_ds.difference_columns
                else "Single-Panel (Selected Spectra)",
                "Single-Panel (Selected Spectra)",
                "Single-Panel (Difference Only)",
            ],
            index=0,
        )

        if pub_layout == "Two-Panel (Raw + Difference)":
            pub_raw_samples = st.multiselect(
                "Top Panel (Raw Spectra):",
                options=active_ds.raw_sample_names,
                default=active_ds.raw_sample_names[:3],
                key="pub_raw_two",
            )
            pub_diff_samples = st.multiselect(
                "Bottom Panel (Difference Spectra):",
                options=active_ds.difference_columns,
                default=active_ds.difference_columns,
                key="pub_diff_two",
            )
        elif pub_layout == "Single-Panel (Difference Only)":
            pub_raw_samples = None
            pub_diff_samples = st.multiselect(
                "Difference Spectra to Plot:",
                options=active_ds.difference_columns or active_ds.sample_names,
                default=active_ds.difference_columns or active_ds.sample_names[:1],
                key="pub_diff_single",
            )
        else:
            pub_raw_samples = st.multiselect(
                "Spectra to Plot:",
                options=active_ds.sample_names,
                default=active_ds.sample_names[:4],
                key="pub_raw_single",
            )
            pub_diff_samples = None

        pub_title = st.text_input("Plot Title (leave blank for journal figures):", value="")
        pub_xlabel = st.text_input("X-Axis Label:", value="Wavelength (nm)")
        pub_ylabel = st.text_input("Y-Axis Label:", value="Absorbance")
        pub_lw = st.slider("Line Width:", min_value=0.8, max_value=3.5, value=1.8, step=0.1)
        f_col_w, f_col_h = st.columns(2)
        fig_w = f_col_w.number_input("Width (in)", min_value=3.0, max_value=14.0, value=6.5, step=0.5)
        fig_h = f_col_h.number_input(
            "Height (in)",
            min_value=2.5,
            max_value=14.0,
            value=6.8 if pub_layout == "Two-Panel (Raw + Difference)" else 4.2,
            step=0.5,
        )

        with st.expander("📏 Edit X & Y Axis Ranges", expanded=False):
            t3_xlim, t3_ylim, t3_dylim = _render_axis_controls(
                active_ds, "tab3", pub_raw_samples, pub_diff_samples
            )

        pm_col1, pm_col2 = st.columns(2)
        pub_mark_pk = pm_col1.checkbox("Annotate Peaks", value=False)
        pub_mark_tr = pm_col2.checkbox("Annotate Troughs", value=False)
        pub_zero_line = st.checkbox("Show y = 0 dotted line on difference panel", value=True)

    with p_col2:
        fig_pub = plot_publication(
            active_ds,
            samples=pub_raw_samples,
            difference_samples=pub_diff_samples,
            title=pub_title if pub_title.strip() else None,
            xlabel=pub_xlabel,
            ylabel=pub_ylabel,
            xlim=t3_xlim,
            ylim=t3_ylim,
            diff_ylim=t3_dylim,
            mark_peaks=pub_mark_pk,
            mark_troughs=pub_mark_tr,
            peak_prominence=peak_prominence,
            show_zero_line=pub_zero_line,
            linewidth=pub_lw,
            figsize=(fig_w, fig_h),
        )
        st.pyplot(fig_pub, use_container_width=False)

        # Prepare vector PDF, SVG, and 300-DPI PNG in memory for instant download
        buf_pdf = io.BytesIO()
        fig_pub.savefig(buf_pdf, format="pdf", bbox_inches="tight")
        buf_svg = io.BytesIO()
        fig_pub.savefig(buf_svg, format="svg", bbox_inches="tight")
        buf_png = io.BytesIO()
        fig_pub.savefig(buf_png, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig_pub)

        exp_c1, exp_c2, exp_c3 = st.columns(3)
        exp_c1.download_button(
            "⬇️ Download Vector PDF",
            data=buf_pdf.getvalue(),
            file_name=f"{active_ds.source_name}_publication.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        exp_c2.download_button(
            "⬇️ Download Vector SVG",
            data=buf_svg.getvalue(),
            file_name=f"{active_ds.source_name}_publication.svg",
            mime="image/svg+xml",
            use_container_width=True,
        )
        exp_c3.download_button(
            "⬇️ Download 300-DPI PNG",
            data=buf_png.getvalue(),
            file_name=f"{active_ds.source_name}_publication.png",
            mime="image/png",
            use_container_width=True,
        )

# ==============================================================================
# TAB 4: PRINTABLE LAB NOTEBOOK PDF SUMMARY
# ==============================================================================
with tab_notebook:
    st.subheader("Printable Lab Notebook PDF Summary")
    st.caption(
        "Formatted for printing, cutting along the dashed border, and gluing directly into a physical lab notebook."
    )

    nb_col1, nb_col2 = st.columns([1.15, 1.85])
    with nb_col1:
        page_preset = st.selectbox(
            "Page Size Preset:",
            options=[
                "Notebook Cut-Out (6.5 × 8.2 in)",
                "Compact Half-Page (6.5 × 6.0 in)",
                "Full US Letter (8.5 × 11.0 in)",
                "Custom Size",
            ],
            index=0,
        )
        if page_preset == "Notebook Cut-Out (6.5 × 8.2 in)":
            nb_page_size = (6.5, 8.2)
        elif page_preset == "Compact Half-Page (6.5 × 6.0 in)":
            nb_page_size = (6.5, 6.0)
        elif page_preset == "Full US Letter (8.5 × 11.0 in)":
            nb_page_size = (8.5, 11.0)
        else:
            sz1, sz2 = st.columns(2)
            nb_w = sz1.number_input("Page Width (in)", min_value=3.5, max_value=14.0, value=6.5, step=0.25)
            nb_h = sz2.number_input("Page Height (in)", min_value=4.0, max_value=14.0, value=8.2, step=0.25)
            nb_page_size = (nb_w, nb_h)

        nb_title = st.text_input(
            "Summary Title:",
            value=f"UV-Vis Summary — {active_ds.source_name}",
            key="nb_title",
        )
        nb_date = st.text_input(
            "Date:",
            value=_default_summary_date(active_ds),
            key="nb_date",
        )
        nb_notes = st.text_area(
            "Experiment / Sample Notes (optional):",
            height=68,
            placeholder="e.g., Buffer, construct, dilution details, notebook page...",
            key="nb_notes",
        )

        nb_raw_samples = st.multiselect(
            "Raw Spectra to Plot:",
            options=active_ds.raw_sample_names,
            default=active_ds.raw_sample_names[:3],
            key="nb_raw_samples",
        )
        if active_ds.difference_columns:
            nb_diff_samples = st.multiselect(
                "Difference Spectra to Plot:",
                options=active_ds.difference_columns,
                default=active_ds.difference_columns,
                key="nb_diff_samples",
            )
        else:
            nb_diff_samples = []
            st.caption("Tip: Compute difference spectra in Step 2 to include a difference panel.")

        with st.expander("📏 Edit X & Y Axis Ranges", expanded=False):
            t4_xlim, t4_ylim, t4_dylim = _render_axis_controls(
                active_ds,
                "tab4",
                nb_raw_samples or None,
                nb_diff_samples or None,
            )

        # Concentration calculations available for inclusion
        if st.session_state.saved_concentrations:
            avail_conc_entries = st.session_state.saved_concentrations
        elif st.session_state.latest_concentration is not None:
            avail_conc_entries = [st.session_state.latest_concentration]
        else:
            avail_conc_entries = []

        if avail_conc_entries:
            conc_by_label = {e["label"]: e["result"] for e in avail_conc_entries}
            selected_conc_labels = st.multiselect(
                "Concentration Calculations to Include:",
                options=list(conc_by_label.keys()),
                default=list(conc_by_label.keys()),
                key="nb_selected_concs",
            )
            nb_conc_results = [conc_by_label[lbl] for lbl in selected_conc_labels]
            if not st.session_state.saved_concentrations:
                st.caption(
                    "Showing your latest Step 2 calculation. Use **📌 Add / Pin Calculation** "
                    "in Step 2 to include multiple calculations."
                )
        else:
            nb_conc_results = []
            st.caption("No concentration calculations yet (configure in Step 2).")

        opt_c1, opt_c2 = st.columns(2)
        nb_mark_peaks = opt_c1.checkbox("Annotate Peaks on Plot", value=True, key="nb_mark_pk")
        nb_mark_troughs = opt_c2.checkbox(
            "Annotate Troughs on Plot",
            value=bool(nb_diff_samples),
            key="nb_mark_tr",
        )
        opt_c3, opt_c4 = st.columns(2)
        nb_ext_table = opt_c3.checkbox(
            "Include Peaks & Troughs Table", value=True, key="nb_ext_tbl"
        )
        nb_trim_border = opt_c4.checkbox(
            "Include Dashed Cut/Trim Border",
            value=(page_preset != "Full US Letter (8.5 × 11.0 in)"),
            key="nb_trim_border",
        )

    with nb_col2:
        fig_nb = create_notebook_summary_figure(
            active_ds,
            samples=nb_raw_samples,
            difference_samples=nb_diff_samples,
            concentration_results=nb_conc_results,
            title=nb_title,
            date_str=nb_date,
            notes=nb_notes,
            zero_reference_wl=zero_ref_wl if apply_zero else None,
            xlim=t4_xlim,
            ylim=t4_ylim,
            diff_ylim=t4_dylim,
            mark_peaks=nb_mark_peaks,
            mark_troughs=nb_mark_troughs,
            include_extrema_table=nb_ext_table,
            peak_prominence=peak_prominence,
            page_size=nb_page_size,
            draw_trim_border=nb_trim_border,
        )

        nb_pdf_buf = io.BytesIO()
        fig_nb.savefig(nb_pdf_buf, format="pdf", facecolor="white")
        nb_png_buf = io.BytesIO()
        fig_nb.savefig(nb_png_buf, format="png", dpi=300, facecolor="white")

        dl_nb1, dl_nb2 = st.columns(2)
        dl_nb1.download_button(
            "⬇️ Download Printable Lab Notebook Summary (.pdf)",
            data=nb_pdf_buf.getvalue(),
            file_name=f"{active_ds.source_name}_lab_notebook_summary.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
        dl_nb2.download_button(
            "⬇️ Download Summary Image (.png, 300 DPI)",
            data=nb_png_buf.getvalue(),
            file_name=f"{active_ds.source_name}_lab_notebook_summary.png",
            mime="image/png",
            use_container_width=True,
        )

        st.pyplot(fig_nb, use_container_width=True)
        plt.close(fig_nb)
