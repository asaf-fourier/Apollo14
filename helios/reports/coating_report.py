"""Standalone coating/system diagnostics report with offline Plotly assets."""

from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from helios.photometry import chromaticity_xy_np


def _table(headers, rows):
    def display(value):
        if value is None:
            return "—"
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    return (
        "<table><tr>"
        + "".join(f"<th>{escape(x)}</th>" for x in headers)
        + "</tr>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(display(x))}</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</table>"
    )


def _thickness_limit(summary, record, layer_index, layer):
    """± thickness of one film: per-film limits (current) or one fraction (older runs)."""
    configuration = summary["tolerance"]["configuration"]
    limits = configuration.get("thickness_limits_nm")
    if limits is not None:
        return limits[f"mirror_{record['index']}"][layer_index]
    return layer["thickness_nm"] * configuration["thickness_fraction"]


def _thickness_description(summary):
    configuration = summary["tolerance"]["configuration"]
    if "thickness_tolerance" in configuration:
        return str(configuration["thickness_tolerance"])
    return f"±{100 * configuration['thickness_fraction']:g}% of each film"


def _mirror_yield_section(summary, design):
    """Per-mirror coating yield: this analysis's draws next to the design run's."""
    configuration = summary["tolerance"]["configuration"]
    color_spec = configuration.get("coating_max_luminance_error_limit") is not None
    targets = {record["index"]: record["target_reflectance"]["values"] for record in design["mirrors"]}

    def percent(value, digits=1):
        return "—" if value is None else f"{100 * value:.{digits}f}%"

    def number(value):
        return "—" if value is None else f"{value:.4f}"

    def spread(percentiles, formatter):
        percentiles = percentiles or {}
        return f"{formatter(percentiles.get('p50'))} / {formatter(percentiles.get('p95'))}"

    rows = []
    for mirror in summary["mirrors"]:
        saved_tolerance = mirror.get("saved_tolerance_validation") or {}
        row = [f"M{mirror['mirror']}", percent(float(np.mean(targets[mirror["mirror"]])), 2)]
        if color_spec:
            row += [percent(mirror["max_luminance_error"]), number(mirror["max_delta_xy"]),
                    spread(mirror.get("luminance_error_percentiles"), percent),
                    spread(mirror.get("delta_xy_percentiles"), number)]
        else:
            row += [percent(mirror["max_rs_error"], 2),
                    spread(mirror.get("rs_max_error_percentiles"), lambda v: percent(v, 2))]
        row += [percent(mirror.get("tolerance_pass_fraction")),
                percent(saved_tolerance.get("yield_fraction"))]
        rows.append(row)
    headers = ["Mirror", "Mean target R"]
    headers += (["Nominal luminance error", "Nominal white Δxy",
                 "Built luminance error P50 / P95", "Built white Δxy P50 / P95"] if color_spec
                else ["Nominal max |Rs − target|", "Built max |Rs − target| P50 / P95"])
    headers += [f"Coating yield ({summary['tolerance']['samples']} builds)", "Design-run yield"]
    all_pass = summary["tolerance"].get("all_mirrors_coating_pass_fraction")
    spec = configuration.get("coating_spec") or (
        f"max |Rs − target| ≤ {100 * configuration['coating_max_rs_error_limit']:.1f} pp")
    return (
        "<h2>Yield per mirror</h2>"
        + _table(headers, rows)
        + f"<p>A wafer passes when {escape(spec)}. Thickness errors: "
        f"{escape(str(configuration['thickness_tolerance']))}. "
        "Coating yield uses this analysis's draws; design-run yield is the coating "
        "designer's own Monte Carlo (its sample count and angle grid), for comparison. "
        + (f"All {len(summary['mirrors'])} mirrors pass together in {percent(all_pass)} of "
           "simulated builds (each wafer drawn independently)." if all_pass is not None else "")
        + "</p>"
    )


def render_coating_report(run_dir, summary, arrays, design):
    run_dir = Path(run_dir)
    body = [
        "<h1>Perseus coating and manufacturing analysis</h1>",
        "<p>Predicted manufactured performance from physical thin-film models; no measured coating data is implied.</p>",
    ]
    body.append(
        "<h2>Findings</h2><ul>"
        + "".join(f"<li>{escape(item)}</li>" for item in summary["issues"])
        + "</ul>"
    )
    body.append(
        "<h2>Actual saved system and trace conditions</h2>"
        + _table(["Setting", "Value"], [(k, str(v)) for k, v in summary["provenance"].items()])
    )
    if summary.get("system_geometry"):
        body.append(
            "<h3>Saved surface geometry (mm)</h3>"
            + _table(
                ["Element", "Type", "Position", "Normal", "Width × height", "Clear opening"],
                [
                    [
                        element["name"],
                        element["type"],
                        element["position"],
                        element["normal"],
                        f"{element['width']} × {element['height']}",
                        f"{element['inner_width']} × {element['inner_height']}",
                    ]
                    for element in summary["system_geometry"]
                ],
            )
        )
    body.append(
        "<p>Reflection and transmission are evaluated at each field direction and wavelength. "
        "Upstream attenuation applies only to the finite mirror patches each ray actually crosses. "
        "s and p intensities propagate separately through the stack before mixing.</p>"
    )
    body.append(
        "<h2>Ideal versus nominal physical coating</h2>"
        + _table(
            ["Metric", "Ideal target", "Nominal coating"],
            [(k, summary["ideal"].get(k), summary["nominal"].get(k))
             for k in [*summary["ideal"],
                       *(k for k in summary["nominal"] if k not in summary["ideal"])]],
        )
    )
    body.append(
        "<p>Brightness is photometric window-mean intensity divided by total in-band projector input. "
        "Window means overlap and must not be summed as efficiency. Raw eyebox and full detector "
        "efficiencies instead use unique ray flux. Dark samples fail coverage and color criteria.</p>"
    )
    figs = []
    nx, ny = summary["sampling"]["eyebox_nx"], summary["sampling"]["eyebox_ny"]
    ideal = arrays["ideal_brightness"].mean(axis=1).reshape(ny, nx)
    nominal = arrays["nominal_brightness"].mean(axis=1).reshape(ny, nx)
    fig = make_subplots(
        rows=1, cols=3, subplot_titles=["Ideal target", "Nominal coating", "Nominal − ideal"]
    )
    for col, values in enumerate([ideal, nominal, nominal - ideal], 1):
        fig.add_trace(
            go.Heatmap(
                z=values,
                x=arrays["pupil_x_mm"],
                y=arrays["pupil_y_mm"],
                coloraxis="coloraxis2" if col == 3 else "coloraxis",
            ),
            1,
            col,
        )
    fig.update_layout(
        title="Eyebox brightness: mean over FOV",
        coloraxis={"colorscale": "Viridis"},
        coloraxis2={"colorscale": "RdBu", "cmid": 0, "colorbar": {"x": 1.15}},
        height=410,
    )
    fig.update_xaxes(title_text="Eye position x / mm")
    fig.update_yaxes(title_text="Eye position y / mm")
    figs.append(fig)
    # Coating-induced color change at every eyebox cell / FOV point. The panel's
    # own white is not D65, so distance from D65 would mostly show the panel.
    color_shift = np.linalg.norm(
        chromaticity_xy_np(arrays["nominal_response"], arrays["wavelengths_nm"])
        - chromaticity_xy_np(arrays["ideal_response"], arrays["wavelengths_nm"]),
        axis=-1,
    )
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Mean brightness by FOV", "Nominal color shift from ideal by FOV"],
    )
    for name in ("ideal", "nominal"):
        fig.add_trace(go.Scatter(y=arrays[f"{name}_brightness"].mean(axis=0), name=name), 1, 1)
    for statistic, values in (("max over eyebox", color_shift.max(axis=0)),
                              ("mean over eyebox", color_shift.mean(axis=0))):
        fig.add_trace(go.Scatter(y=values, name=f"Δxy {statistic}"), 1, 2)
    fig.update_yaxes(title_text="Relative brightness", row=1, col=1)
    fig.update_yaxes(title_text="CIE xy shift from ideal", row=1, col=2)
    fig.update_layout(height=360, title="Field dependence (FOV index maps to saved scan_angles)")
    figs.append(fig)
    body.append(
        "<h2>Manufacturing tolerance assumptions and outcomes</h2>"
        + _table(
            ["Assumption", "Value"],
            [(k, str(v)) for k, v in summary["tolerance"]["configuration"].items()],
        )
    )
    if summary["tolerance"]["samples"]:
        body.append(
            _table(
                ["Metric", "P05", "P50", "P95", "Minimum", "Maximum"],
                [
                    [k, v["p05"], v["p50"], v["p95"], v["min"], v["max"]]
                    for k, v in summary["tolerance"]["percentiles"].items()
                ],
            )
        )
        body.append(
            "<p>Conditional simulated system pass fraction: "
            f"{summary['tolerance']['system_pass_fraction']:.3%}. This is not a supplier yield estimate. "
            "The separate coating pass fractions use the recorded maximum Rs-error criterion.</p>"
        )
        body.append(_mirror_yield_section(summary, design))
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["P05 brightness across builds", "P95 brightness across builds"],
        )
        for col, q in enumerate([5, 95], 1):
            values = (
                np.percentile(arrays["tolerance_brightness"], q, axis=0)
                .mean(axis=1)
                .reshape(ny, nx)
            )
            fig.add_trace(
                go.Heatmap(
                    z=values, x=arrays["pupil_x_mm"], y=arrays["pupil_y_mm"], coloraxis="coloraxis"
                ),
                1,
                col,
            )
        fig.update_layout(
            height=410,
            title="Tolerance maps (pointwise percentiles, then FOV average)",
            coloraxis={"colorscale": "Viridis"},
        )
        figs.append(fig)
        fig = go.Figure(go.Histogram(x=arrays["tolerance_metrics_mean_brightness"], nbinsx=20))
        fig.add_vline(x=summary["nominal"]["mean_brightness"], line_dash="dash")
        fig.update_layout(
            title="Distribution of mean eyebox brightness; dashed = nominal",
            xaxis_title="Relative brightness",
            height=350,
        )
        figs.append(fig)
    else:
        body.append(
            "<p>No tolerance samples requested. Nominal analysis only; no yield is claimed.</p>"
        )
    body.append(
        "<h2>Per-wafer diagnostics</h2>"
        + _table(
            [
                "Mirror",
                "Actual AOI min / °",
                "AOI max / °",
                "Max nominal Rs error (spec)",
                "Max Rs error, full band",
                "Max absorption",
                "TMM replay error",
                "Tolerance coating pass",
                "Out-of-support index draws",
            ],
            [
                [
                    m.get(k)
                    for k in (
                        "mirror",
                        "aoi_min_deg",
                        "aoi_max_deg",
                        "max_rs_error",
                        "max_rs_error_full_band",
                        "max_absorption",
                        "reconstruction_error",
                        "tolerance_pass_fraction",
                        "index_draws_outside_support",
                    )
                ]
                for m in summary["mirrors"]
            ],
        )
        + (f"<p>Spec Rs error is judged on: {escape(summary['mirrors'][0]['max_rs_error_spec'])}. "
           "The full-band column covers all 420–680 nm and the widened AOI grid, including "
           "wavelengths where the panel emits almost nothing.</p>"
           if summary["mirrors"] and summary["mirrors"][0].get("max_rs_error_spec") else "")
    )
    fig = make_subplots(
        rows=(len(design["mirrors"]) + 1) // 2,
        cols=2,
        subplot_titles=[f"Mirror {i}" for i in range(len(design["mirrors"]))],
    )
    for i in range(len(design["mirrors"])):
        wavelengths = arrays["coating_wavelengths_nm"]
        record = next(record for record in design["mirrors"] if record["index"] == i)
        if "target_reflectance" in record:
            target = record["target_reflectance"]
            fig.add_trace(
                go.Scatter(
                    x=wavelengths,
                    y=np.interp(wavelengths, target["wavelengths_nm"], target["values"]),
                    name="Target Rs",
                    line={"color": "black", "dash": "dash"},
                    showlegend=i == 0,
                ),
                i // 2 + 1,
                i % 2 + 1,
            )
        for channel, label in [(0, "Rs"), (1, "Rp")]:
            values = arrays["nominal_grid_r"][i, ..., channel]
            for curve, style in [(values.min(axis=1), "dot"), (values.max(axis=1), "solid")]:
                fig.add_trace(
                    go.Scatter(
                        x=wavelengths,
                        y=curve,
                        name=f"{label} AOI envelope",
                        line={"dash": style},
                        showlegend=i == 0,
                    ),
                    i // 2 + 1,
                    i % 2 + 1,
                )
    fig.update_layout(
        height=1050, title="Nominal s/p reflectance envelopes over characterized AOI (fractions)"
    )
    figs.append(fig)
    # Keep the original analysis's per-cell drill-down, using relative units.
    scan = arrays["scan_angles"]
    fov_x = np.degrees(scan[0, :, 0])
    fov_y = np.degrees(scan[:, 0, 1])
    cell_values = [arrays["ideal_brightness"], arrays["nominal_brightness"], color_shift]
    drill = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=["Ideal brightness", "Nominal brightness", "Color shift from ideal"],
    )
    maximum = max(arrays["ideal_brightness"].max(), arrays["nominal_brightness"].max())
    for column, values in enumerate(cell_values, 1):
        drill.add_trace(
            go.Heatmap(
                x=fov_x,
                y=fov_y,
                z=values[0].reshape(scan.shape[:2]),
                zmin=0,
                zmax=maximum if column < 3 else float(color_shift.max()),
                showscale=False,
            ),
            1,
            column,
        )
    steps = []
    for cell in range(nx * ny):
        label = (
            f"({arrays['pupil_x_mm'][cell % nx]:.1f}, {arrays['pupil_y_mm'][cell // nx]:.1f}) mm"
        )
        steps.append(
            dict(
                method="update",
                label=str(cell),
                args=[
                    {"z": [values[cell].reshape(scan.shape[:2]) for values in cell_values]},
                    {"title": f"Cell {cell} at {label}: FOV detail"},
                ],
            )
        )
    drill.update_layout(
        title="Per-cell FOV detail: select an eye position",
        height=440,
        sliders=[dict(steps=steps, currentvalue={"prefix": "Cell "})],
    )
    drill.update_xaxes(title_text="FOV x / degrees")
    drill.update_yaxes(title_text="FOV y / degrees")
    figs.append(drill)
    contribution = go.Figure()
    for name in ("ideal", "nominal"):
        parts = arrays[f"{name}_mirror_contributions"]
        # Last row is flux on the full detector, not an overlapping window sum.
        weights = arrays["luminance_weights"]
        fractions = (
            np.einsum("maw,w->m", parts[:, -1], weights) / parts.shape[2] / arrays["input_flux"]
        )
        contribution.add_trace(
            go.Bar(x=[f"M{i}" for i in range(len(parts))], y=fractions, name=name)
        )
    contribution.update_layout(
        title="Per-mirror contribution to full-detector photometric efficiency",
        barmode="group",
        height=380,
    )
    figs.append(contribution)
    loss = go.Figure()
    for index in range(len(design["mirrors"])):
        absorbed = (
            1 - arrays["nominal_grid_r"][index, ..., 0] - arrays["nominal_grid_t"][index, ..., 0]
        )
        loss.add_trace(
            go.Scatter(x=arrays["coating_wavelengths_nm"], y=absorbed.max(axis=1), name=f"M{index}")
        )
    loss.update_layout(
        title="Maximum s-polarized coating absorption over AOI",
        xaxis_title="Wavelength / nm",
        yaxis_title="Absorbed fraction",
        height=400,
    )
    figs.append(loss)
    body.append("<h2>Plots</h2>")
    for index, fig in enumerate(figs):
        body.append(fig.to_html(full_html=False, include_plotlyjs=index == 0))
    body.append(
        "<h2>Film prescriptions and uncertainty</h2><p>Layer 1 faces incident glass. Deposit in reverse "
        "order onto substrate. n/k below are physical values at 550 nm. ± thickness is the hard "
        f"manufacturing limit used here ({escape(_thickness_description(summary))}).</p>"
        + ("<p>Recipe n is the tunable-film design index (PLD TiO₂ at 550 nm, Al₂O₃ at 600 nm); "
           "σ applies to that recipe index, not a hard bound on n(550).</p>"
           if any(layer.get("refractive_index") is not None
                  for record in design["mirrors"] for layer in record["result"]["layers"])
           else "")
    )
    for record in sorted(design["mirrors"], key=lambda m: m["index"]):
        body.append(
            f"<h3>Wafer M{record['index']}</h3>"
            + _table(
                [
                    "Optical layer",
                    "Material",
                    "Thickness / nm",
                    "± thickness / nm",
                    "n(550)",
                    "k(550)",
                    "Recipe n",
                ],
                [
                    [
                        i + 1,
                        l["material"],
                        l["thickness_nm"],
                        _thickness_limit(summary, record, i, l),
                        l["n"],
                        l["k"],
                        l["refractive_index"],
                    ]
                    for i, l in enumerate(record["result"]["layers"])
                ],
            )
        )
    body.append(
        "<h2>Model scope and limitations</h2><ul>"
        + "".join(f"<li>{escape(x)}</li>" for x in summary["limitations"])
        + "</ul>"
    )
    body.append(
        '<h2>Data and reproducibility</h2><p><a href="analysis.json">Analysis JSON</a> · '
        '<a href="analysis_arrays.npz">Responses and tolerance maps</a> · '
        '<a href="tolerance_samples.csv">Per-build metrics</a> · '
        '<a href="tolerance_parameters.npz">Physical perturbations</a> · '
        '<a href="coating_design.json">Source coating</a> · '
        '<a href="source_optimization_report.json">Source system</a></p>'
    )
    output = run_dir / "coating_analysis.html"
    output.write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>Perseus coating analysis</title>'
        "<style>body{font:15px system-ui;max-width:1250px;margin:40px auto;color:#183247;padding:20px}"
        "h1,h2{color:#087d83}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:13px}"
        "td,th{border:1px solid #dce5eb;text-align:left;padding:8px;overflow-wrap:anywhere}"
        "th{background:#edf5f6}li{margin:8px 0}p{line-height:1.6}</style></head><body>"
        + "\n".join(body)
        + "</body></html>"
    )
    return output
