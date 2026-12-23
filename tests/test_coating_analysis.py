"""Regression checks for physical-coating analysis, independent of saved reports."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from apollo14.binning import bin_hits_to_nearest_bounded, make_sample_lattice
from apollo14.elements.partial_mirror import PreparedMirrorStackSeg, PreparedReflectMirrorSeg
from apollo14.materials import agc_m074
from apollo14.perseus import (
    PERSEUS_LIGHT_POSITION,
    PERSEUS_PROJECTOR_DIRECTION,
    build_perseus_system,
)
from apollo14.projector import FovGrid, Projector
from apollo14.route import Route
from apollo14.trace import prepare_route, trace_rays
from apollo14.units import nm
from helios.coating_analysis import (
    AnalysisContext,
    build_geometry_cache,
    combine_paths,
    incidence_angles,
    interpolate_coating,
    load_context,
    restore_system,
    window_mean,
)
from helios.coating_tolerance import perturb_parameters
from helios.io import ScanConfig, _serialize_system, save_run
from helios.merit import build_combiner_branch_routes
from helios.photometry import luminance_weights_np


def test_paths_use_only_intersected_upstream_mirrors_and_physical_transmission():
    cache = {(0, 0): np.ones((1, 1, 1)), (1, 0): np.ones((1, 1, 1)), (1, 1): np.ones((1, 1, 1))}
    reflection = np.array([0.2, 0.4]).reshape(2, 1, 1, 1).repeat(2, axis=-1)
    transmission = np.array([0.3, 0.5]).reshape(2, 1, 1, 1).repeat(2, axis=-1)
    actual, parts = combine_paths(cache, reflection, transmission)
    assert actual.item() == pytest.approx(0.2 + 0.4 + 0.3 * 0.4)
    assert parts[1].item() == pytest.approx(0.4 + 0.3 * 0.4)


def test_unpolarized_light_is_mixed_after_channel_cascades():
    cache = {(1, 1): np.ones((1, 1, 1))}
    reflection = np.array([[0.1, 0.9], [0.8, 0.2]]).reshape(2, 1, 1, 2)
    transmission = np.array([[0.9, 0.1], [0.2, 0.8]]).reshape(2, 1, 1, 2)
    result, _ = combine_paths(cache, reflection, transmission, 0.5)
    assert result.item() == pytest.approx(0.5 * (0.9 * 0.8 + 0.1 * 0.2))
    assert result.item() != pytest.approx(0.5 * 0.5)


def test_actual_aoi_interpolation_and_no_extrapolation():
    wavelengths = np.array([400.0, 600.0])
    angles = np.array([40.0, 60.0])
    table = wavelengths[:, None] / 1000 + angles[None, :] / 100
    actual = interpolate_coating(
        wavelengths, angles, table, [450.0, 550.0], np.array([[45.0, 55.0]])
    )
    np.testing.assert_allclose(actual, [[0.9, 1.1]])
    with pytest.raises(ValueError):
        interpolate_coating(wavelengths, angles, table, [450.0], np.array([[61.0]]))


def test_tolerance_draws_are_bounded_reproducible_and_zero_errors_are_identity():
    thickness = np.array([20.0, 200.0, 80.0])
    indices = np.array([2.0, 1.5, 2.4])
    first = perturb_parameters(
        thickness, indices, np.random.default_rng(8), 0.01, 0.005, "independent"
    )
    second = perturb_parameters(
        thickness, indices, np.random.default_rng(8), 0.01, 0.005, "independent"
    )
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)
    assert np.all(np.abs(first[0] / thickness - 1) <= 0.01)
    same = perturb_parameters(thickness, indices, np.random.default_rng(8), 0, 0, "independent")
    np.testing.assert_array_equal(same[0], thickness)
    np.testing.assert_array_equal(same[1], indices)
    correlated, _ = perturb_parameters(
        thickness, indices, np.random.default_rng(8), 0.01, 0.005, "wafer"
    )
    np.testing.assert_allclose(correlated / thickness, np.full(3, correlated[0] / thickness[0]))


@pytest.mark.parametrize("legacy_names", [False, True])
def test_restore_uses_saved_positions_dimensions_and_face_coatings(legacy_names):
    system = build_perseus_system(glass_material=agc_m074, num_mirrors=3)
    serialized = _serialize_system(system)
    if legacy_names:
        serialized["env_material"] = "air"
        for element in serialized["elements"]:
            if element["type"] == "GlassBlock":
                element["material"] = "agc_m074"
    mirror = next(e for e in serialized["elements"] if e["name"] == "mirror_1")
    mirror["position"][0] += 1.234
    mirror["width"] = 9.876
    restored = restore_system(serialized)
    np.testing.assert_allclose(restored.resolve("mirror_1").position, mirror["position"])
    assert restored.resolve("mirror_1").width == 9.876
    assert float(
        restored.resolve(("chassis", "top")).coating_reflectance.values[0]
    ) == pytest.approx(0.005)


@pytest.fixture
def context():
    system = build_perseus_system(glass_material=agc_m074, num_mirrors=3)
    projector = Projector.uniform(
        PERSEUS_LIGHT_POSITION,
        PERSEUS_PROJECTOR_DIRECTION,
        10.0,
        2.0,
        9,
        5,
        spectrum=(jnp.array([420.0, 680.0]) * nm, jnp.ones(2)),
    )
    fov = FovGrid(projector.direction, 0.06, 0.08, 2, 2)
    wavelengths = np.array([500.0, 600.0])
    weights = luminance_weights_np(wavelengths)
    return AnalysisContext(
        system,
        projector,
        fov,
        wavelengths,
        {"half_x": 4.0, "half_y": 4.0, "nx": 4, "ny": 4},
        3,
        {"merit_config": {"target_relative": 0.001}},
        float(projector.nx * projector.ny * weights.sum()),
        weights,
    )


def test_cached_geometry_matches_direct_absorbing_angle_dependent_trace(context):
    cache = build_geometry_cache(context, 3, progress=lambda _: None)
    angles = incidence_angles(context)
    reflection = np.repeat((0.05 + angles / 1000)[..., None], 2, axis=-1)
    transmission = np.repeat((0.80 - angles / 1000)[..., None], 2, axis=-1)
    actual, _ = combine_paths(cache, reflection, transmission)
    pupil = context.system.resolve("pupil")
    lattice = make_sample_lattice(pupil.position, pupil.normal, 6.0, 6.0, 6, 6)
    direct = np.zeros_like(actual)
    for mirror, route in enumerate(build_combiner_branch_routes(context.system, 3)):
        for wave_index, wavelength in enumerate(context.wavelengths_nm):
            for angle_index, direction in enumerate(context.fov.flat_directions):
                prepared = prepare_route(route, wavelength * nm)
                segments = []
                for segment in prepared.segments:
                    if isinstance(segment, PreparedMirrorStackSeg):
                        segment = segment._replace(
                            reflectance=jnp.array(
                                1 - transmission[:mirror, angle_index, wave_index, 0]
                            )
                        )
                    elif isinstance(segment, PreparedReflectMirrorSeg):
                        segment = segment._replace(
                            reflectance=jnp.asarray(reflection[mirror, angle_index, wave_index, 0])
                        )
                    segments.append(segment)
                traced = trace_rays(
                    Route(tuple(segments)),
                    context.projector.generate_rays(
                        direction=direction, wavelength=wavelength * nm
                    ),
                )
                binned = np.asarray(bin_hits_to_nearest_bounded(traced, lattice))
                direct[:16, angle_index, wave_index] += window_mean(binned, 6, 6, 3)
                direct[16, angle_index, wave_index] += binned.reshape(6, 6)[1:5, 1:5].sum()
                direct[17, angle_index, wave_index] += np.where(
                    traced.valids[:, -1], traced.final_intensity, 0
                ).sum()
    assert np.max(actual) > 0
    np.testing.assert_allclose(actual, direct, atol=2e-6, rtol=2e-5)


def test_source_replay_uses_saved_projector_and_sampling(tmp_path, context):
    scan = ScanConfig(context.projector.direction, 0.06, 0.08, 2, 2)
    save_run(
        tmp_path,
        context.system,
        context.projector,
        scan,
        response=jnp.zeros((16, 4, 2)),
        wavelengths_nm=context.wavelengths_nm,
        pupil_x_mm=jnp.arange(4),
        pupil_y_mm=jnp.arange(4),
        scan_angles=context.fov.angles_grid,
    )
    report = {
        "system": _serialize_system(context.system),
        "eyebox": context.eyebox,
        "merit_config": {"target_relative": 0.001},
    }
    (tmp_path / "optimization_report.json").write_text(json.dumps(report))
    restored = load_context(tmp_path)
    assert restored.projector.nx == 9 and restored.projector.ny == 5
    np.testing.assert_array_equal(restored.wavelengths_nm, [500, 600])
    assert restored.fov.num_x == 2
    with pytest.raises(ValueError, match="odd"):
        load_context(tmp_path, window_cells=2)


def test_report_contains_tolerances_and_offline_per_cell_diagnostics(tmp_path):
    from helios.reports.coating_report import render_coating_report

    response = np.ones((1, 4, 2))
    arrays = {
        "ideal_response": response,
        "nominal_response": response,
        "ideal_brightness": np.ones((1, 4)),
        "nominal_brightness": np.ones((1, 4)),
        "ideal_color": np.zeros((1, 4)),
        "nominal_color": np.zeros((1, 4)),
        "pupil_x_mm": np.array([0]),
        "pupil_y_mm": np.array([0]),
        "scan_angles": np.array([[[-0.1, -0.1], [0.1, -0.1]], [[-0.1, 0.1], [0.1, 0.1]]]),
        "wavelengths_nm": np.array([500.0, 600.0]),
        "coating_wavelengths_nm": np.array([500.0, 600.0]),
        "nominal_grid_r": np.full((1, 2, 2, 2), 0.1),
        "nominal_grid_t": np.full((1, 2, 2, 2), 0.8),
        "ideal_mirror_contributions": np.ones((1, 3, 4, 2)),
        "nominal_mirror_contributions": np.ones((1, 3, 4, 2)),
        "luminance_weights": np.ones(2),
        "input_flux": 10.0,
    }
    details = dict.fromkeys(
        [
            "mirror",
            "aoi_min_deg",
            "aoi_max_deg",
            "max_rs_error",
            "max_absorption",
            "reconstruction_error",
            "tolerance_pass_fraction",
            "index_draws_outside_support",
        ],
        0,
    )
    summary = {
        "issues": ["example finding"],
        "provenance": {"source": "<saved>"},
        "ideal": {"mean_brightness": 1.0},
        "nominal": {"mean_brightness": 1.0},
        "sampling": {"eyebox_nx": 1, "eyebox_ny": 1},
        "tolerance": {"configuration": {"thickness_fraction": 0.01}, "samples": 0},
        "mirrors": [details],
        "limitations": ["geometry fixed"],
    }
    design = {
        "mirrors": [
            {
                "index": 0,
                "result": {
                    "layers": [
                        {
                            "material": "PLD_TiO2",
                            "thickness_nm": 20.0,
                            "n": 2.0,
                            "k": 0.0,
                            "refractive_index": 2.0,
                        }
                    ]
                },
            }
        ]
    }
    path = render_coating_report(tmp_path, summary, arrays, design)
    content = path.read_text()
    assert "Manufacturing tolerance assumptions" in content
    assert "Per-cell FOV detail" in content
    assert "&lt;saved&gt;" in content
    assert "<script src=" not in content
    assert "No tolerance samples requested" in content


@pytest.mark.parametrize("tunable", [False, True])
def test_saved_atlas_coating_reconstruction_with_fixed_and_tunable_films(tunable):
    import jax.numpy as jnp
    from atlas import Layer, Materials
    from atlas.core.stack import Stack
    from atlas.core.tmm import _precompute_fixed_nk_data, compute_rt_polarized

    from helios.coating_tolerance import CoatingModel

    medium = Materials.AGC_M074 if tunable else Materials.moveon.MR10
    film = Layer(Materials.pld.TiO2 if tunable else Materials.moveon.TiO2,
                 thickness=80.0, refractive_index=2.3 if tunable else None)
    stack = Stack([Layer(medium), film, Layer(medium)])
    wavelengths = np.array([450.0, 550.0, 650.0])
    angles = np.array([40.0, 50.0])
    reflection, transmission = map(np.asarray, compute_rt_polarized(
        stack, jnp.asarray(wavelengths) * 1e-9, jnp.deg2rad(jnp.asarray(angles)),
        stack.get_thickness_array(), stack.get_tunable_n_array(),
        _precompute_fixed_nk_data(stack)))
    index = film.index_at(550)
    record = {"result": {
        "incident_medium": medium.name, "substrate": medium.name,
        "layers": [{"material": film.material.name, "thickness_nm": film.thickness,
                    "refractive_index": film.refractive_index,
                    "n": float(index.real), "k": float(index.imag)}],
        "achieved_reflectance": {"wavelengths_nm": wavelengths, "angles_deg": angles,
                                 "s_values": reflection[..., 0], "p_values": reflection[..., 1]},
        "achieved_transmittance": {"s_values": transmission[..., 0],
                                   "p_values": transmission[..., 1]},
    }}
    model = CoatingModel(record, wavelengths, angles)
    actual_r, actual_t = model.evaluate()
    np.testing.assert_allclose(actual_r, reflection, atol=2e-6)
    np.testing.assert_allclose(actual_t, transmission, atol=2e-6)
    assert model.outside_index_support(model.indices) == 0
    assert model.index_bounds.shape == (int(tunable), 2)
    assert model.stack.layers[0].material is medium


def test_absolute_thickness_limits_are_bounded_and_match_fraction_draws():
    thickness = np.array([20.0, 200.0, 80.0])
    indices = np.array([2.0, 1.5, 2.4])
    absolute, _ = perturb_parameters(thickness, indices, np.random.default_rng(3), 0, 0,
                                     "independent", limits_nm=np.full(3, 1.0))
    assert np.all(np.abs(absolute - thickness) <= 1.0)
    # A relative limit passed as nm draws exactly what the fraction path draws.
    via_fraction, _ = perturb_parameters(thickness, indices, np.random.default_rng(3), 0.01, 0,
                                         "independent")
    via_limits, _ = perturb_parameters(thickness, indices, np.random.default_rng(3), 0, 0,
                                       "independent", limits_nm=0.01 * thickness)
    np.testing.assert_allclose(via_fraction, via_limits, rtol=0, atol=1e-12)
    wafer, _ = perturb_parameters(thickness, indices, np.random.default_rng(3), 0, 0, "wafer",
                                  limits_nm=np.full(3, 1.0))
    np.testing.assert_allclose(wafer - thickness, np.full(3, wafer[0] - thickness[0]))
    with pytest.raises(ValueError):
        perturb_parameters(thickness, indices, np.random.default_rng(3), 0, 0, "independent",
                           limits_nm=np.array([25.0, 1.0, 1.0]))


def test_thickness_limits_priority():
    from helios.coating_tolerance import thickness_limits_nm
    saved = {"result": {"layers": [{"thickness_nm": 20.0, "thickness_tolerance_plus_minus_nm": 1.0},
                                   {"thickness_nm": 100.0, "thickness_tolerance_plus_minus_nm": 1.0}]}}
    legacy = {"result": {"layers": [{"thickness_nm": 20.0}, {"thickness_nm": 100.0}]}}
    np.testing.assert_allclose(thickness_limits_nm(saved)[0], [1.0, 1.0])
    np.testing.assert_allclose(thickness_limits_nm(legacy, design_fraction=0.01)[0], [0.2, 1.0])
    np.testing.assert_allclose(thickness_limits_nm(saved, fraction_override=0.02)[0], [0.4, 2.0])
    np.testing.assert_allclose(thickness_limits_nm(legacy, nm_override=0.5)[0], [0.5, 0.5])
    with pytest.raises(ValueError, match="no thickness tolerance"):
        thickness_limits_nm(legacy)
