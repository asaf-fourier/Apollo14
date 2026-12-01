"""Regression checks for the Perseus Zemax export example."""

import json
from types import SimpleNamespace

import atlas
import jax.numpy as jnp
import numpy as np
import pytest

from apollo14.coating_materials import schott_n_basf2
from apollo14.elements.aperture import RectangularAperture
from apollo14.elements.glass_block import GlassBlock
from apollo14.elements.pupil import RectangularPupil
from apollo14.export.zemax.bundle import (
    _apply_detector_pixel_overrides,
    _attach_aperture_report,
    _attach_coating_report,
    _attach_derived_detectors,
    _attach_eyebox_overlap_report,
    _attach_mirror_geometry_report,
    _attach_pupil_reports,
    _display_coating,
    _readme_header,
    _readme_install,
    _readme_objects,
    zemax_glass_name,
)
from apollo14.export.zemax.formats.agf import fit_sellmeier
from apollo14.export.zemax.placement import (
    half_extents_in_zemax_frame,
    planar_placement,
    tilts_to_rotation,
)
from apollo14.export.zemax.prescription import build_prescription
from apollo14.export.zemax.reporting.eyebox_overlap_report import (
    EyeboxOverlapReportSpec,
)
from apollo14.export.zemax.templates.zosapi_script import build_script_text, sweep_script_text
from apollo14.materials import agc_m074
from apollo14.perseus import (
    PERSEUS_COMBINER_CENTER,
    PERSEUS_COMBINER_HEIGHT,
    PERSEUS_COMBINER_WIDTH,
    PERSEUS_MIRROR_NORMAL_ANGLE,
    PERSEUS_MIRROR_Y_SPACING,
    PERSEUS_MIRROR_Z_EXTENT,
    PERSEUS_NUM_MIRRORS,
    PERSEUS_PANTOSCOPIC_TILT,
    PERSEUS_WAFER_ANGLE,
    PERSEUS_WAFER_THICKNESS,
    spacings_for_count,
)
from apollo14.projector import Projector
from apollo14.system import OpticalSystem
from apollo14.units import deg, mm, nm
from examples import export_perseus_zemax
from helios.combiner_params import CombinerParams
from helios.io import _serialize_projector, _serialize_system
from helios.perseus_params import build_parametrized_perseus


def test_perseus_export_defaults_to_physical_stack_coatings():
    assert export_perseus_zemax.FRONT_FACE_COATING_MODE == "stack"
    assert export_perseus_zemax.BACK_FACE_COATING_MODE is None


def test_perseus_mirror_report_captures_live_design_constants(monkeypatch):
    specification = export_perseus_zemax.build_perseus_mirror_geometry_report()
    serialized = specification.as_dict()

    assert serialized["source"] == "apollo14.perseus"
    assert serialized["mirror_count"] == PERSEUS_NUM_MIRRORS
    assert serialized["mirror_width_mm"] == pytest.approx(
        float(PERSEUS_COMBINER_WIDTH / mm)
    )
    assert serialized["mirror_plane_to_chassis_deg"] == pytest.approx(
        float(PERSEUS_MIRROR_NORMAL_ANGLE / deg)
    )
    assert serialized["wafer_thickness_mm"] == pytest.approx(
        float(PERSEUS_WAFER_THICKNESS / mm)
    )
    assert serialized["wafer_angle_deg"] == pytest.approx(
        float(PERSEUS_WAFER_ANGLE / deg)
    )
    assert serialized["mirror_center_pitch_mm"] == pytest.approx(
        float(PERSEUS_MIRROR_Y_SPACING / mm)
    )
    assert serialized["mirror_tip_plane_separation_mm"] == pytest.approx(
        float(PERSEUS_MIRROR_Z_EXTENT / mm)
    )

    params = CombinerParams.initial(num_mirrors=PERSEUS_NUM_MIRRORS)._replace(
        spacings=spacings_for_count(PERSEUS_NUM_MIRRORS)
    )
    current_system = build_parametrized_perseus(
        params,
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    validated = export_perseus_zemax.build_perseus_mirror_geometry_report(
        current_system
    )
    assert validated == specification

    replacement_extent = float(PERSEUS_MIRROR_Z_EXTENT) * 1.137
    monkeypatch.setattr(
        export_perseus_zemax,
        "PERSEUS_MIRROR_Z_EXTENT",
        replacement_extent,
    )
    updated = export_perseus_zemax.build_perseus_mirror_geometry_report()
    assert updated.mirror_tip_plane_separation_mm == pytest.approx(
        replacement_extent / mm
    )
    with pytest.raises(ValueError, match="Saved optimizer mirror geometry"):
        export_perseus_zemax.build_perseus_mirror_geometry_report(current_system)

    prescription = SimpleNamespace(document={})
    _attach_mirror_geometry_report(prescription, specification)
    assert prescription.document["analyses"]["mirror_geometry"] == serialized


def test_exporter_restores_shared_custom_materials():
    for material in (atlas.Materials.Air, schott_n_basf2):
        assert export_perseus_zemax._material_named(material.name) is material


def test_sellmeier_fit_accepts_current_atlas_tabulated_material():
    fit = fit_sellmeier(schott_n_basf2)

    assert fit.rms_index_error < 5e-5
    assert np.allclose(fit.wavelength_range_um, (0.4047, 2.3254), atol=1e-6)
    assert np.isclose(fit.index_d, 1.66446, atol=2e-5)


def test_eyebox_region_is_centered_on_the_single_physical_pupil_detector():
    system = OpticalSystem()
    pupil = RectangularPupil(
        name="pupil",
        position=jnp.array([1.0, 2.0, 3.0]),
        normal=jnp.array([0.0, 0.0, -1.0]),
        width=14.0,
        height=18.0,
    )
    system.add(pupil)

    eyebox = export_perseus_zemax.build_eyebox_detector(
        system,
        {"half_x": 4.0, "half_y": 4.0},
    )

    assert np.allclose(eyebox.position, pupil.position)
    assert np.allclose(eyebox.normal, pupil.normal)
    assert eyebox.width == 8.0
    assert eyebox.height == 8.0


def test_shared_scan_shape_reaches_physical_and_derived_detectors(tmp_path, monkeypatch):
    system = build_parametrized_perseus(
        CombinerParams.initial(),
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    snapshot = SimpleNamespace(
        system=system, eyebox={"half_x": 4.0, "half_y": 4.0, "nx": 8, "ny": 8}
    )
    np.savez(tmp_path / "response.npz", pupil_x_mm=[-1.0, 0.0, 1.0], pupil_y_mm=[-1.0, 0.0, 1.0])
    # A rectangular override catches swapped axes and independent hardcoded defaults.
    shape = (32, 48)
    monkeypatch.setattr(export_perseus_zemax, "DETECTOR_SCAN_SHAPE", shape)
    plan = export_perseus_zemax.prepare_detector_export(snapshot, tmp_path)

    assert set(plan.pixels_by_name) == {
        "pupil", "ambient_y_neg", "ambient_y_pos", "ambient_z_neg", "ambient_z_pos"
    }
    assert all(pixels == shape for pixels in plan.pixels_by_name.values())
    assert len(plan.derived) == 1
    assert plan.derived[0].detector_label == "eyebox"
    assert (plan.derived[0].pixels_x, plan.derived[0].pixels_y) == shape


def test_exported_fov_metadata_uses_clean_rounded_steps():
    projector = Projector.uniform(
        position=jnp.array([0.0, 0.0, 0.0]),
        direction=jnp.array([0.0, -1.0, 0.0]),
        beam_width=1.0,
        beam_height=1.0,
        nx=1,
        ny=1,
    )

    sources = export_perseus_zemax.build_sources(projector, 10.0 * deg, 12.0 * deg)

    step = export_perseus_zemax.FOV_SAMPLE_STEP_DEG
    x_limit = np.ceil(5.0 / step) * step
    y_limit = np.ceil(6.0 / step) * step
    expected_x = np.arange(-x_limit, x_limit + step / 2, step).tolist()
    expected_y = np.arange(-y_limit, y_limit + step / 2, step).tolist()
    expected_count = len(expected_x) * len(expected_y)
    assert len(sources) == expected_count
    assert len({source.label for source in sources}) == expected_count
    assert sorted({source.fov_x_deg for source in sources}) == expected_x
    assert sorted({source.fov_y_deg for source in sources}) == expected_y
    assert all(source.direction.dtype == np.float64 for source in sources)
    on_axis = [source for source in sources if (source.fov_x_deg, source.fov_y_deg) == (0, 0)]
    assert len(on_axis) == 1
    assert on_axis[0].label == "fov_p0_p0"
    np.testing.assert_array_equal(on_axis[0].direction, projector.direction)
    assert export_perseus_zemax._fov_source_label(0.25, -0.5) == "fov_p0p25_m0p5"

    prescription = build_prescription(
        OpticalSystem(),
        chassis_pivot=jnp.zeros(3),
        chassis_tilt_deg=0.0,
        sources=sources,
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={},
    )
    exported_sources = [
        entry for entry in prescription.objects if entry["type"] == "source_two_angle"
    ]
    assert sorted({entry["tilt_deg"][0] for entry in exported_sources}) == [
        90.0 + angle for angle in expected_x
    ]
    assert sorted({entry["tilt_deg"][1] for entry in exported_sources}) == expected_y
    for entry in exported_sources:
        traced_direction = tilts_to_rotation(*entry["tilt_deg"])[:, 2]
        assert np.allclose(traced_direction, entry["intended_direction"], atol=1e-9)


def test_source_grid_follows_the_shared_step_configuration(monkeypatch):
    monkeypatch.setattr(export_perseus_zemax, "FOV_SAMPLE_STEP_DEG", 3.0)
    projector = Projector.uniform(
        position=jnp.zeros(3), direction=jnp.array([0.0, -1.0, 0.0]),
        beam_width=1.0, beam_height=1.0, nx=1, ny=1,
    )
    sources = export_perseus_zemax.build_sources(projector, 10.0 * deg, 12.0 * deg)
    assert len(sources) == 25
    assert sorted({source.fov_x_deg for source in sources}) == [-6, -3, 0, 3, 6]
    assert sorted({source.fov_y_deg for source in sources}) == [-6, -3, 0, 3, 6]


def test_saved_detector_axes_require_uniform_nonzero_spacing():
    assert (
        export_perseus_zemax.detector_axis_pitch_mm(np.array([-1.5, -0.5, 0.5, 1.5]), "x axis")
        == 1.0
    )

    with pytest.raises(ValueError, match="uniform non-zero spacing"):
        export_perseus_zemax.detector_axis_pitch_mm(np.array([-1.0, 0.0, 2.0]), "x axis")


def test_face_coating_modes_resolve_to_mirror_face_names():
    face_coatings = export_perseus_zemax.select_mirror_face_coatings(
        {
            "ideal": {"mirror_0": "IDEAL_M0"},
            "flat": {"mirror_0": "FLAT_M0"},
            "atlas": {"mirror_0": "ATLAS_M0"},
            "stack": {"mirror_0": "STACK_M0"},
        },
        {"front": "stack", "back": None},
    )

    assert face_coatings == {
        ("mirror_0", "front"): "STACK_M0",
    }


def test_coating_report_matches_the_exported_stack_and_face_assignment():
    report = export_perseus_zemax.build_zemax_coating_report(
        mirrors=[None],
        coating_results={
            0: {
                "layers": [
                    {"material": "moveon_SiO2", "thickness_nm": 62.04919815},
                    {"material": "moveon_TiO2", "thickness_nm": 25.20490646},
                ]
            }
        },
        coating_names_by_mode={"stack": {"mirror_0": "STACK_M0"}},
        face_coatings={("mirror_0", "front"): "STACK_M0"},
    )

    assert report["mirrors"] == [
        {
            "index": 0,
            "name": "mirror_0",
            "face_coatings": [{"face": "front", "coating_name": "STACK_M0"}],
            "stack_coating_name": "STACK_M0",
            "layers": [
                {"material": "moveon_SiO2", "thickness_nm": 62.04919815},
                {"material": "moveon_TiO2", "thickness_nm": 25.20490646},
            ],
        }
    ]

    prescription = SimpleNamespace(document={"analyses": {"pupil_reports": []}})
    _attach_coating_report(prescription, report, "CUSTOM_COATINGS.DAT")
    assert prescription.document["analyses"]["coating_report"]["coating_file"] == (
        "CUSTOM_COATINGS.DAT"
    )


def test_bundle_summary_shows_face_coating_when_object_coating_is_absent():
    assert (
        _display_coating(
            {
                "coating": None,
                "face_coatings": {"1": "ATLAS_M0"},
            }
        )
        == "front: ATLAS_M0"
    )


def test_export_bundle_derives_eyebox_reports_from_the_physical_pupil_detector():
    system = build_parametrized_perseus(
        CombinerParams.initial(),
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    pupil = next(e for e in system.elements if isinstance(e, RectangularPupil))
    eyebox = RectangularPupil(
        name="eyebox",
        position=pupil.position,
        normal=pupil.normal,
        width=8.0,
        height=8.0,
    )

    prescription = build_prescription(
        system,
        chassis_pivot=PERSEUS_COMBINER_CENTER,
        chassis_tilt_deg=float(-PERSEUS_PANTOSCOPIC_TILT / deg),
        sources=[],
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={agc_m074.name: zemax_glass_name(agc_m074.name)},
        detector_pixels=(140, 180),
    )
    _apply_detector_pixel_overrides(prescription, {"pupil": (140, 180)})
    _attach_derived_detectors(
        prescription,
        [
            export_perseus_zemax.DerivedDetectorSpec(
                detector_label="eyebox",
                source_detector_label="pupil",
                half_width_x_mm=4.0,
                half_width_y_mm=4.0,
                pixels_x=80,
                pixels_y=80,
            )
        ],
    )
    report_specs = export_perseus_zemax.build_zemax_pupil_report_specs(
        pupil,
        eyebox,
        {"half_x": 4.0, "half_y": 4.0, "nx": 8, "ny": 8},
        pupil_pitch_x_mm=1.0,
        pupil_pitch_y_mm=1.0,
    )
    _attach_pupil_reports(prescription, report_specs)
    aperture_report = export_perseus_zemax.build_zemax_aperture_report(
        SimpleNamespace(pupil=pupil, eyebox=eyebox)
    )
    _attach_aperture_report(prescription, aperture_report)
    _attach_eyebox_overlap_report(
        prescription,
        EyeboxOverlapReportSpec(detector_label="eyebox"),
    )

    detectors = [entry for entry in prescription.objects if entry["type"] == "detector_rectangle"]
    assert [entry["comment"] for entry in detectors] == ["pupil"]
    assert detectors[0]["data"]["pixels_x"] == 140
    assert detectors[0]["data"]["pixels_y"] == 180
    assert prescription.document["analyses"]["derived_detectors"] == [
        {
            "detector_label": "eyebox",
            "source_detector_label": "pupil",
            "half_width_x_mm": 4.0,
            "half_width_y_mm": 4.0,
            "pixels_x": 80,
            "pixels_y": 80,
            "center_x_mm": 0.0,
            "center_y_mm": 0.0,
        }
    ]
    reports = prescription.document["analyses"]["pupil_reports"]
    assert [report["detector_label"] for report in reports] == ["pupil", "eyebox"]
    assert [report["report_name"] for report in reports] == [
        "zemax_pupil_report",
        "zemax_eyebox_report",
    ]
    assert reports[0]["eye_window_width_mm"] == 3.0
    assert reports[0]["eye_window_height_mm"] == 3.0
    assert reports[1]["eye_window_width_mm"] == 1.0
    assert reports[1]["eye_window_height_mm"] == 1.0
    assert reports[0]["export_angular_response"] is False
    assert reports[1]["export_angular_response"] is True
    assert all(report["eye_positions_x"] == 8 for report in reports)
    aperture = prescription.document["analyses"]["aperture_report"]
    assert aperture["detector_labels"] == ["pupil"]
    assert aperture["opening_height_deltas_mm"] == list(
        aperture_report.opening_height_deltas_mm
    )
    assert aperture["vertical_shifts_mm"] == list(aperture_report.vertical_shifts_mm)
    assert aperture["geometry"]["nominal_opening_width_mm"] == 12.0
    assert aperture["geometry"]["nominal_opening_height_mm"] == 3.0
    overlap = prescription.document["analyses"]["eyebox_overlap_report"]
    assert overlap["detector_label"] == "eyebox"
    assert overlap["report_name"] == "eyebox_field_overlap"
    assert overlap["dense_zone_settings"] == {
        "neighborhood_fraction_of_short_detector_axis": 0.05,
        "minimum_local_positive_pixel_fraction": 0.5,
        "minimum_local_flux_density_fraction_of_field_max": 0.1,
    }


def test_detector_configuration_errors_are_rejected_before_bundle_write():
    detector = {
        "type": "detector_rectangle",
        "comment": "pupil",
        "data": {
            "pixels_x": 2,
            "pixels_y": 2,
            "half_width_x": 1.0,
            "half_width_y": 1.0,
        },
    }
    prescription = SimpleNamespace(objects=[detector], document={})

    with pytest.raises(ValueError, match="not exported"):
        _apply_detector_pixel_overrides(prescription, {"missing": (2, 2)})
    with pytest.raises(ValueError, match="positive integers"):
        _apply_detector_pixel_overrides(prescription, {"pupil": (2, 0)})
    with pytest.raises(ValueError, match="outside the detector interval"):
        _attach_pupil_reports(
            prescription,
            [
                {
                    "detector_label": "pupil",
                    "eyebox_width_mm": 1.0,
                    "eyebox_height_mm": 1.0,
                    "eye_positions_x": 1,
                    "eye_positions_y": 1,
                    "eye_window_width_mm": 1.0,
                    "eye_window_height_mm": 1.0,
                    "eyebox_center_x_mm": 0.9,
                    "coordinate_frame": "zemax",
                }
            ],
        )
    with pytest.raises(ValueError, match="not exported"):
        _attach_eyebox_overlap_report(
            prescription,
            EyeboxOverlapReportSpec(detector_label="missing"),
        )

    colliding = SimpleNamespace(
        objects=[
            {**detector, "comment": "eye box"},
            {**detector, "comment": "eye-box"},
        ]
    )
    with pytest.raises(ValueError, match="same output directory"):
        _apply_detector_pixel_overrides(colliding, {})


def test_ambient_detectors_bound_the_chassis_and_pupil_box():
    system = build_parametrized_perseus(
        CombinerParams.initial(),
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    ambient = export_perseus_zemax.build_ambient_detectors(system)

    assert [detector.name for detector in ambient] == [
        "ambient_y_neg",
        "ambient_y_pos",
        "ambient_z_neg",
        "ambient_z_pos",
    ]

    chassis = next(
        element
        for element in system.elements
        if isinstance(element, GlassBlock) and element.name == "chassis"
    )
    pupil = next(e for e in system.elements if isinstance(e, RectangularPupil))
    points = []
    for face in chassis.faces:
        points.extend(np.asarray(face.vertices, dtype=float))
    pupil_position = np.asarray(pupil.position, dtype=float)
    pupil_local_x = np.asarray(pupil._local_x, dtype=float)
    pupil_local_y = np.asarray(pupil._local_y, dtype=float)
    pupil_half_extents = np.asarray(pupil.half_extents, dtype=float)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            points.append(
                pupil_position
                + sx * pupil_half_extents[0] * pupil_local_x
                + sy * pupil_half_extents[1] * pupil_local_y
            )

    bbox = np.asarray(points, dtype=float)
    mins = bbox.min(axis=0)
    maxs = bbox.max(axis=0)
    span_x = maxs[0] - mins[0]
    span_y = maxs[1] - mins[1]
    span_z = maxs[2] - mins[2]

    assert np.allclose(ambient[0].position[1], mins[1] - 10.0)
    assert np.allclose(ambient[1].position[1], maxs[1] + 10.0)
    assert np.allclose(ambient[2].position[2], mins[2] - 10.0)
    assert np.allclose(ambient[3].position[2], maxs[2] + 10.0)
    assert np.allclose(ambient[0].width, span_x)
    assert np.allclose(ambient[0].height, span_z + 20.0)
    assert np.allclose(ambient[2].width, span_x)
    assert np.allclose(ambient[2].height, span_y + 20.0)


def test_partial_mirrors_inherit_the_chassis_material_name():
    system = build_parametrized_perseus(
        CombinerParams.initial(),
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    prescription = build_prescription(
        system,
        chassis_pivot=PERSEUS_COMBINER_CENTER,
        chassis_tilt_deg=float(-PERSEUS_PANTOSCOPIC_TILT / deg),
        sources=[],
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={agc_m074.name: zemax_glass_name(agc_m074.name)},
    )

    mirror_materials = [
        entry["material"]
        for entry in prescription.objects
        if entry["type"] == "rectangular_volume" and entry["comment"].startswith("mirror_")
    ]
    assert mirror_materials
    assert set(mirror_materials) == {zemax_glass_name(agc_m074.name)}


def test_chassis_all_faces_get_ideal_export_coatings():
    system = build_parametrized_perseus(
        CombinerParams.initial(),
        probe_wavelengths=jnp.array([550.0]) * nm,
        glass_material=agc_m074,
    )
    chassis = next(
        element
        for element in system.elements
        if isinstance(element, GlassBlock) and element.name == "chassis"
    )
    coating_blocks, face_coatings = export_perseus_zemax.build_chassis_ideal_coatings(chassis)
    prescription = build_prescription(
        system,
        chassis_pivot=PERSEUS_COMBINER_CENTER,
        chassis_tilt_deg=float(-PERSEUS_PANTOSCOPIC_TILT / deg),
        sources=[],
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={agc_m074.name: zemax_glass_name(agc_m074.name)},
        face_coatings=face_coatings,
    )

    expected_name = "I.995"
    assert [(block.name, block.definition) for block in coating_blocks] == [
        (expected_name, f"COAT {expected_name}")
    ]
    assert face_coatings == {("chassis", face.name): expected_name for face in chassis.faces}
    assert prescription.object_named("chassis")["face_coatings"] == {
        str(face_number): expected_name for face_number, face in enumerate(chassis.faces, start=1)
    }


def test_aperture_exports_as_native_boolean_outer_minus_inner():
    aperture = RectangularAperture(
        name="aperture",
        position=jnp.array([7.0, 35.159, 0.187]),
        normal=jnp.array([0.0, -0.9981, -0.0624]),
        width=14.0,
        height=6.0,
        inner_width=11.0,
        inner_height=2.0,
    )
    prescription = build_prescription(
        OpticalSystem(elements=[aperture]),
        chassis_pivot=jnp.zeros(3),
        chassis_tilt_deg=0.0,
        sources=[],
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={},
    )

    outer = prescription.object_named("aperture outer (A)")
    inner = prescription.object_named("aperture inner (B)")
    boolean = prescription.object_named("aperture")
    expected_outer = half_extents_in_zemax_frame(aperture, "outer")
    opening = SimpleNamespace(
        normal=aperture.normal,
        width=aperture.inner_width,
        height=aperture.inner_height,
        _local_x=aperture._local_x,
    )
    expected_inner = half_extents_in_zemax_frame(opening, "opening")
    expected_placement = planar_placement(aperture, aperture.name)

    assert [outer["index"], inner["index"], boolean["index"]] == [1, 2, 3]
    assert outer["type"] == inner["type"] == "rectangular_volume"
    assert boolean["type"] == "boolean_native"
    assert boolean["comment"] == "A-B"
    assert boolean["material"] == "ABSORB"
    assert boolean["data"] == {"object_a": outer["index"], "object_b": inner["index"]}
    assert outer["position"] == inner["position"] == [0.0, 0.0, 0.0]
    assert outer["tilt_deg"] == inner["tilt_deg"] == [0.0, 0.0, 0.0]
    assert outer["ignore_rays"] is inner["ignore_rays"] is True
    assert outer["do_not_draw"] is inner["do_not_draw"] is True
    assert np.allclose(
        [outer["data"]["x1_half_width"], outer["data"]["y1_half_width"]], expected_outer
    )
    assert np.allclose(
        [inner["data"]["x1_half_width"], inner["data"]["y1_half_width"]], expected_inner
    )
    assert outer["data"]["z_length"] == inner["data"]["z_length"] > 0.0
    assert np.allclose(boolean["position"], expected_placement.position)
    assert np.allclose(boolean["tilt_deg"], expected_placement.tilt_deg)
    assert "aperture.POB" not in prescription.polygon_files
    assert "`aperture` aperture is the `A-B` Boolean Native row" in _readme_objects(prescription)


def test_generated_build_script_supports_boolean_native_apertures():
    text = build_script_text()

    assert '"boolean_native": ["BooleanNative", "Boolean Native"]' in text
    assert 'nce_types.RaysIgnoreObjectType, ["Always"]' in text
    assert '["RaysIgnoreObject"]' in text
    assert '["DoNotDrawObject"]' in text
    assert '["ObjectA"]' in text
    assert '["ObjectB"]' in text


def test_generated_sweep_script_builds_position_space_cubes_for_all_detectors():
    text = sweep_script_text()
    assert 'detectors = [entry for entry in prescription["objects"]' in text
    assert "PositionSpaceCube(detector, sources, spectrum)" in text
    assert "_run_position_space_sweep(" in text
    assert "configure_sources_for_polychromatic_trace" in text
    assert "set_sources_wavenumber" not in text
    assert "NCE.GetAllDetectorDataSafe(data=0: flux per pixel)" in text
    assert "NCE.GetDetectorData(data=0: per-pixel fallback)" in text
    assert "ray_trace.NumberOfCores = int(available_cores)" in text
    assert "ApertureSweepReport" in text
    assert "_set_aperture_vertical_state" in text
    assert "_APERTURE_Y1_HALF_WIDTH_CANDIDATES" in text
    assert "_APERTURE_Y2_HALF_WIDTH_CANDIDATES" in text
    assert "X1HalfWidth" not in text
    assert "X2HalfWidth" not in text


def test_generated_build_script_sets_layout_checkboxes_tolerantly():
    text = build_script_text()
    assert "RAY_TRACE_SPLIT_ATTRIBUTE_CANDIDATES" in text
    assert "NSC3D_LAYOUT_BOOLEAN_ATTRIBUTE_CANDIDATES" in text
    assert '_log_startup("Beginning OpticStudio connection")' in text
    assert "UsePolarization" in text


def test_generated_build_script_logs_opticstudio_startup_attempts():
    text = build_script_text()
    assert "Beginning OpticStudio connection" in text
    assert "Trying CreateNewApplication() for a standalone OpticStudio" in text
    assert "CreateNewApplication() succeeded" in text
    assert "persistent NSC defaults" in text
    assert "FletchRays" in text
    assert "UsePolarization" in text


def test_bundle_readme_mentions_manual_gui_start_for_notauthorized_sessions():
    text = _readme_header("")
    assert "starts a standalone OpticStudio session" in text
    assert "will not close" in text
    assert "a session it did not start" in text


def test_generated_build_script_dumps_layout_inventory_on_missing_settings():
    text = build_script_text()
    assert "HasAnalysisSpecificSettings" in text
    assert "NSC 3D Layout analysis" in text
    assert "NSC 3D Layout settings" in text
    assert "ModifySettings" in text
    assert "USEPOLARIZATION" in text


@pytest.mark.parametrize(
    ("saved_material_name", "glass_material"),
    [
        (agc_m074.name, agc_m074),
        (schott_n_basf2.name, schott_n_basf2),
        ("Schott_N-BASF2", schott_n_basf2),
    ],
)
def test_export_uses_saved_chassis_geometry_for_plain_pob(
    tmp_path, saved_material_name, glass_material
):
    params = CombinerParams.initial()
    system = build_parametrized_perseus(
        params,
        probe_wavelengths=jnp.array([500.0, 600.0]) * nm,
        projector_glass_length=9.0,
        glass_material=glass_material,
    )
    projector = Projector.uniform(
        position=jnp.array([7.0, 40.0, -1.0]),
        direction=jnp.array([0.0, -1.0, 0.2]),
        beam_width=9.0,
        beam_height=1.5,
        nx=3,
        ny=2,
    )
    report = {
        "git_sha": "geometry-snapshot",
        "system": _serialize_system(system),
        "projectors": [_serialize_projector(projector)],
        "fov_grid": {"x_fov": 0.2, "y_fov": 0.3},
        "final_params": {"spacings": np.asarray(params.spacings).tolist()},
        "eyebox": {"half_x": 4.0, "half_y": 4.0, "nx": 8, "ny": 8},
    }
    for element in report["system"]["elements"]:
        if element["type"] == "GlassBlock":
            element["material"] = saved_material_name
    (tmp_path / "optimization_report.json").write_text(json.dumps(report))

    snapshot = export_perseus_zemax.load_optimizer_report(tmp_path)
    chassis = next(e for e in snapshot.system.elements if isinstance(e, GlassBlock))
    assert chassis.material is glass_material
    pivot, tilt_deg = export_perseus_zemax.chassis_pose(snapshot.system)
    prescription = build_prescription(
        snapshot.system,
        chassis_pivot=pivot,
        chassis_tilt_deg=tilt_deg,
        sources=[],
        trace_wavelengths=jnp.array([550.0]) * nm,
        glass_names={glass_material.name: zemax_glass_name(glass_material.name)},
    )

    assert prescription.object_named("chassis")["data"]["polygon_file"] == ("chassis.POB")
    vertices = np.asarray(
        [
            [float(value) for value in line.split()[2:5]]
            for line in prescription.polygon_files["chassis.POB"].splitlines()
            if line.startswith("V ")
        ]
    )
    assert np.isclose(
        np.ptp(vertices[:4, 1]),
        float(PERSEUS_COMBINER_HEIGHT) + 9.0,
        atol=1e-3,
    )
    assert np.allclose(snapshot.projector.position, projector.position, atol=1e-4)
    assert snapshot.fov_x == 0.2
    assert snapshot.fov_y == 0.3


def test_generated_builder_installs_bundle_pobs_before_creating_model():
    text = build_script_text()
    install_call = (
        "        _install_polygon_files(\n"
        '            prescription_directory, prescription["objects"], application)'
    )

    assert install_call in text
    assert text.index(install_call) < text.index("        system.New(False)")
    assert "filecmp.cmp(source_path, target_path, shallow=False)" in text
    assert "APOLLO14_ZEMAX_POLYGON_OBJECTS_DIR" in text


def test_generated_builder_installs_exact_bundle_glass_before_creating_model(
    tmp_path, monkeypatch
):
    text = build_script_text()
    install_call = (
        "        catalog_install = _install_glass_catalog(\n"
        '            prescription_directory, settings.get("glass_catalog"), application,\n'
        '            settings.get("glass_catalog_materials", ()))'
    )

    assert install_call in text
    assert text.index(install_call) < text.index("        system.New(False)")
    assert "APOLLO14_ZEMAX_GLASSCAT_DIR" in text
    assert "Installed exact glass catalog" in text
    assert "Removed stale glass catalog cache" in text
    assert "_restart_after_catalog_install" in text
    assert "Added and verified required glass catalog" in text

    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    source_directory = tmp_path / "bundle"
    source_directory.mkdir()
    source = source_directory / "APOLLO14.AGF"
    source.write_text("NM TESTGLASS 2 0 1.5 50 0 0 0\n", encoding="utf-8")
    samples = tmp_path / "zemax-data" / "Samples"
    samples.mkdir(parents=True)
    glasscat = tmp_path / "zemax-data" / "Glasscat"
    glasscat.mkdir()
    (glasscat / "APOLLO14.AGF").write_text(
        "NM OLDGLASS 2 0 1.4 40 0 0 0\n", encoding="utf-8"
    )
    binary_cache = glasscat / "APOLLO14.BGF"
    binary_cache.write_bytes(b"stale binary cache")

    installed = builder._install_glass_catalog(
        str(source_directory),
        "APOLLO14",
        SimpleNamespace(SamplesDir=str(samples)),
        ["TESTGLASS"],
    )

    installed_path = tmp_path / "zemax-data" / "Glasscat" / "APOLLO14.AGF"
    assert installed.path == str(installed_path)
    assert installed.changed is True
    assert installed_path.read_bytes() == source.read_bytes()
    assert not binary_cache.exists()

    binary_cache.write_bytes(b"current binary cache")
    unchanged = builder._install_glass_catalog(
        str(source_directory),
        "APOLLO14",
        SimpleNamespace(SamplesDir=str(samples)),
        ["TESTGLASS"],
    )
    assert unchanged.path == str(installed_path)
    assert unchanged.changed is False
    assert binary_cache.read_bytes() == b"current binary cache"

    source.write_text("NM DIFFERENT 2 0 1.5 50 0 0 0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="different exports"):
        builder._install_glass_catalog(
            str(source_directory),
            "APOLLO14",
            SimpleNamespace(SamplesDir=str(samples)),
            ["TESTGLASS"],
        )

    class Catalogs:
        def __init__(self):
            self.in_use = False

        def GetAvailableCatalogs(self):  # noqa: N802 - mirrors ZOS-API.
            return ["SCHOTT", "APOLLO14.AGF"]

        def AddCatalog(self, name):  # noqa: N802 - mirrors ZOS-API.
            assert name == "APOLLO14"
            self.in_use = True
            return True

        def IsCatalogInUse(self, name):  # noqa: N802 - mirrors ZOS-API.
            assert name == "APOLLO14"
            return self.in_use

    catalogs = Catalogs()
    system = SimpleNamespace(
        SystemData=SimpleNamespace(MaterialCatalogs=catalogs)
    )
    builder._add_required_glass_catalog(system, "APOLLO14")
    assert catalogs.in_use is True


def test_generated_builder_keeps_catalog_cache_safe_if_publish_fails(
    tmp_path, monkeypatch
):
    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    source_directory = tmp_path / "bundle"
    source_directory.mkdir()
    source = source_directory / "APOLLO14.AGF"
    source.write_text("NM NEWGLASS 2 0 1.5 50 0 0 0\n", encoding="utf-8")
    samples = tmp_path / "zemax-data" / "Samples"
    samples.mkdir(parents=True)
    glasscat = tmp_path / "zemax-data" / "Glasscat"
    glasscat.mkdir()
    installed = glasscat / "APOLLO14.AGF"
    old_bytes = b"NM OLDGLASS 2 0 1.4 40 0 0 0\n"
    installed.write_bytes(old_bytes)
    binary_cache = glasscat / "APOLLO14.BGF"
    binary_cache.write_bytes(b"old compiled cache")

    def reject_publish(_source, _target):
        raise OSError("simulated publish failure")

    monkeypatch.setattr(builder.os, "replace", reject_publish)

    with pytest.raises(OSError, match="simulated publish failure"):
        builder._install_glass_catalog(
            str(source_directory),
            "APOLLO14",
            SimpleNamespace(SamplesDir=str(samples)),
            ["NEWGLASS"],
        )

    assert installed.read_bytes() == old_bytes
    assert not binary_cache.exists()
    assert list(glasscat.glob(".APOLLO14.AGF.*.tmp")) == []


def test_generated_builder_closes_replacement_after_failed_catalog_restart(
    monkeypatch,
):
    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    original = SimpleNamespace(name="original")
    replacements = [
        SimpleNamespace(name=f"replacement-{index}")
        for index in range(1, 4)
    ]
    replacement_iterator = iter(replacements)
    closed = []
    monkeypatch.setattr(builder, "disconnect", closed.append)
    monkeypatch.setattr(builder.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        builder,
        "_open_application",
        lambda _zosapi: (next(replacement_iterator), "standalone"),
    )

    def reject_application(_application, _zosapi):
        raise RuntimeError("invalid replacement")

    monkeypatch.setattr(builder, "_validate_application", reject_application)

    with pytest.raises(RuntimeError, match="3 attempts") as error:
        builder._restart_after_catalog_install(object(), original)

    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "invalid replacement"
    assert closed == [original, *replacements]


def test_generated_builder_restarts_after_catalog_change(monkeypatch):
    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    original = SimpleNamespace(name="original")
    replacement_system = SimpleNamespace(name="replacement-system")
    replacement = SimpleNamespace(PrimarySystem=replacement_system)
    closed = []
    delays = []
    monkeypatch.setattr(builder, "disconnect", closed.append)
    monkeypatch.setattr(builder.time, "sleep", delays.append)
    monkeypatch.setattr(
        builder,
        "_open_application",
        lambda _zosapi: (replacement, "standalone"),
    )
    monkeypatch.setattr(
        builder,
        "_validate_application",
        lambda _application, _zosapi: None,
    )

    observed_application, observed_system = (
        builder._restart_after_catalog_install(object(), original)
    )

    assert observed_application is replacement
    assert observed_system is replacement_system
    assert closed == [original]
    assert delays == [0.5]


def test_generated_builder_closes_application_when_connect_validation_fails(
    monkeypatch,
):
    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    zosapi = object()
    application = SimpleNamespace(name="invalid-application")
    closed = []
    monkeypatch.setattr(builder, "_find_net_helper", lambda: "helper.dll")
    monkeypatch.setattr(builder, "_load_zosapi_runtime", lambda _helper: zosapi)
    monkeypatch.setattr(
        builder,
        "_open_application",
        lambda _zosapi: (application, "standalone"),
    )

    def reject_application(_application, _zosapi):
        raise RuntimeError("invalid license")

    monkeypatch.setattr(builder, "_validate_application", reject_application)
    monkeypatch.setattr(builder, "disconnect", closed.append)

    with pytest.raises(RuntimeError, match="invalid license"):
        builder.connect()

    assert closed == [application]


def test_generated_builder_closes_application_when_build_fails(monkeypatch):
    import sys
    import types

    from tests.zosapi_test_helpers import generated_builder_module

    monkeypatch.setitem(sys.modules, "clr", types.ModuleType("clr"))
    builder = generated_builder_module()
    application = SimpleNamespace(name="application")
    system = SimpleNamespace(
        New=lambda _save: None,
        MakeNonSequential=lambda: None,
    )
    zosapi = SimpleNamespace(Editors=SimpleNamespace(NCE=object()))
    prescription = {
        "system": {},
        "objects": [],
    }
    closed = []
    monkeypatch.setattr(
        builder,
        "connect",
        lambda: (zosapi, application, system),
    )
    monkeypatch.setattr(
        builder,
        "_load_prescription",
        lambda _path: (prescription, "/bundle"),
    )
    monkeypatch.setattr(builder, "_print_mirror_coating_plan", lambda _p: None)
    monkeypatch.setattr(builder, "_install_glass_catalog", lambda *_args: None)
    monkeypatch.setattr(builder, "_install_coating_file", lambda *_args: None)
    monkeypatch.setattr(builder, "_install_polygon_files", lambda *_args: None)

    def fail_settings(*_args):
        raise RuntimeError("settings rejected")

    monkeypatch.setattr(builder, "_apply_system_settings", fail_settings)
    monkeypatch.setattr(builder, "disconnect", closed.append)

    with pytest.raises(RuntimeError, match="settings rejected"):
        builder.build("prescription.json", "model.zmx")

    assert closed == [application]


def test_bundle_readme_says_glass_install_is_automatic():
    text = _readme_install("APOLLO14", "APOLLO14_COATINGS.DAT")

    assert "copied and byte-verified" in text
    assert "on every build" in text
    assert "APOLLO14_ZEMAX_GLASSCAT_DIR" in text
