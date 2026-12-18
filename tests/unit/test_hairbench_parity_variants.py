"""The parity ablation ladder: every rung differs from the one before it in exactly one respect."""

from __future__ import annotations

from dataclasses import asdict

from moppet.hairbench.parity import coverage_variants


def _changed(a, b) -> set[str]:
    da, db = asdict(a), asdict(b)
    return {k for k in da if da[k] != db[k] and k != "label"}


def test_the_ladder_separates_the_engine_clamps_and_the_cycles_width_profile() -> None:
    v = coverage_variants(0.000096, 0.000036)

    assert _changed(v["physical_compensated_2x_engine_clamps"], v["physical_unclamped"]) == {"min_sigma_m", "max_splat_length_m", "max_segment_px"}
    assert _changed(v["physical_unclamped"], v["physical_unclamped_cycles_taper"]) == {"taper_exponent", "taper_at_segment_midpoint"}
    assert v["physical_unclamped_cycles_taper"].taper_exponent == 1.55
    assert _changed(v["physical_compensated_1x"], v["physical_compensated_2x_engine_clamps"]) == {"supersample"}
    assert _changed(v["physical_unclamped_cycles_taper"], v["physical_unclamped_cycles_taper_bishop"]) == {"backend"}
    assert _changed(v["physical_unclamped_cycles_taper"], v["physical_unclamped_cycles_taper_half_pixel_late"]) == {"pixel_center_offset"}


def test_the_radius_scale_rung_exists_only_when_the_run_stored_one() -> None:
    from moppet.hairbench.parity import variant_uses_radius_scale

    names = list(coverage_variants(0.0001, 0.00004, with_radius_scale=True))
    assert "physical_unclamped_cycles_taper_radius_scale" in names
    assert "physical_unclamped_cycles_taper_radius_scale" not in coverage_variants(0.0001, 0.00004)
    assert [n for n in names if variant_uses_radius_scale(n)] == [n for n in names if "radius_scale" in n] != []


def test_two_side_rungs_remove_one_kind_of_engine_clamp_each() -> None:
    v = coverage_variants(0.000096, 0.000036)
    clamped = v["physical_compensated_2x_engine_clamps"]

    assert _changed(clamped, v["side_no_width_floor"]) == {"min_sigma_m"}
    assert _changed(clamped, v["side_no_length_limits"]) == {"max_splat_length_m", "max_segment_px"}
