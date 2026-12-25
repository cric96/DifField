"""The temperature study on a tiny protocol."""

from dataclasses import replace

from examples.seams.space_fluid.clusters import protocol
from examples.seams.space_fluid.temperatures import scaled, study


def test_scaled_multiplies_both_temperatures_and_nothing_else():
    config = protocol("smoke")
    halved = scaled(config, 0.5)
    assert halved.error_temperature == config.error_temperature / 2
    assert halved.leader_temperature == config.leader_temperature / 2
    assert (
        replace(
            halved,
            error_temperature=config.error_temperature,
            leader_temperature=config.leader_temperature,
        )
        == config
    )


def test_study_selects_the_best_hard_validation_and_reports_the_gap():
    row = study(1.0, protocol("smoke"), (2, 1, 1, 1), updates=2, validate_every=1)
    scores = {h["update"]: h["hard"] for h in row["validation"]}
    assert set(scores) == {0, 1, 2}
    assert row["selected"]["hard"] == min(scores.values()) == scores[row["selected"]["update"]]
    assert row["selected"]["smooth"] > 0
    assert set(row["test_ari"]) == {"static", "moving"}
