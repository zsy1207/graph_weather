"""GFS physical and auxiliary channel layouts on a non-square grid."""

import numpy as np
import pandas as pd
import pytest

from train import pl_graph_weather as gfs


def gfs_record():
    """Build a record with static, surface, and pressure-level fields."""
    # Different values at every grid point expose latitude/longitude transposition.
    grid = np.arange(6).reshape(2, 3)
    values = {
        "HGT": grid / 10,
        "LAND": np.array([[0, 1, 1], [1, 0, 0]]),
        "TMP": grid + 10,
        "HGT_mb": np.stack([grid + 20, grid + 30], axis=-1),
    }
    record = {"timestamps": ["2024-01-01T02:00Z"], "latitude": [30, -10], "longitude": [0, 90, 180]}
    for name, value in values.items():
        record[f"current_{name}"] = value
    for name in reversed(values):
        record[f"next_{name}"] = values[name] + 1
    return record


def normalized(record, key):
    """Return flattened reference channels using the repo's GFS statistics."""
    name = key.split("_", 1)[1]
    return ((record[key] - gfs.means[name]) / gfs.stds[name]).reshape(6, -1)


@pytest.mark.parametrize("layout", ["legacy", "solar-static"])
def test_gfs_layout(monkeypatch, layout):
    """Check each field, grid point, time offset and normalization against its expected value."""
    record = gfs_record()
    start = pd.Timestamp(record["timestamps"][0])
    calls = []

    def irradiance(*, when, latitude_deg, longitude_deg):
        minutes = (when - start).total_seconds() / 60
        calls.append((minutes, latitude_deg, longitude_deg))
        return minutes + latitude_deg + longitude_deg

    monkeypatch.setattr(gfs, "extraterrestrial_irrad", irradiance)
    mapped = gfs.process_data(record) if layout == "legacy" else gfs.process_data(record, layout)
    lat = np.repeat(record["latitude"], 3)
    lon = np.tile(record["longitude"], 2)
    offsets = [0, *range(-720, 721, 60)] if layout == "legacy" else list(range(-720, 721, 144))
    assert calls == [(minute, y, x) for minute in offsets for y, x in zip(lat, lon)]

    if layout == "solar-static":
        dynamic = ["TMP", "HGT_mb"]
        current = [normalized(record, "current_" + name) for name in dynamic]
        future = [normalized(record, "next_" + name) for name in dynamic]
        static = [normalized(record, "current_HGT"), normalized(record, "current_LAND")]
    else:

        def legacy_order(key):
            return normalized(record, key).reshape(2, 3, -1).transpose(1, 0, 2).reshape(6, -1)

        current = [legacy_order(key) for key in record if key.startswith("current_")]
        future = [legacy_order(key) for key in record if key.startswith("next_")]
        static = []
    solar = (np.array(offsets) + (lat + lon)[:, None] - gfs.const.SOLAR_MEAN) / gfs.const.SOLAR_STD
    radians = np.deg2rad(np.column_stack([lat, lon]))
    clock = np.tile([np.sin(1 / 366), np.cos(1 / 366)], (6, 1))
    expected = np.column_stack([*current, solar, np.sin(radians), np.cos(radians), clock, *static])
    np.testing.assert_allclose(mapped["input"], expected, atol=1e-6)
    np.testing.assert_allclose(mapped["output"], np.column_stack(future), atol=1e-6)
    assert mapped["input"].dtype == np.float32
    assert mapped["output"].dtype == np.float32


def test_static_fields_are_required_only_at_input_time():
    """Future terrain and mask are unnecessary for a forecast target."""
    record = gfs_record()
    del record["next_HGT"], record["next_LAND"]
    mapped = gfs.process_data(record, "solar-static")
    assert mapped["input"].shape == (6, 3 + 19)
    assert np.isfinite(mapped["input"]).all()
    del record["current_LAND"]
    with pytest.raises(ValueError, match="current_LAND"):
        gfs.process_data(record, "solar-static")


def test_rejects_static_field_on_transposed_grid():
    """A field with reversed spatial axes cannot be attached to these nodes."""
    record = gfs_record()
    record["current_LAND"] = record["current_LAND"].T
    with pytest.raises(ValueError, match="current_LAND has shape"):
        gfs.process_data(record, "solar-static")
