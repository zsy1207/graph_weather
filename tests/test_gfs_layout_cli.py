"""Verify the GFS training command uses one layout for the dataset and forecaster."""

from unittest.mock import MagicMock, Mock

import pytest
from click.testing import CliRunner

from train import pl_graph_weather as training


@pytest.mark.parametrize(
    ("args", "layout", "input_width", "target_width"),
    [
        ([], "legacy", 637, 605),
        (["--aux-layout", "solar-static"], "solar-static", 622, 603),
    ],
)
def test_train_command_layout(monkeypatch, args, layout, input_width, target_width):
    """Check the CLI passes consistent dimensions and node order into training."""
    sample = {"latitude": [-10.0, 10.0], "longitude": [0.0, 120.0, 240.0]}
    dataset = MagicMock()
    dataset.__iter__.return_value = iter([sample])
    monkeypatch.setattr(training.datasets, "load_dataset", Mock(return_value=dataset))
    forecaster = Mock()
    monkeypatch.setattr(training, "GraphWeatherForecaster", forecaster)
    trainer = Mock()
    monkeypatch.setattr(training.pl, "Trainer", Mock(return_value=trainer))

    result = CliRunner().invoke(training.run, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    trainer.fit.assert_called_once()
    mapping = dataset.map.call_args
    assert mapping.args == (training.process_data,)
    assert mapping.kwargs["fn_kwargs"] == {"aux_layout": layout}
    features = mapping.kwargs["features"]
    assert features["input"].shape == (16380, input_width)
    assert features["output"].shape == (16380, target_width)
    model_args = forecaster.call_args
    assert model_args.kwargs["feature_dim"] == target_width
    assert model_args.kwargs["aux_dim"] == input_width - target_width
    assert list(map(tuple, model_args.args[0])) == [
        (lat, lon) for lat in sample["latitude"] for lon in sample["longitude"]
    ]
