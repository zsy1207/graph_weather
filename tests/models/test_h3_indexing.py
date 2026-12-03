"""Geographic consistency of the global H3 graph."""

import math

import h3
import pytest
import torch

from graph_weather.models.layers.assimilator_decoder import AssimilatorDecoder
from graph_weather.models.layers.assimilator_encoder import AssimilatorEncoder
from graph_weather.models.layers.encoder import Encoder


@pytest.mark.parametrize("encoder_cls", [Encoder, AssimilatorEncoder])
def test_latent_neighborhood_matches_input_and_output_grids(encoder_cls):
    """A cell exchanges messages with its actual H3 neighbors in all three graphs."""
    resolution = 1
    center = h3.latlng_to_cell(0.0, 0.0, resolution)
    cells = sorted(h3.grid_disk(center, 1))
    coords = [h3.cell_to_latlng(cell) for cell in cells]
    if encoder_cls is Encoder:
        encoder = Encoder(coords, resolution=resolution)
        input_graph = encoder.graph
    else:
        encoder = AssimilatorEncoder(resolution=resolution)
        observations = torch.tensor([[lat, lon, 0.0] for lat, lon in coords])
        input_graph = encoder.create_input_graph(torch.zeros(1, len(coords), 2), observations)

    # Read row identities from the actual observation-to-cell edges.
    row_by_cell = {
        cells[source]: target - len(coords) for source, target in input_graph.edge_index.T.tolist()
    }
    sources, targets = encoder.latent_graph.edge_index
    center_edges = sources == row_by_cell[center]
    neighbor_rows = targets[center_edges].tolist()
    assert sorted(neighbor_rows) == sorted(row_by_cell.values())

    decoder = AssimilatorDecoder([h3.cell_to_latlng(center)], resolution=resolution)
    assert sorted(decoder.graph.edge_index[0].tolist()) == sorted(neighbor_rows)

    distance_by_row = {
        row: h3.great_circle_distance(
            h3.cell_to_latlng(center), h3.cell_to_latlng(cell), unit="rads"
        )
        for cell, row in row_by_cell.items()
    }
    distances = [distance_by_row[row] for row in neighbor_rows]
    expected = torch.tensor([[math.sin(d), math.cos(d)] for d in distances])
    torch.testing.assert_close(encoder.latent_graph.edge_attr[center_edges], expected)
