"""Boundary conditions for local attention positions, with no memory-token slots."""

import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).resolve().parents[1] / 'wan/modules/local_position.py'
spec = importlib.util.spec_from_file_location('local_position', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
positions = module.local_window_positions


@pytest.mark.parametrize('start,frames,recent,expected', [
    (0, 3, 0, (0, 2, 2)),
    (3, 3, 3, (3, 3, 5)),
    (9, 3, 9, (9, 3, 11)),
    (18, 3, 9, (18, 12, 20)),
    (1200, 3, 9, (18, 12, 20)),
    (0, 21, 18, (0, 3, 20)),
])
def test_startup_saturation_and_bulk_positions(start, frames, recent, expected):
    result = positions(start, frames, recent, 21)
    assert (result['q_start'], result['local_start'], result['q_last']) == expected
    assert result['local_end'] == result['q_last']
    assert result['sink_start'] == 0


@pytest.mark.parametrize('args', [(-1, 3, 9, 21), (0, 0, 9, 21), (0, 3, -1, 21), (0, 3, 9, 0)])
def test_invalid_geometry_rejected(args):
    with pytest.raises(ValueError):
        positions(*args)
