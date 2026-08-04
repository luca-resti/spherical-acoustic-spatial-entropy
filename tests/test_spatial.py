import json

import numpy as np
import pytest

from src.spatial import LeopardiPartitioner, compute_sase_from_metadata, compute_sase_simple


@pytest.mark.parametrize("n_bins", [1, 2, 3, 8, 32, 64, 100, 128])
def test_partition_count_and_area(n_bins):
    partitioner = LeopardiPartitioner(n_bins)
    assert len(partitioner.regions) == n_bins

    total_area = sum(r['area'] for r in partitioner.regions)
    assert total_area == pytest.approx(4 * np.pi, rel=1e-9)


def test_partition_areas_within_bounds():
    n_bins = 64
    partitioner = LeopardiPartitioner(n_bins)
    ideal = 4 * np.pi / n_bins
    for region in partitioner.regions:
        # guard against degenerate (near-zero) regions
        assert region['area'] > ideal * 0.5
        assert region['area'] < ideal * 1.5


def test_partition_no_degenerate_regions():
    partitioner = LeopardiPartitioner(64)
    for region in partitioner.regions:
        assert region['elevation_max'] > region['elevation_min']
        assert region['area'] > 0.0


def test_partition_azimuth_wraparound():
    partitioner = LeopardiPartitioner(64)
    assert partitioner.find_bin_for_point(0.0, 0.0) == partitioner.find_bin_for_point(360.0, 0.0)


def test_sase_single_source_is_low():
    positions = np.array([[0.0, 0.0]])
    powers = np.array([1.0])
    sase = compute_sase_simple(positions, powers, num_bins=64)
    assert sase < 0.1


def test_sase_zero_power_is_zero():
    positions = np.array([[0.0, 0.0]])
    powers = np.array([0.0])
    assert compute_sase_simple(positions, powers, num_bins=64) == 0.0


def test_sase_opposite_sources_higher_than_close():
    close = compute_sase_simple(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 1.0]), num_bins=64)
    opposite = compute_sase_simple(np.array([[0.0, 0.0], [180.0, 0.0]]), np.array([1.0, 1.0]), num_bins=64)
    assert opposite > close


def test_sase_uniform_approaches_max():
    rng = np.random.default_rng(0)
    n_sources = 200
    positions = rng.uniform(-180, 180, (n_sources, 2))
    powers = np.ones(n_sources)
    sase = compute_sase_simple(positions, powers, num_bins=64)
    assert sase > np.log2(64) * 0.7


def test_sase_from_metadata(tmp_path):
    entries = []
    for t in range(20):
        entries.append({
            'timestamp_ms': float(t * 10.0),
            'sources': [
                {'azimuth_deg': 0.0, 'elevation_deg': 0.0, 'dry_power_distance_weighted': 1.0},
                {'azimuth_deg': 180.0, 'elevation_deg': 0.0, 'dry_power_distance_weighted': 1.0},
            ],
        })
    metadata = {'sase_compliant': True, 'entries': entries}
    metadata_file = tmp_path / 'metadata.json'
    metadata_file.write_text(json.dumps(metadata))

    df = compute_sase_from_metadata(str(metadata_file), num_bins=64)
    assert len(df) == 20
    assert (df['sase'] >= 0).all()
    assert (df['sase'] <= np.log2(64) + 1e-9).all()


def test_sase_from_metadata_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        compute_sase_from_metadata(str(tmp_path / 'missing.json'))


def test_sase_from_metadata_not_compliant(tmp_path):
    metadata_file = tmp_path / 'metadata.json'
    metadata_file.write_text(json.dumps({'sase_compliant': False, 'entries': []}))
    with pytest.raises(ValueError, match='not SASE compliant'):
        compute_sase_from_metadata(str(metadata_file))
