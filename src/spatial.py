"""SASE: entropy of source power distribution over a Leopardi equal-area sphere partition."""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional

_TWO_PI = 2.0 * np.pi
_HALF_PI = 0.5 * np.pi
_DEG2RAD = np.pi / 180.0
_BOUNDARY_TOL = 1e-9


def _shannon_entropy_bits(powers: np.ndarray) -> float:
    """Shannon entropy in bits of non-negative bin powers without scipy wrapper overhead."""
    total = float(np.sum(powers))
    if total <= 0.0:
        return 0.0
    nz = powers[powers > 0.0]
    if nz.size <= 1:
        return 0.0
    probs = nz / total
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


class LeopardiPartitioner:
    """Recursive zonal equal-area partition of the unit sphere into N regions."""

    def __init__(self, num_bins: int = 64):
        if num_bins < 1:
            raise ValueError("num_bins must be >= 1")
        self.num_bins = num_bins
        self._theta_c = 0.0
        self._collar_height = 0.0
        self._n_collars = 0
        self._regions_in_collar: List[int] = []
        self._collar_first_bin: List[int] = []
        self.regions = self._generate_partitioning()
        self._init_lookup_tables()

    def _init_lookup_tables(self) -> None:
        """Precompute contiguous region bounds and 3D centers for O(1) lookup and vectorized fallback."""
        n = len(self.regions)
        self._colat_min = np.empty(n, dtype=np.float64)
        self._colat_max = np.empty(n, dtype=np.float64)
        self._az_min = np.empty(n, dtype=np.float64)
        self._az_max = np.empty(n, dtype=np.float64)
        for i, r in enumerate(self.regions):
            self._colat_min[i] = _HALF_PI - r['elevation_max']
            self._colat_max[i] = _HALF_PI - r['elevation_min']
            self._az_min[i] = r['azimuth_min']
            self._az_max[i] = r['azimuth_max']

        center_az = 0.5 * (self._az_min + self._az_max)
        center_colat = _HALF_PI - 0.5 * (
            np.array([r['elevation_min'] for r in self.regions], dtype=np.float64)
            + np.array([r['elevation_max'] for r in self.regions], dtype=np.float64)
        )
        sin_c = np.sin(center_colat)
        self._cx = sin_c * np.cos(center_az)
        self._cy = sin_c * np.sin(center_az)
        self._cz = np.cos(center_colat)

    def _generate_partitioning(self) -> List[dict]:
        N = self.num_bins
        regions = []

        if N == 1:
            regions.append({
                'bin_id': 0,
                'azimuth_min': 0.0,
                'azimuth_max': 2 * np.pi,
                'elevation_min': -np.pi / 2,
                'elevation_max': np.pi / 2,
                'area': 4 * np.pi,
            })
            return regions

        zones = self._compute_zones(N)
        region_id = 0

        # North polar cap
        theta_c = zones['theta_c']
        self._theta_c = float(theta_c)
        regions.append({
            'bin_id': region_id,
            'azimuth_min': 0.0,
            'azimuth_max': 2 * np.pi,
            'elevation_min': np.pi / 2 - theta_c,
            'elevation_max': np.pi / 2,
            'area': 4 * np.pi / N,
        })
        region_id += 1

        # Collars
        zone_colats = zones['zone_colats']
        self._regions_in_collar = list(zones['regions_in_collar'])
        self._n_collars = len(self._regions_in_collar)
        self._collar_height = (np.pi - 2.0 * theta_c) / self._n_collars if self._n_collars > 0 else 0.0
        self._collar_first_bin = []

        for collar_idx, n_regions in enumerate(zones['regions_in_collar']):
            self._collar_first_bin.append(region_id)
            theta1 = zone_colats[collar_idx]
            theta2 = zone_colats[collar_idx + 1]
            collar_area = 2 * np.pi * (np.cos(theta1) - np.cos(theta2))
            region_area = collar_area / n_regions

            for j in range(n_regions):
                azimuth_min = 2 * np.pi * j / n_regions
                azimuth_max = 2 * np.pi * (j + 1) / n_regions
                regions.append({
                    'bin_id': region_id,
                    'azimuth_min': azimuth_min,
                    'azimuth_max': azimuth_max,
                    'elevation_min': np.pi / 2 - theta2,
                    'elevation_max': np.pi / 2 - theta1,
                    'area': region_area,
                })
                region_id += 1

        # South polar cap
        regions.append({
            'bin_id': region_id,
            'azimuth_min': 0.0,
            'azimuth_max': 2 * np.pi,
            'elevation_min': -np.pi / 2,
            'elevation_max': -(np.pi / 2 - theta_c),
            'area': 4 * np.pi / N,
        })

        return regions

    def _compute_zones(self, N: int) -> dict:
        """Compute collar boundaries and per-collar region counts for N >= 2."""
        theta_c = np.arccos(1 - 2.0 / N)

        if N == 2:
            return {
                'theta_c': theta_c,
                'zone_colats': [theta_c, np.pi - theta_c],
                'regions_in_collar': [],
            }

        collar_band = np.pi - 2 * theta_c
        ideal_collar_angle = np.sqrt(4 * np.pi / N)
        ideal_n_collars = collar_band / ideal_collar_angle
        n_collars = max(1, int(round(ideal_n_collars)))
        collar_height = collar_band / n_collars

        # rounding so collar counts sum to N - 2
        # TODO: add a warning if rounding result deviates toomuch from ideal number of collars
        ideal_counts = []
        for j in range(1, n_collars + 1):
            theta1 = theta_c + (j - 1) * collar_height
            theta2 = theta_c + j * collar_height
            y_j = (N / 2.0) * (np.cos(theta1) - np.cos(theta2))
            ideal_counts.append(y_j)

        actual_counts = []
        cum_ideal = 0.0
        cum_actual = 0
        for y in ideal_counts:
            cum_ideal += y
            new_cum_actual = int(round(cum_ideal))
            count = new_cum_actual - cum_actual
            actual_counts.append(max(1, count))
            cum_actual = new_cum_actual

        # fix up rounding residual on the largest collar to ensure total is N
        residual = (N - 2) - sum(actual_counts)
        if residual != 0:
            largest_idx = int(np.argmax(actual_counts))
            actual_counts[largest_idx] += residual

        zone_colats = [theta_c + j * collar_height for j in range(n_collars + 1)]

        return {
            'theta_c': theta_c,
            'zone_colats': zone_colats,
            'regions_in_collar': actual_counts,
        }

    def find_bin_for_point(self, azimuth_deg: float, elevation_deg: float) -> int:
        """Bin ID containing (azimuth_deg, elevation_deg). 0=front, 90=right; 0=horizon, 90=zenith."""
        azimuth_rad = (float(azimuth_deg) * _DEG2RAD) % _TWO_PI
        colatitude = _HALF_PI - float(elevation_deg) * _DEG2RAD

        N = self.num_bins
        if -_BOUNDARY_TOL <= azimuth_rad <= _TWO_PI + _BOUNDARY_TOL:
            # North polar cap (or single-bin sphere)
            if self._colat_min[0] - _BOUNDARY_TOL <= colatitude <= self._colat_max[0] + _BOUNDARY_TOL:
                return 0

            if self._n_collars > 0 and self._collar_height > 0.0:
                c_est = int((colatitude - self._theta_c) / self._collar_height)
                c_start = 0 if c_est < 1 else (self._n_collars - 1 if c_est - 1 >= self._n_collars else c_est - 1)
                c_end = self._n_collars if c_est + 2 > self._n_collars else (0 if c_est + 2 < 0 else c_est + 2)
                for c in range(c_start, c_end):
                    first_bin = self._collar_first_bin[c]
                    if self._colat_min[first_bin] - _BOUNDARY_TOL <= colatitude <= self._colat_max[first_bin] + _BOUNDARY_TOL:
                        n_reg = self._regions_in_collar[c]
                        j_est = int(azimuth_rad * n_reg / _TWO_PI)
                        j_start = 0 if j_est < 1 else (n_reg - 1 if j_est - 1 >= n_reg else j_est - 1)
                        j_end = n_reg if j_est + 2 > n_reg else (0 if j_est + 2 < 0 else j_est + 2)
                        for j in range(j_start, j_end):
                            bid = first_bin + j
                            if self._az_min[bid] - _BOUNDARY_TOL <= azimuth_rad <= self._az_max[bid] + _BOUNDARY_TOL:
                                return bid

            # South polar cap
            if N > 1 and self._colat_min[N - 1] - _BOUNDARY_TOL <= colatitude <= self._colat_max[N - 1] + _BOUNDARY_TOL:
                return N - 1

        return self._find_nearest_region(azimuth_rad, colatitude)

    def _point_in_region(self, azimuth: float, colatitude: float, region: dict) -> bool:
        colat_min = _HALF_PI - region['elevation_max']
        colat_max = _HALF_PI - region['elevation_min']

        if not (colat_min - _BOUNDARY_TOL <= colatitude <= colat_max + _BOUNDARY_TOL):
            return False

        az_min = region['azimuth_min']
        az_max = region['azimuth_max']

        if az_min <= az_max:
            return az_min - _BOUNDARY_TOL <= azimuth <= az_max + _BOUNDARY_TOL
        else:
            return (azimuth >= az_min - _BOUNDARY_TOL) or (azimuth <= az_max + _BOUNDARY_TOL)

    def _find_nearest_region(self, azimuth: float, colatitude: float) -> int:
        # fallback for floating-point boundary misses: use chordal 3D distance
        sin_c = math.sin(colatitude)
        x = sin_c * math.cos(azimuth)
        y = sin_c * math.sin(azimuth)
        z = math.cos(colatitude)

        dx = x - self._cx
        dy = y - self._cy
        dz = z - self._cz
        return int(np.argmin(dx * dx + dy * dy + dz * dz))


def compute_sase_simple(source_positions: np.ndarray,
                         source_powers: np.ndarray,
                         num_bins: int = 64,
                         partitioner: Optional[LeopardiPartitioner] = None) -> float:
    """SASE for one frame: entropy of source_powers binned by source_positions."""
    if partitioner is None:
        partitioner = LeopardiPartitioner(num_bins)

    bin_powers = np.zeros(partitioner.num_bins, dtype=np.float64)
    find_bin = partitioner.find_bin_for_point

    for (azimuth, elevation), power in zip(source_positions, source_powers):
        if power > 0:
            bin_id = find_bin(azimuth, elevation)
            bin_powers[bin_id] += power

    return _shannon_entropy_bits(bin_powers)


def compute_sase_from_metadata(metadata_path: str, num_bins: int = 64) -> pd.DataFrame:
    """SASE time series from a source-trajectory metadata JSON file. See README for the schema."""
    metadata_path = Path(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    if not metadata.get('sase_compliant', False):
        raise ValueError("Metadata is not SASE compliant")

    partitioner = LeopardiPartitioner(num_bins)
    find_bin = partitioner.find_bin_for_point
    bin_powers = np.zeros(num_bins, dtype=np.float64)

    timestamps = []
    sase_values = []

    for entry in metadata['entries']:
        timestamp_ms = entry['timestamp_ms']
        sources = entry.get('sources', [])

        if sources:
            bin_powers.fill(0.0)
            has_power = False
            for source in sources:
                power = source.get('dry_power_distance_weighted', 0)
                if power > 0:
                    bin_id = find_bin(source.get('azimuth_deg', 0), source.get('elevation_deg', 0))
                    bin_powers[bin_id] += power
                    has_power = True
            sase = _shannon_entropy_bits(bin_powers) if has_power else 0.0
        else:
            sase = 0.0

        timestamps.append(timestamp_ms)
        sase_values.append(sase)

    return pd.DataFrame({
        'timestamp_ms': timestamps,
        'sase': sase_values,
    })
