"""SASE: entropy of source power distribution over a Leopardi equal-area sphere partition."""

import json
import numpy as np
import pandas as pd
from scipy.stats import entropy
from pathlib import Path
from typing import List, Optional


class LeopardiPartitioner:
    """Recursive zonal equal-area partition of the unit sphere into N regions."""

    def __init__(self, num_bins: int = 64):
        if num_bins < 1:
            raise ValueError("num_bins must be >= 1")
        self.num_bins = num_bins
        self.regions = self._generate_partitioning()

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
        for collar_idx, n_regions in enumerate(zones['regions_in_collar']):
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
        azimuth_rad = np.mod(np.deg2rad(azimuth_deg), 2 * np.pi)
        elevation_rad = np.deg2rad(elevation_deg)
        colatitude = np.pi / 2 - elevation_rad

        for region in self.regions:
            if self._point_in_region(azimuth_rad, colatitude, region):
                return region['bin_id']

        return self._find_nearest_region(azimuth_rad, colatitude)

    def _point_in_region(self, azimuth: float, colatitude: float, region: dict) -> bool:
        colat_min = np.pi / 2 - region['elevation_max']
        colat_max = np.pi / 2 - region['elevation_min']

        if not (colat_min - 1e-9 <= colatitude <= colat_max + 1e-9):
            return False

        az_min = region['azimuth_min']
        az_max = region['azimuth_max']

        if az_min <= az_max:
            return az_min - 1e-9 <= azimuth <= az_max + 1e-9
        else:
            return (azimuth >= az_min - 1e-9) or (azimuth <= az_max + 1e-9)

    def _find_nearest_region(self, azimuth: float, colatitude: float) -> int:
        # fallback for floating-point boundary misses: use chordal 3D distance
        x = np.sin(colatitude) * np.cos(azimuth)
        y = np.sin(colatitude) * np.sin(azimuth)
        z = np.cos(colatitude)

        min_dist = float('inf')
        nearest_id = 0

        for region in self.regions:
            center_az = (region['azimuth_min'] + region['azimuth_max']) / 2
            center_el = (region['elevation_min'] + region['elevation_max']) / 2
            center_colat = np.pi / 2 - center_el
            cx = np.sin(center_colat) * np.cos(center_az)
            cy = np.sin(center_colat) * np.sin(center_az)
            cz = np.cos(center_colat)

            dist = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            if dist < min_dist:
                min_dist = dist
                nearest_id = region['bin_id']

        return nearest_id


def compute_sase_simple(source_positions: np.ndarray,
                         source_powers: np.ndarray,
                         num_bins: int = 64,
                         partitioner: Optional[LeopardiPartitioner] = None) -> float:
    """SASE for one frame: entropy of source_powers binned by source_positions."""
    if partitioner is None:
        partitioner = LeopardiPartitioner(num_bins)

    bin_powers = np.zeros(partitioner.num_bins)

    for (azimuth, elevation), power in zip(source_positions, source_powers):
        if power > 0:
            bin_id = partitioner.find_bin_for_point(azimuth, elevation)
            bin_powers[bin_id] += power

    total_power = np.sum(bin_powers)

    if total_power > 0:
        bin_probs = bin_powers / total_power
        return float(entropy(bin_probs, base=2))
    return 0.0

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

    timestamps = []
    sase_values = []

    for entry in metadata['entries']:
        timestamp_ms = entry['timestamp_ms']
        sources = entry.get('sources', [])

        positions = []
        powers = []
        for source in sources:
            power = source.get('dry_power_distance_weighted', 0)
            if power > 0:
                positions.append((source.get('azimuth_deg', 0), source.get('elevation_deg', 0)))
                powers.append(power)

        sase = compute_sase_simple(np.array(positions), np.array(powers), partitioner=partitioner) if positions else 0.0

        timestamps.append(timestamp_ms)
        sase_values.append(sase)

    return pd.DataFrame({
        'timestamp_ms': timestamps,
        'sase': sase_values,
    })
