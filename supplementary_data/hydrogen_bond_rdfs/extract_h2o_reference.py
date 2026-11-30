#!/usr/bin/env python3
"""Recover 298 K H2O reference curves from the published SVG vector paths.

Fig. 13(a) and Fig. 14(a) in Li et al., arXiv:2512.23939v1, reproduce
Soper and Benmore's experimental curves (Phys. Rev. Lett. 101, 065502).
Only the red H2O series in the top-left panel of each figure is used.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen
import xml.etree.ElementTree as ET


BASE_URL = 'https://arxiv.org/html/2512.23939v1/'
FILE_END = '-6panels-Exp-SCAN-SCAN0-MBpol-revPBE-D3-revPBE0-D3.svg'
SOURCE = {
    'OO': '6de1d1bf61d59140221e3873ccb1a83d38b1a401d72915254c88284fa6e7f8e6',
    'OH': '992d5bef963622d04cd1a21be20dc9826be254bbf9a68ab6f7b4b866a8782d5b',
}
# SVG drawing coordinates for the first panel. Calibrated with the labelled
# major ticks in the published PDF and their corresponding SVG tick paths.
# (first x tick in drawing units, angstroms of first tick, drawing units/A,
#  y = 0 drawing position, drawing units per unit g, right axis boundary)
AXES = {
    'OO': (41.72528, 2.0, (75.50295 - 41.72528) / 0.5, 167.87381, 198.24219 - 167.87381, 305.1911),
    'OH': (41.72528, 0.0, (85.47452 - 41.72528), 166.20337, (201.85134 - 166.20337) / 2, 304.2207),
}
NUM = re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)')


def points_from_path(path):
    """Read absolute SVG polyline commands with implied repeated arguments."""
    points = []
    for command, args in re.findall(r'([A-Z])([^A-Z]+)', path):
        values = [float(n) for n in NUM.findall(args)]
        if command in 'ML':
            points.extend(zip(values[::2], values[1::2], strict=True))
        elif command == 'H':
            points.extend((x, points[-1][1]) for x in values)
        elif command == 'V':
            points.extend((points[-1][0], y) for y in values)
        else:
            raise ValueError(f'Unsupported SVG path command {command}')
    return points


def extract(kind, source_directory):
    name = f'g{kind}{FILE_END}'
    if source_directory is None:
        with urlopen(BASE_URL + name, timeout=30) as response:
            data = response.read()
    else:
        data = (source_directory / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE[kind], f'Source version changed for {name}'

    root = ET.fromstring(data)
    candidates = []
    for item in root.iter('{http://www.w3.org/2000/svg}path'):
        path = item.get('d', '')
        if item.get('stroke') != '#ff0000' or len(path) < 500:
            continue
        start = re.match(r'^M([-\d.]+) ([-\d.]+)', path)
        if start and float(start[1]) < 100 and 166 < float(start[2]) < 169:
            candidates.append(path)
    assert len(candidates) == 1, f'Unclear experimental path selection in {name}'

    x0, r0, x_scale, y0, y_scale, right = AXES[kind]
    data = [((x - x0) / x_scale + r0, (y - y0) / y_scale)
            for x, y in points_from_path(candidates[0]) if x0 <= x <= right]
    assert len(data) > 60
    assert all(q[0] >= p[0] for p, q in zip(data, data[1:]))
    plot_range = (2.5, 3.1) if kind == 'OO' else (1.5, 2.1)
    peak = max((p for p in data if plot_range[0] < p[0] < plot_range[1]), key=lambda p: p[1])
    print(f'{kind}: {len(data)} vertices, first peak at {peak[0]:.4f} A, g={peak[1]:.4f}')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-directory', type=Path, help='Read saved SVGs instead of downloading')
    parser.add_argument('--data-directory', type=Path, default=Path(__file__).parent / 'data')
    args = parser.parse_args()
    path = args.data_directory / 'water_methanol_rdfs.csv'
    traces = {kind: extract(kind, args.source_directory) for kind in ('OO', 'OH')}
    for kind, data in traces.items():
        with (args.data_directory / f'experiment_{kind.lower()}.dat').open('w') as stream:
            for r, g in data:
                stream.write(f'{r:.7f} {g:.7f}\n')
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [row for row in reader if not (row['solute'] == 'water' and row['model'] == 'Experiment')]
    for contact, kind in (('O-O', 'OO'), ('O-H', 'OH'), ('H-O', 'OH')):
        rows.extend(dict(solute='water', contact=contact, model='Experiment', r_A=f'{r:.7f}', g=f'{g:.7f}')
                    for r, g in traces[kind])
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
