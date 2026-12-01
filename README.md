# The shape of water, the shape of risk

Code for the figures of the paper "The shape of water, the shape of risk:
Mathematical foresight in a changing coastline" by N. E. Protonotarios,
E. Voukouvalas, G. M. Karagiannis and C. E. Synolakis.

## Contents

- `synthetic_flood_topology.py` builds the synthetic coastal terrain, floods
  it under the connected-inundation rule, and computes the flooded area, the
  number of dry islands, their prominences, the bottleneck elevations and the
  evacuation depth. It prints the numbers quoted in the paper and draws
  Figure 1.
- `notation_figure.py` draws the definition sketch of the variables
  (Figure 2, Supplementary Material).

## Requirements

Python 3 with `numpy`, `scipy` and `matplotlib`.

## Usage

    python synthetic_flood_topology.py
    python notation_figure.py

Each script writes its figure, as PDF and PNG, to an `output` folder next to
the script. The first takes about half a minute. The terrain uses a fixed
random seed, so the results are exactly reproducible.

## Archive

All versions are archived on Zenodo: https://doi.org/10.5281/zenodo.23989915

## License

MIT, see `LICENSE`.
