# The shape of water, the shape of risk: code for Figure 1

This repository contains the code that generates the synthetic example and Figure 1 of

> N. E. Protonotarios, E. Voukouvalas, G. M. Karagiannis and C. E. Synolakis,
> *The shape of water, the shape of risk: Mathematical foresight in a changing coastline*,
> submitted to *PNAS Nexus*.

## What it does

The script builds a synthetic coastal plain with a village on a small hill joined to the inland high ground by a low ridge. For a rising water level it computes

- the flooded region, as the ground connected to the sea by a path at or below the water level;
- the dry islands enclosed by the flood and their prominences, from the merge tree of the terrain;
- the bottleneck elevation of every place and its evacuation depth, the deepest water on its best route to high ground, by a minimax variant of Dijkstra's algorithm;

and draws the four panels of Figure 1. The terrain roughness is drawn with a fixed random seed, so the figure is exactly reproducible.

## How to run

```
pip install -r requirements.txt
python synthetic_flood_topology.py
```

The figure is written to `output/synthetic_flood_topology.pdf` and `.png`, next to the script. The script also prints the quantities reported in the paper, among them the saddle elevation (3.79 m), the village elevation (6.03 m) and the village's evacuation depth at a water level of 5 m (1.21 m).

Tested with Python 3.12, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## License

MIT, see `LICENSE`.
