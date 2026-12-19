"""Decode the local TopoJSON without requiring a map server."""
import json
from pathlib import Path
import numpy as np


def state_rings():
    topology = json.loads((Path(__file__).parent/"assets/states-10m.json").read_text())
    t = topology["transform"]
    arcs = [np.cumsum(a, axis=0)*t["scale"] + t["translate"] for a in topology["arcs"]]
    rings = []
    for state in topology["objects"]["states"]["geometries"]:
        if int(state["id"]) > 56 or state["id"] in {"02","15"}:
            continue
        polygons = state["arcs"] if state["type"]=="MultiPolygon" else [state["arcs"]]
        for polygon in polygons:
            ring = np.vstack([arcs[i] if i>=0 else arcs[~i][::-1] for i in polygon[0]])
            assert np.allclose(ring[0], ring[-1])
            rings.append(ring)
    return rings
