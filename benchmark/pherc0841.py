"""Agreement of crushed_ink with the public human ink annotations of PHerc0841, on the 60,213 points of villa pull request 2877.

    python benchmark/pherc0841.py OUT_DIR [--step 128] [--segments 0 1 2]

The points are the 2.403 um mesh nodes inside the supervised and validation areas of three segments (six 5 mm tiles), carried to the
9.366 um scan. Each one is read as the maximum of the ink volume from -4 to +4 voxels along the normal of the mesh. The meshes and
the labels are only used here, to score: crushed_ink sees nothing but the scan.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crushed_ink

SCROLL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"
VOLUME = SCROLL + "volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0"
LABELS = "/ink-labels/2.403um-volume-20260319124803/20260918/"
SCANS = "-on-20260319124803-2.403um.tifxyz", "-on-20250821151531-9.366um.tifxyz"
SEGMENTS = {  # name: corners of its 5 mm tiles (104 nodes) on the 2.403 um mesh
    "20260220213127-w00": ((312, 624), (416, 624), (520, 520)),
    "20260220214732-auto_grown_20260220144552896": ((520, 312), (156, 416)),
    "20260221022814-auto_grown_20260220174252405": ((208, 468),),
}


def mesh(segment: str, scan: str) -> np.ndarray:
    import tifffile
    base = f"{SCROLL}segments/{segment}/mesh/{segment.split('-')[0]}{scan}/"
    p = np.stack([tifffile.imread(io.BytesIO(urllib.request.urlopen(base + c + ".tif", timeout=120).read())) for c in "zyx"], -1)
    p = p.astype(np.float64)
    p[~(np.isfinite(p) & (p >= 0)).all(-1)] = np.nan
    return p


def bilinear(a: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    inside = (i >= 0) & (j >= 0) & (i + 1 < a.shape[0]) & (j + 1 < a.shape[1])
    i, j = np.clip(i, 0, a.shape[0] - 2), np.clip(j, 0, a.shape[1] - 2)
    u, v = (y - i)[..., None], (x - j)[..., None]
    out = (a[i, j] * (1 - u) + a[i + 1, j] * u) * (1 - v) + (a[i, j + 1] * (1 - u) + a[i + 1, j + 1] * u) * v
    out[~inside] = np.nan
    return out


def points(segment: str):
    """Points (9 offsets, n, zyx) on the 9.366 um scan and whether each one is annotated as ink."""
    import zarr
    fine, coarse = (mesh(segment, s) for s in SCANS)
    h, w = fine.shape[:2]
    i, j = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    p = bilinear(coarse, (i + 0.5) * coarse.shape[0] / h - 0.5, (j + 0.5) * coarse.shape[1] / w - 0.5)
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.zeros((h, w), bool)
    for y, x in SEGMENTS[segment]:
        ok[y:y + 104, x:x + 104] = True
    ok &= np.isfinite(fine).all(-1) & np.isfinite(p).all(-1)
    y, x = np.nonzero(ok)
    a, b = y.min() * 20, x.min() * 20
    crop = {k: zarr.open(f"{SCROLL}segments/{segment}{LABELS}{k}.zarr/0", mode="r")[a:y.max() * 20 + 1, b:x.max() * 20 + 1] > 0
            for k in ("inklabels", "supervision", "validation")}
    at = {k: v[y * 20 - a, x * 20 - b] for k, v in crop.items()}
    keep = at["supervision"] & at["validation"] & np.isfinite(n[y, x]).all(-1)
    p, n = p[y, x][keep], n[y, x][keep]
    return p + np.arange(-4, 5)[:, None, None] * n, at["inklabels"][keep]


def auc(score: np.ndarray, ink: np.ndarray) -> float:
    _, inverse, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = int(ink.sum())
    return float((rank[ink].sum() - n * (n + 1) / 2) / (n * (len(ink) - n)))


def read(field, q: np.ndarray) -> np.ndarray:
    """Linear interpolation of a dictionary of chunks of 128 at the points q (n, zyx)."""
    out, base = np.zeros(len(q), np.float32), np.floor(q).astype(int)
    f = q - base
    for d in np.ndindex(2, 2, 2):
        v, w = base + d, np.prod(np.where(d, f, 1 - f), 1)
        for k in np.unique(v // 128, axis=0):
            m = (v // 128 == k).all(1)
            c = v[m] - k * 128
            out[m] += w[m] * field[tuple(int(t) for t in k)][c[:, 0], c[:, 1], c[:, 2]]
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("out", type=Path)
    a.add_argument("--step", type=int, default=128)
    a.add_argument("--segments", type=int, nargs="+", default=[0, 1, 2])
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    volume = crushed_ink.Volume(VOLUME)
    predictor = crushed_ink.Predictor(volume, crushed_ink.SURFACE, crushed_ink.READERS, crushed_ink.outline(VOLUME), a.step)
    rows = {}
    for name in (list(SEGMENTS)[i] for i in a.segments):
        q, ink = points(name)
        near = set()
        for d in np.ndindex(2, 2, 2):
            near |= {tuple(int(t) for t in k) for k in np.unique((np.floor(q.reshape(-1, 3)).astype(int) + d) // 128, axis=0)}
        field = {}
        predictor.read, predictor.partial, volume.kept = set(), {}, {}
        for number, k in enumerate(sorted(near), 1):
            saved = a.out / f"{name.split('-')[0]}-{'-'.join(map(str, k))}.npy"
            if not saved.exists():
                np.save(saved, predictor.chunk(k))
                print(f"{name}: chunk {number} of {len(near)}", flush=True)
            field[k] = np.load(saved)
        y = np.stack([read(field, p) for p in q])
        rows[name] = {"points": len(ink), "ink": round(float(ink.mean()), 3), "auc_band": round(auc(y.max(0), ink), 4), "auc_point": round(auc(y[4], ink), 4)}
        print(name, rows[name], flush=True)
    rows["mean"] = {k: round(float(np.mean([r[k] for r in rows.values()])), 4) for k in ("auc_band", "auc_point")}
    print("mean", rows["mean"])
    (a.out / "result.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
