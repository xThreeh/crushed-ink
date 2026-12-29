# crushed-ink

Ink detection directly in the 3D scan of a Herculaneum scroll, also where the scroll is crushed.

`crushed_ink.py` takes a CT scan at 8 to 9.4 µm and writes an OME-Zarr of the same shape with the ink. It needs no mesh, no segment, no axis file and no setting chosen per scroll. It streams the scans of the open data bucket and runs on one 8 GB GPU.

![Six scrolls: the scan, the existing method, crushed-ink and the reference](six_scrolls.jpg)

## Quick start

```bash
git clone https://github.com/xThreeh/crushed-ink
cd crushed-ink
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

SCANS=s3://vesuvius-challenge-open-data/PHerc0306B/volumes
python crushed_ink.py $SCANS/20250521133212-8.640um-1.2m-116keV-masked.zarr/0 ink.zarr \
  --box 9216 9344 2816 2944 3968 4224
```

The two public weight files are downloaded to `weights/` the first time and checked against their SHA-256.

| Option | What it does |
|---|---|
| `--box` | Region to read, as `z0 z1 y0 y1 x0 x1`. `-1` means to the end. Without it, the whole volume |
| `--part i/n` | Every n-th column of the box, so n GPUs can share a scroll. A run that stops continues where it was |
| `--step 192` | 3.4 times fewer cubes, with less blending. The figures below use the default, 128 |

A cube of 256 voxels takes about 4.5 s on an RTX 4060 (8 GB), and empty cubes are skipped. The output goes from 1 to 255, about 45 on blank papyrus, and 0 means that nothing was read. Use the masked version of a scan: the program needs its outline.

## How it works

1. **Sheets.** `surface_m7` marks the papyrus sheets of one cube of 256 voxels (2.2 to 2.4 mm).
2. **Direction.** The direction of the sheets comes from that mark. In crushed papyrus the brightness of the scan points the wrong way: its median error reached 37° on one sheet of PHerc0846A, against 6 to 20° for the mark.
3. **Reading.** Parallel surfaces follow that direction and fill the cube, one every four voxels, and `argus-v3` reads 17 layers around each one. Every depth gets an answer, not only the marked sheets.
4. **Written face.** It is found from the outline of the scroll. Walking from a sheet along its normal, the nearer edge of the scroll is the outside, and the text is on the other face. The usual rule, the face that looks at the axis, was right on only 25 to 75% of the points of six of the seven labelled sheets of PHerc0846A. The outline was right on 98 to 100% of all seven.
5. **Blending.** Cubes start every 128 voxels and are blended with fixed linear weights.

Steps 1, 2 and 4 are what this program adds to the existing method. No network was trained here. The networks are rebuilt in plain PyTorch, so no other framework is required.

## Results

The score is the AUC at the sheet: 1 is a perfect order and 0.5 is chance. The existing method uses the same parallel surfaces and the same ink reader, but takes the direction from the brightness of the scan and the written face from the axis. Both were run on the same points.

| Test | Existing method | crushed-ink |
|---|---|---|
| PHerc0846A, crushed: five sheets not used before | 0.647 | **0.679** |
| PHerc0846A, crushed: seven sheets used in development | 0.656 | **0.725** |
| PHerc0841: 60,213 public points | 0.875 | **0.887** |
| Six scrolls: agreement with `reader-v4` on finished segments | 0.930 | **0.938** |

### Crushed scroll, sheets not used before

The method, the 180,000 points and the comparison were written down before the run, which was done once.

| Sheet of PHerc0846A | Existing method | crushed-ink |
|---|---|---|
| in_1 | 0.683 | **0.714** |
| out_1 | 0.664 | **0.669** |
| out_2 | 0.667 | **0.669** |
| abf2 | 0.572 | **0.641** |
| abf2_p28 | 0.648 | **0.703** |

The mean gain is 0.033, and most of it comes from three sheets. Its 95% interval is +0.002 to +0.078 when windows are drawn again within each sheet, and -0.004 to +0.069 when the sheets themselves are the sample.

![Three areas of PHerc0846A: the scan, the existing method, crushed-ink and the labels](crushed_sheets.jpg)

These are the areas with most labelled points in three sheets; in_2 is one of the seven used in development.

### Six scrolls

The figure at the top shows every region that was run, 7 mm wide, none left out. The reference is a model reading the finished segment, so this measures agreement with a model, not with true ink.

| Scroll | Existing method | crushed-ink |
|---|---|---|
| PHerc0306B | 0.964 | **0.965** |
| PHerc0211 | **0.948** | 0.945 |
| PHerc0800 | 0.940 | **0.943** |
| PHerc0814 | 0.875 | **0.892** |
| PHerc0841 | 0.921 | 0.921 |
| PHerc0009B | 0.933 | **0.962** |

### Repeat the benchmark

`python benchmark/pherc0841.py out` rebuilds the PHerc0841 points from the open data, runs the program on them and prints its score. The three segments give 0.927, 0.883 and 0.852. Settings were chosen on this scroll.

## Limits

- On crushed papyrus an AUC of 0.68 is far from a clean reading: the output shows where strokes are, and the letters are not readable yet.
- The labels were drawn by people looking at the maps of ink models, so they are not true ink either.
- The outline rule is weak near the middle of a scroll, where both edges are about as far. Against the axis rule in eight scrolls it agrees on 93 to 100% of the points in seven, and on 87% in PHerc0343P.
- The outline is read from a coarse level of the whole scan.
- Sheets written on the outer face are read from the wrong side.

## License

MIT, Franco Ceballos Rastello. The code, models and data that come from elsewhere, with their licenses, are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
