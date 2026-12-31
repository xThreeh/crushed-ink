"""Ink in the 3D volume of a scroll without a segmentation, also where the scroll is crushed.

Everything but the outline of point 3 comes from one 256-voxel cube (2.2 to 2.4 mm):
1. surface_m7 marks the sheets, and the mark gives their direction. The brightness of the scan alone loses it in crushed papyrus.
2. Parallel surfaces (see parallel.py) follow that direction and fill the cube, one every four
   voxels, and the ink readers read each one. So every depth gets an answer, not only the marked sheets.
3. The written face is the one that looks away from the nearer edge of the scroll, so no axis is needed (see Outline).
Neighbouring cubes are blended with fixed linear weights. Nothing is trained here and no setting changes between scrolls.

The networks are rebuilt in plain PyTorch from the names of their weights, so neither nnU-Net nor villa is needed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .parallel import Lift, half_type
except ImportError:  # run as a script
    from parallel import Lift, half_type

LAYERS = 17
SURFACE, READERS = "weights/m7.pth", ("weights/argus-v3.pth",)
HUB = "https://huggingface.co/"
WEIGHTS = {  # file: where it is published and its SHA-256
    "m7.pth": (HUB + "scrollprize/surface_m7_nnunet/resolve/main/fold_0/checkpoint_best.pth",
               "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e"),
    "argus-v3.pth": (HUB + "ruiconte/argus-v3/resolve/main/argus-v3.pth",
                     "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
}


def fetch(path: str) -> str:
    """Path of a weight file, downloaded from Hugging Face and checked the first time it is needed."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        if p.name not in WEIGHTS:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {p.name}", flush=True)
        url, digest = WEIGHTS[p.name]
        torch.hub.download_url_to_file(url, str(p), hash_prefix=digest, progress=False)
    return str(p)


class _Step(nn.Module):
    """Convolution, norm and activation, named as nnU-Net and villa store them."""

    def __init__(self, d, a, b, k=3, s=1, active=True, bias=True):
        super().__init__()
        conv, norm = (nn.Conv2d, nn.InstanceNorm2d) if d == 2 else (nn.Conv3d, nn.InstanceNorm3d)
        self.conv = conv(a, b, k, s, k // 2, bias=bias)
        self.norm = norm(b, eps=1e-5, affine=True)
        self.active = active

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu(x, 0.01, True) if self.active else x


class _Residual(nn.Module):
    def __init__(self, d, a, b, s):
        super().__init__()
        self.conv1, self.conv2 = _Step(d, a, b, 3, s), _Step(d, b, b, active=False)
        pool = nn.AvgPool2d if d == 2 else nn.AvgPool3d
        self.skip = None
        if s > 1 or a != b:  # index 1 is the projection, as in the weights
            self.skip = nn.Sequential(pool(s, s) if s > 1 else nn.Identity(), _Step(d, a, b, 1, 1, False, False) if a != b else nn.Identity())

    def forward(self, x):
        return F.leaky_relu(self.conv2(self.conv1(x)) + (x if self.skip is None else self.skip(x)), 0.01, True)


class ResUNet(nn.Module):
    """Residual U-Net of nnU-Net, six levels, in 2 or 3 dimensions. `skip` leaves out the last levels: 1 answers at half the resolution."""

    CH, N = (32, 64, 128, 256, 320, 320), (1, 3, 4, 6, 6, 6)

    def __init__(self, d: int, n_in: int, n_out: int, skip: int = 0):
        super().__init__()
        ch, up = self.CH, nn.ConvTranspose2d if d == 2 else nn.ConvTranspose3d
        self.stem = _Step(d, n_in, ch[0])
        self.enc = nn.ModuleList(
            nn.Sequential(*(_Residual(d, (ch[max(i - 1, 0)] if j == 0 else c), c, 2 if i and j == 0 else 1) for j in range(n)))
            for i, (c, n) in enumerate(zip(ch, self.N)))
        self.up = nn.ModuleList(up(ch[-1 - i], ch[-2 - i], 2, 2) for i in range(5 - skip))
        self.dec = nn.ModuleList(_Step(d, 2 * ch[-2 - i], ch[-2 - i]) for i in range(5 - skip))
        self.fin = (nn.Conv2d if d == 2 else nn.Conv3d)(ch[skip], n_out, 1)

    def forward(self, x):
        x, hs = self.stem(x), []
        for e in self.enc:
            x = e(x)
            hs.append(x)
        for k, (u, c) in enumerate(zip(self.up, self.dec)):
            x = c(torch.cat([u(x), hs[-2 - k]], 1))
        return self.fin(x)


def _translate(weights: dict, enc: str, dec: str, fin: str) -> dict:
    """Weight names of nnU-Net or villa to those of ResUNet."""
    out = {}
    for k, v in weights.items():
        if "all_modules" in k:
            continue
        for de, a in ((enc + "stem.convs.0.", "stem."), (dec + "transpconvs.", "up."), (fin, "fin.")):
            if k.startswith(de):
                out[a + k[len(de):]] = v
        if k.startswith(enc + "stages."):
            i, _, j, rest = k[len(enc) + 7:].split(".", 3)
            out[f"enc.{i}.{j}.{rest}"] = v
        elif k.startswith(dec + "stages."):
            i, _, _, rest = k[len(dec) + 7:].split(".", 3)
            out[f"dec.{i}.{rest}"] = v
    return out


def robust(x: torch.Tensor) -> torch.Tensor:
    """Normalisation of the readers: clip to percentiles 1 and 99, median and median deviation. Empty voxels do not count and become 0."""
    k = len(x)
    y = x.reshape(k, -1)
    s = y[:, ::23]
    s = torch.where(s > 0, s, torch.nan)
    q = torch.nanquantile(s, torch.tensor([0.01, 0.99], device=x.device), dim=1)
    c = torch.minimum(torch.maximum(s, q[0][:, None]), q[1][:, None])
    m = c.nanmedian(1).values[:, None]
    d = 1.4826 * (c - m).abs().nanmedian(1).values[:, None]
    z = (torch.minimum(torch.maximum(y, q[0][:, None]), q[1][:, None]) - m) / d.clamp(min=1e-3)
    return torch.nan_to_num(torch.where(y > 0, z, 0.0)).view(x.shape)


class Reader(nn.Module):
    """Reader v3 and v4, argus-v3 and those retrained from them: two 3D convolutions, attention and maximum over depth, and a 2D U-Net."""

    def __init__(self, path: str, order: str = "attention-max"):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(1, 16, 3, padding=1, bias=False), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01, True),
                               nn.Conv3d(16, 16, 3, padding=1, bias=False), nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(0.01, True))
        self.at, self.net, self.order = nn.Conv3d(16, 1, 1), ResUNet(2, 32, 1), order
        p = torch.load(path, map_location="cpu", weights_only=True)["model"]
        d = "depth_fusion."
        self.f.load_state_dict({k[len(d) + 9:]: v for k, v in p.items() if k.startswith(d + "features")})
        self.at.load_state_dict({k[len(d) + 17:]: v for k, v in p.items() if k.startswith(d + "attention")})
        self.net.load_state_dict(_translate(p, "network.shared_encoder.", "network.shared_decoder.", "network.task_heads.ink."))

    def forward(self, x):  # x: (batch, 1, layers, height, width)
        f = self.f(x)
        a = (f * self.at(f).softmax(2)).sum(2)
        other = f.amax(2) if "max" in self.order else f.mean(2)
        return self.net(torch.cat([a, other] if self.order.startswith("attention") else [other, a], 1))


def load_surface(path: str, exact: bool = False) -> nn.Module:
    net = ResUNet(3, 1, 2, skip=0 if exact else 1)
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, *(type(np.dtype(t)) for t in ("f4", "f8", "i4", "i8"))]):
        p = torch.load(path, map_location="cpu", weights_only=True)["network_weights"]
    p = _translate(p, "encoder.", "decoder.", "decoder.seg_layers.4." if exact else "decoder.seg_layers.3.")
    net.load_state_dict({k: v for k, v in p.items() if exact or not k.startswith(("up.4.", "dec.4."))})
    return net


class Sheets:
    """Where the surface network sees papyrus sheets (0 to 1), in the 256 cube that starts at a voxel of the scan.

    The scan is read by windows of 192 voxels that start every 160, blended with a Gaussian weight. Each one is read once and shared by
    all the cubes that touch it. The answer has half the resolution of the scan, enough for the direction of the sheets.

    With `exact`, each cube is read on its own at full resolution, in eight windows that reach its faces: slower.
    """

    SIZE, STEP = 192, 160

    def __init__(self, net: nn.Module, volume, device="cuda", exact: bool = False):
        self.net, self.volume, self.dev, self.kept, self.exact = net, volume, device, {}, exact
        g = torch.exp(-0.5 * ((torch.arange(self.SIZE // 2, device=device) - (self.SIZE / 2 - 1) / 2) / (self.SIZE / 16)) ** 2)
        self.g = (g[:, None, None] * g[:, None] * g).clamp(min=1e-4)

    def window(self, k):
        if k not in self.kept:
            x = self.volume.box([i * self.STEP for i in k], self.SIZE)
            y = None
            if x.any():
                x = (torch.from_numpy(x).to(self.dev).float().clamp(0, 212) - 87.544) / 47.744
                with torch.no_grad(), torch.autocast(self.dev, half_type()):
                    y = self.net(x[None, None]).float().softmax(1)[0, 1].half()
            self.kept[k] = y
        return self.kept[k]

    def alone(self, x: torch.Tensor) -> torch.Tensor:
        n = self.SIZE
        x = (x.to(self.dev).float().clamp(0, 212) - 87.544) / 47.744
        g = torch.exp(-0.5 * ((torch.arange(n, device=self.dev) - (n - 1) / 2) / (n / 8)) ** 2)
        g = (g[:, None, None] * g[:, None] * g).clamp(min=1e-4)
        out, total = torch.zeros_like(x), torch.zeros_like(x)
        for c in np.ndindex(2, 2, 2):
            q = tuple(slice(i * (m - n), i * (m - n) + n) for i, m in zip(c, x.shape))
            with torch.no_grad(), torch.autocast(self.dev, half_type()):
                out[q] += g * self.net(x[q][None, None]).float().softmax(1)[0, 1]
            total[q] += g
        return out / total

    def __call__(self, corner, size: int = 256) -> torch.Tensor:
        if self.exact:
            return self.alone(torch.from_numpy(self.volume.box(corner, size)))
        out = torch.zeros((size // 2,) * 3, device=self.dev)
        total = torch.zeros_like(out)
        first = [(v - self.SIZE) // self.STEP + 1 for v in corner]
        last = [(v + size - 1) // self.STEP for v in corner]
        for d in np.ndindex(*(v - u + 1 for u, v in zip(first, last))):
            k = tuple(int(u + v) for u, v in zip(first, d))
            y = self.window(k)
            lo = [(i * self.STEP - v) // 2 for i, v in zip(k, corner)]  # of the window in the cube
            q = tuple(slice(max(u, 0), min(u + self.SIZE // 2, size // 2)) for u in lo)
            w = tuple(slice(t.start - u, t.stop - u) for t, u in zip(q, lo))
            total[q] += self.g[w]
            if y is not None:
                out[q] += self.g[w] * y[w]
        return F.interpolate((out / total)[None, None], scale_factor=2, mode="trilinear")[0, 0]

    def forget(self, z: int):
        """Frees the windows that end before the slice z."""
        self.kept = {k: v for k, v in self.kept.items() if k[0] * self.STEP + self.SIZE > z}


def read_cube(x: np.ndarray, mark: torch.Tensor, lift: Lift, out=None):
    """Ink (0 to 1) of each voxel of the cube and its weight, given the mark of its sheets. `out(p, n)`: +1 where the normal n leaves the
    scroll at the voxel p."""
    out = out or (lambda p, n: torch.sign(n[:, 1]))
    with torch.no_grad():
        y = lift.one(torch.from_numpy(x.astype(np.float32)), mark, out)
        if not torch.isfinite(y).all():
            raise FloatingPointError("the networks returned a value that is not finite")
        return y.cpu().numpy(), lift.valid.cpu().numpy()


def _https(path: str) -> str:
    return path.replace("s3://vesuvius-challenge-open-data/", "https://vesuvius-challenge-open-data.s3.amazonaws.com/")


def _retry(get, tries: int = 6):
    """get(), tried again with longer pauses: the data bucket answers 503 now and then, and connections drop."""
    import time
    for i in range(tries):
        try:
            return get()
        except FileNotFoundError:
            raise
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def _read(array, where) -> np.ndarray:
    return _retry(lambda: np.asarray(array[where]))


def _open(path: str, level: str = "0"):
    """The array of a zarr, or that level of it when it has several."""
    import zarr
    a = _retry(lambda: zarr.open(_https(path), mode="r"))
    return a if hasattr(a, "shape") else _retry(lambda: a[level])


class Volume:
    """uint8 zarr (v2, one scale), local or remote (https, s3), read by chunks of 128 that are kept while they are needed.

    `inside(k)`, if given, says which chunks touch the scroll: the others are 0 and are not downloaded."""

    def __init__(self, path: str):
        from concurrent.futures import ThreadPoolExecutor
        self.data = _open(path)
        self.shape, self.kept, self.inside, self.pool = self.data.shape, {}, None, ThreadPoolExecutor(24)

    def ask(self, k):
        """Starts to read the chunk k, unless it is already here or on its way."""
        if k not in self.kept:
            self.kept[k] = self.pool.submit(self.chunk, k)
        return self.kept[k]

    def box(self, corner, size: int) -> np.ndarray:
        """The cube of that size that starts at the voxel `corner`, with 0 outside the scan."""
        x = np.zeros((size,) * 3, np.uint8)
        ks = [range(max(v, 0) // 128, (min(v + size, n) - 1) // 128 + 1) for v, n in zip(corner, self.shape)]
        ks = [(a, b, c) for a in ks[0] for b in ks[1] for c in ks[2]]
        for k, t in [(k, self.ask(k)) for k in ks]:
            t = t.result()
            lo = [max(i * 128, v) for i, v in zip(k, corner)]
            hi = [min(i * 128 + 128, v + size) for i, v in zip(k, corner)]
            x[tuple(slice(a - v, b - v) for a, b, v in zip(lo, hi, corner))] = t[tuple(slice(a - i * 128, b - i * 128) for a, b, i in zip(lo, hi, k))]
        return x

    def chunk(self, k) -> np.ndarray:
        out = np.zeros((128,) * 3, np.uint8)
        if self.inside is None or self.inside(k):
            t = _read(self.data, tuple(slice(i * 128, i * 128 + 128) for i in k))
            out[tuple(slice(0, n) for n in t.shape)] = t
        return out


class Predictor:
    """Ink of a volume by chunks of 128, blending the 256 cubes that start every `step` voxels.

    The weight of a cube falls linearly to 0 across its overlap with the next one, the same for every scroll.
    """

    def __init__(self, volume, surface: str, readers, out=None, step: int = 128, exact: bool = False):
        if not torch.cuda.is_available():
            raise SystemExit("crushed_ink needs an NVIDIA GPU and a CUDA build of PyTorch: see the install line of the README")
        self.volume, self.step, self.read, self.partial = volume, step, set(), {}
        self.out = out
        self.sheets = Sheets(load_surface(fetch(surface), exact).cuda().eval(), volume, exact=exact)
        self.lift = Lift([Reader(fetch(r)).cuda().eval() for r in readers], turn=exact)
        self.window = self.weights()

    def weights(self) -> np.ndarray:
        r = np.clip((128 - np.abs(np.arange(256) - 127.5)) / (256 - self.step), 0, 1)
        return (r[:, None, None] * r[:, None] * r).astype(np.float32)

    def cube(self, a):
        """Reads the 256 cube number a and shares the result among the chunks it touches."""
        if a in self.read:
            return
        self.read.add(a)
        o = [i * self.step for i in a]
        ks = [k for k in np.ndindex(3, 3, 3) if all(v // 128 * 128 + 128 * j < v + 256 for v, j in zip(o, k))]
        ks = [tuple(v // 128 + j for v, j in zip(o, k)) for k in ks]
        ks = [k for k in ks if all(0 <= i * 128 < t for i, t in zip(k, self.volume.shape))]
        parts = []  # (chunk, its slice, slice of the cube)
        for k in ks:
            lo, hi = [max(i * 128, v) for i, v in zip(k, o)], [min(i * 128 + 128, v + 256) for i, v in zip(k, o)]
            parts.append((k, tuple(slice(u - i * 128, w - i * 128) for u, w, i in zip(lo, hi, k)),
                          tuple(slice(u - v, w - v) for u, w, v in zip(lo, hi, o))))
        x = self.volume.box(o, 256)
        if (x > 0).mean() < 0.02:
            return
        corner = torch.tensor(o, dtype=torch.float32)
        out = self.out and (lambda p, n: self.out(p + corner.to(p.device), n))
        r, weight = read_cube(x, self.sheets(o), self.lift, out)
        w = self.window * weight
        r = r * w
        for k, q, c in parts:
            m = self.partial.setdefault(k, np.zeros((2, 128, 128, 128), np.float32))
            m[0][q] += r[c]
            m[1][q] += w[c]

    def chunk(self, c) -> np.ndarray:
        """Ink of the chunk c: the reader's answer times 255, never clipped, and 0 only where nothing was read."""
        first = [(k * 128 - 256) // self.step + 1 for k in c]
        last = [(k * 128 + 127) // self.step for k in c]
        for a in np.ndindex(*(v - u + 1 for u, v in zip(first, last))):
            self.cube(tuple(int(u + v) for u, v in zip(first, a)))
        m = self.partial.pop(c, None)
        if m is None:
            return np.zeros((128,) * 3, np.uint8)
        y = np.rint(m[0] / np.maximum(m[1], 1e-6) * 255).clip(1, 255)
        return np.where(m[1] > 1e-4, y, 0).astype(np.uint8)


class Outline:
    """Which way is out of the scroll, from its outline alone.

    Every sheet lies between two edges of the scroll. Walking from a point along the normal of its sheet, the nearer edge is the
    outside, and the text is on the other face. This needs no axis, so it also holds in a flattened scroll, where most sheets do
    not face the axis at all. The outline is the masked scan (0 outside the papyrus) with its holes filled, about 0.3 mm a voxel.
    A flat fragment has no inside, so there the rule can pick the wrong face: `face` "outer" reads the other one.
    """

    def __init__(self, scan: np.ndarray, scale: float, face: str = "inner"):
        from scipy.ndimage import binary_fill_holes
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mask = torch.from_numpy(np.stack([binary_fill_holes(m > 0) for m in scan])).to(self.dev)
        self.scan, self.sign = scan > 0, {"inner": 1.0, "outer": -1.0}[face]
        self.scale, self.reach = scale, torch.arange(float(max(scan.shape)), device=self.dev)[None, :, None]

    def touches(self, k) -> bool:
        """Whether the chunk k of 128 voxels has any papyrus, with one coarse voxel to spare."""
        q = [(int(i * 128 // self.scale) - 1, int((i * 128 + 128) // self.scale) + 2) for i in k]
        return bool(self.scan[tuple(slice(max(a, 0), max(b, 0)) for a, b in q)].any())

    def edge(self, p, n):
        q = (p[:, None] / self.scale + self.reach * n[:, None]).round().long()
        top = torch.tensor(self.mask.shape, device=q.device)
        ok, q = ((q >= 0) & (q < top)).all(-1), q.clamp(min=0).minimum(top - 1)
        return torch.where(ok & self.mask[q[..., 0], q[..., 1], q[..., 2]], self.reach[0, :, 0], -1.0).amax(1)

    def __call__(self, p, n):
        """+1 where the normal n (k, zyx) goes out of the scroll at the voxel p of the scan (k, zyx), -1 where it goes in.

        For the outer face the signs are swapped."""
        p, n = p.to(self.dev), n.to(self.dev)
        return torch.cat([torch.where(self.edge(a, b) <= self.edge(a, -b), self.sign, -self.sign) for a, b in zip(p.split(4096), n.split(4096))])


def outline(volume: str, face: str = "inner") -> Outline:
    """The outline of a scan from a coarse level of its zarr, about 32 times smaller."""
    path = volume.rstrip("/").removesuffix("/0")
    full = _open(path, "0").shape[0]
    a = _open(path, "5")
    scan = _read(a, slice(None))
    if (scan > 0).mean() > 0.9:
        raise ValueError("the scan has no mask (0 outside the papyrus): use its masked version")
    return Outline(scan, full / a.shape[0], face)


def ome_zarr(output: str, shape):
    """OME-Zarr 0.4 with one level, in voxels of the scan; opened as it is if it exists."""
    import zarr
    zarr.open_group(output, mode="a", zarr_format=2).attrs["multiscales"] = [{
        "version": "0.4", "axes": [{"name": k, "type": "space"} for k in "zyx"],
        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]
    return zarr.open_array(f"{output}/0", mode="a", shape=shape, chunks=(128,) * 3, dtype="u1", fill_value=0, zarr_format=2,
                           dimension_separator="/")


def levels(output: str, last: int = 5):
    """Adds the smaller copies of the output, each half the size of the one before, that viewers show when they zoom out.

    A voxel is the mean of the ones that were read among the 2 x 2 x 2 under it, and 0 if there are none."""
    from pathlib import Path

    import zarr
    group = zarr.open_group(output, mode="a", zarr_format=2)
    for k in range(1, last + 1):
        big = group[str(k - 1)]
        shape = tuple(-(-n // 2) for n in big.shape)
        small = zarr.open_array(f"{output}/{k}", mode="w", shape=shape, chunks=(128,) * 3, dtype="u1", fill_value=0, zarr_format=2,
                                dimension_separator="/")
        written = {tuple(int(v) // 2 for v in f.relative_to(f"{output}/{k - 1}").parts)
                   for f in Path(f"{output}/{k - 1}").glob("[0-9]*/[0-9]*/[0-9]*")}
        for c in sorted(written):
            x = np.zeros((256,) * 3, np.float32)
            y = big[tuple(slice(256 * i, 256 * i + 256) for i in c)]
            x[tuple(slice(0, n) for n in y.shape)] = y
            x = x.reshape(128, 2, 128, 2, 128, 2)
            y = np.rint(x.sum((1, 3, 5)) / np.maximum((x > 0).sum((1, 3, 5)), 1)).astype(np.uint8)
            q = tuple(slice(128 * i, min(128 * i + 128, n)) for i, n in zip(c, shape))
            small[q] = y[tuple(slice(0, t.stop - t.start) for t in q)]
    group.attrs["multiscales"] = [{
        "version": "0.4", "axes": [{"name": k, "type": "space"} for k in "zyx"],
        "datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [2.0 ** k] * 3}]}
                     for k in range(last + 1)]}]


def infer(volume: str, output: str, box: list[int], surface: str, readers=READERS, step: int = 128,
          part: str = "0/1", face: str = "inner", tile: int = 12, exact: bool = False):
    """Ink of the box z0 z1 y0 y1 x0 x1 (-1: to the end) in an OME-Zarr with chunks of 128.

    The box is cut in columns of `tile` x `tile` chunks that do not depend on each other: `part` i/n does every n-th one, so
    several GPUs can share a scroll, and finished columns are skipped on restart.
    """
    from pathlib import Path

    vol = Volume(volume)
    out = ome_zarr(output, vol.shape)
    p = Predictor(vol, surface, readers, outline(volume, face), step, exact)
    vol.inside = p.out.touches
    lo = [box[2 * i] // 128 for i in range(3)]
    hi = [((box[2 * i + 1] if 0 < box[2 * i + 1] < vol.shape[i] else vol.shape[i]) - 1) // 128 + 1 for i in range(3)]
    columns = [(y, x) for y in range(lo[1], hi[1], tile) for x in range(lo[2], hi[2], tile)]
    i, n = map(int, part.split("/"))
    marks = [Path(f"{output}.done") / f"{lo[0]}-{hi[0]}-{ty}-{tx}" for ty, tx in columns]
    for number, (ty, tx) in list(enumerate(columns))[i::n]:
        mark = marks[number]
        if mark.exists():
            continue
        p.read, p.partial, p.sheets.kept, vol.kept = set(), {}, {}, {}
        for kz in range(lo[0], hi[0]):
            for k in np.ndindex(5, tile + 4, tile + 4):  # the scan is downloaded while the GPU works on the chunks before
                k = (kz + k[0], ty + k[1] - 2, tx + k[2] - 2)
                if all(0 <= i * 128 < t for i, t in zip(k, vol.shape)) and p.out.touches(k):
                    vol.ask(k)
            for ky in range(ty, min(ty + tile, hi[1])):
                for kx in range(tx, min(tx + tile, hi[2])):
                    y = p.chunk((kz, ky, kx))
                    if y.any():
                        q = tuple(slice(k * 128, min(k * 128 + 128, t)) for k, t in zip((kz, ky, kx), vol.shape))
                        out[q] = y[tuple(slice(0, s.stop - s.start) for s in q)]
            p.partial = {k: v for k, v in p.partial.items() if k[0] > kz}
            vol.kept = {k: v for k, v in vol.kept.items() if k[0] > kz}
            p.sheets.forget(kz * 128 + 128)
        mark.parent.mkdir(exist_ok=True)
        mark.touch()
        print(f"column {number + 1} of {len(columns)} done", flush=True)
    if all(m.exists() for m in marks):  # the last process to finish
        levels(output)


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("volume", help="uint8 zarr at 8 to 9.4 um, local path, https or s3 url")
    a.add_argument("output", help="OME-Zarr to write: ink from 1 to 255, about 45 on blank papyrus, and 0 where nothing was read")
    a.add_argument("--box", type=int, nargs=6, default=[0, -1, 0, -1, 0, -1], metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    a.add_argument("--surface", default=SURFACE)
    a.add_argument("--readers", nargs="+", default=READERS, help="ink readers, their answers are averaged")
    a.add_argument("--step", type=int, default=128, help="voxels between cubes")
    a.add_argument("--part", default="0/1", help="i/n: do every n-th column, one process per GPU")
    a.add_argument("--face", choices=("inner", "outer"), default="inner",
                   help="written face: inner in a closed scroll; in a flat fragment read a small box both ways and keep the one with letters")
    a.add_argument("--exact", action="store_true",
                   help="read each surface twice, also turned by 180 degrees, and mark the sheets at full resolution: slower, for crushed papyrus")
    a = a.parse_args()
    infer(a.volume, a.output, a.box, a.surface, a.readers, a.step, a.part, a.face, exact=a.exact)
