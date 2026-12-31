"""Parallel surfaces: every depth of one cube read on a height field that follows the sheets.

Modified from an MIT-licensed file; its notice is in THIRD_PARTY.md. Changed here: the readers are given already loaded, the normals come
from the mark of the surface network and not from the brightness of the CT, the way out of the scroll comes from its outline instead of
its axis, the surfaces reach 120 voxels from the centre and not 96, each one is read also turned by 180 degrees only if `turn`, and the
eigenvectors come from a closed formula, which needs much less GPU memory.

Inside the cube: (1) sheet normals from the structure tensor of the mark of the surface network; (2) a frame whose w axis is the mean normal pointing
out of the scroll; (3) a stack of height fields, one every `step` voxels, whose slope follows the local normals;
(4) 17 layers of CT around each one, read by the ink readers; (5) the answer goes back to the voxels between neighbouring fields.
"""
import math

import torch
import torch.nn.functional as F


def half_type():
    """bfloat16 where the card has it; float16 on older cards (T4, V100), which only imitate it, slowly and with many times the memory."""
    return torch.bfloat16 if not torch.cuda.is_available() or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def gauss1d(s, dev):
    r = max(1, int(3 * s + 0.5)); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / s) ** 2); return k / k.sum()


def blur(v, s):                                                        # v (N,1,D,H,W)
    k = gauss1d(s, v.device); r = len(k) // 2
    for ax in (2, 3, 4):                                                # line by line: a 3D convolution asks for gigabytes of work space
        t = v.movedim(ax, 4); a = t.shape
        v = F.conv1d(F.pad(t.reshape(-1, 1, a[4]), (r, r), mode="replicate"), k.view(1, 1, -1)).view(a).movedim(4, ax)
    return v


def sheet_normals(x, mark, sig_grad=1.0, sig_int=4.0):
    """x (D,H,W) float and `mark`, the sheets that the surface network sees in it (0 to 1). Returns normals (3,d,h,w) in zyx and
    confidence (d,h,w) on the grid of 4-voxel cells.

    Crushed sheets have little contrast between them, and the brightness of the scan alone points the wrong way: 36 degrees off, in
    the median, in one hand-traced sheet of PHerc0846A, against 11 with the mark."""
    def unit(M):
        return M / (M.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] + 1e-6)
    A = tensor_field(x, sig_grad, sig_int); tr = A.diagonal(dim1=-2, dim2=-1).sum(-1)
    M = unit(tensor_field(mark * 255, sig_grad, sig_int, x))
    n, gap = main_direction(M)
    conf = gap * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)
    return n.permute(3, 0, 1, 2), conf


def main_direction(M):
    """Eigenvector of the largest eigenvalue of symmetric 3 x 3 matrices (..., 3, 3), and how far that eigenvalue is from the second.

    By the closed formula: the solver of PyTorch asks for gigabytes on the GPU."""
    M = M.double(); eye = torch.eye(3, dtype=M.dtype, device=M.device)
    m = M.diagonal(dim1=-2, dim2=-1).mean(-1); D = M - m[..., None, None] * eye
    p = (D.square().sum((-2, -1)) / 6).sqrt().clamp_min(1e-30)
    t = torch.acos((torch.linalg.det(D / p[..., None, None]) / 2).clamp(-1, 1)) / 3
    first, last = 2 * torch.cos(t), 2 * torch.cos(t + 2 * math.pi / 3)      # they add up to 0 with the second
    R = D / p[..., None, None] - first[..., None, None] * eye             # its rows are at right angles to the eigenvector
    c = torch.stack([torch.linalg.cross(R[..., i, :], R[..., j, :]) for i, j in ((0, 1), (0, 2), (1, 2))], -2)
    size = c.square().sum(-1); best = size.argmax(-1)
    v = c.gather(-2, best[..., None, None].expand(*best.shape, 1, 3))[..., 0, :]
    flat = size.amax(-1) < 1e-20                                          # no direction stands out
    v = torch.where(flat[..., None], eye[0], v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30))
    return v.float(), (p * (2 * first + last)).float()


def tensor_field(x, sig_grad, sig_int, ref=None):
    ref = x if ref is None else ref
    v = F.avg_pool3d(blur(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)                           # gradients at the masked border are not sheets
    g = []
    for ax in (2, 3, 4):
        pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate"); n = p.shape[ax]
        g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    J = [F.avg_pool3d(g[a] * g[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    J = [blur(j, sig_int / 4)[0, 0] for j in J]
    return torch.stack([torch.stack([J[0], J[3], J[4]], -1), torch.stack([J[3], J[1], J[5]], -1), torch.stack([J[4], J[5], J[2]], -1)], -2)


def fast_mad(x, valid, nb=2048):
    """Clip to percentiles 1 and 99, median and median deviation of the valid voxels of each tile, from one histogram (bins of 1/8 grey level)"""
    N = x.shape[0]; bw = 256 / nb; dev = x.device; idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
    h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).double(); n = h.sum(1, keepdim=True); c = h.cumsum(1)

    def qt(f):
        t = f * n; i = torch.searchsorted(c, t).clamp(max=nb - 1); p = c.gather(1, i) - h.gather(1, i); return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw
    lo, hi, med = qt(.01), qt(.99), qt(.5); d = (((torch.arange(nb, device=dev) + .5) * bw)[None] - med).abs(); o = d.argsort(1)
    i = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=nb - 1); mad = 1.4826 * d.gather(1, o).gather(1, i)
    lo, hi, med, mad = (t.float().view(N, 1, 1, 1) for t in (lo, hi, med, mad))
    y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x)); return y * (n.view(N, 1, 1, 1) >= 2000)


class Lift:
    """Settings of the original file, chosen on PHerc0841 and PHerc1447. `nets`: readers, their answers are averaged."""

    def __init__(self, nets, device="cuda", step=4, tile=256, grid=8, layers=17, batch=4, smooth=4.0, iters=8, lam=0.05, anch=0.03,
                 smax=120, cg=30, turn=False):
        self.nets, self.dev, self.valid = nets, torch.device(device), None
        self.__dict__.update(step=step, tile=tile, grid=grid, layers=layers, batch=batch, smooth=smooth, iters=iters, lam=lam,
                             anch=anch, smax=smax, cg=cg, turn=turn)

    def frame(self, n, conf, out, centre):
        T = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf)
        w = torch.linalg.eigh(T.double().cpu())[1][:, 2].float().to(self.dev)
        w = w * out(centre[None], w[None])[0].to(self.dev)
        z = torch.tensor([1.0, 0, 0], device=self.dev); v = -(z - (z @ w) * w); v = v / v.norm()      # image rows run down = -z
        # seen from the umbilicus along w: right = w x up (up = -v) for right-handed xyz; zyx components flip the sign of a cross product
        u = -torch.linalg.cross(w, -v)
        return u / u.norm(), v, w

    @torch.no_grad()
    def heights(self, n, conf, u, v, w, size):
        """height fields on a (v,u) grid of pitch `grid`; returns h (S,G,G) and the local normals' tilt at them."""
        G = self.tile // self.grid; a = (torch.arange(G, device=self.dev) + 0.5) * self.grid - self.tile / 2
        R = 0.5 * size * math.sqrt(3); s = torch.arange(-R, R, self.step, device=self.dev)
        half = size / 2 - 0.5
        ext = half * w.abs().sum(); s = s[(s >= -ext) & (s <= ext) & (s.abs() <= self.smax)]; S = len(s)
        nw = torch.einsum("azyx,a->zyx", n, w); sg = torch.where(nw < 0, -1.0, 1.0); nw = (nw * sg).clamp_min(0.25)
        slope = torch.stack([-torch.einsum("azyx,a->zyx", n, u) * sg / nw, -torch.einsum("azyx,a->zyx", n, v) * sg / nw, torch.ones_like(nw)])
        fld = torch.cat([slope * conf, ])[None]                         # confidence-weighted slopes, weight in channel 2
        fld = blur(fld.transpose(0, 1), self.smooth / 4).transpose(0, 1)
        V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v                       # (G,G,3)

        def at(h):                                                      # (3,S,G,G) slope_u, slope_v, weight at the surfaces
            P = base[None] + h[..., None] * w; q = P / (size / 2)
            f = F.grid_sample(fld, q.flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            return f[0] / f[2].clamp_min(1e-4), f[1] / f[2].clamp_min(1e-4), f[2]
        h = s[:, None, None].expand(S, G, G).clone(); r2 = (U ** 2 + V ** 2); anchor = self.anch * torch.exp(-r2 / (2 * (2 * self.grid) ** 2))   # weak: it only fixes the free constant
        for it in range(self.iters):
            gu, gv, cw = at(h); cw = cw + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1]); wv = 0.5 * (cw[:, 1:] + cw[:, :-1])
            bu = 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * self.grid; bv = 0.5 * (gv[:, 1:] + gv[:, :-1]) * self.grid

            def A(t):
                o = anchor * t
                du = wu * (t[:, :, 1:] - t[:, :, :-1]); o[:, :, :-1] -= du; o[:, :, 1:] += du
                dv = wv * (t[:, 1:] - t[:, :-1]); o[:, :-1] -= dv; o[:, 1:] += dv
                # thin-plate term: keeps flat where the normals are missing
                for d in (1, 2):
                    k = self.lam * (t.narrow(d, 2, G - 2) - 2 * t.narrow(d, 1, G - 2) + t.narrow(d, 0, G - 2))
                    o.narrow(d, 0, G - 2).add_(k); o.narrow(d, 1, G - 2).sub_(k, alpha=2); o.narrow(d, 2, G - 2).add_(k)
                return o
            b = anchor * s[:, None, None]; tu, tv = wu * bu, wv * bv
            b = b - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x = h.clone(); r = b - A(x); p = r.clone(); rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(self.cg):
                Ap = A(p); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap
                rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
            h = 0.3 * h + 0.7 * x if it < self.iters - 1 else x
        h = torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=self.dev)[:, None, None]      # surfaces may touch, never cross
        return s, h

    @torch.no_grad()
    def one(self, crop, mark, out):
        """Ink of the cube, given the mark of its sheets (0 to 1). `out(p, n)`: +1 where the normal n leaves the scroll at the voxel p of the cube, -1 where it goes in."""
        x = torch.as_tensor(crop, device=self.dev).float(); size = x.shape[0]; half = size / 2 - 0.5; T = self.tile
        n, conf = sheet_normals(x, mark); u, v, w = self.frame(n, conf, out, torch.full((3,), half, device=self.dev)); s, h = self.heights(n, conf, u, v, w, size); S = len(s)
        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]                        # (S,T,T)
        a = torch.arange(T, device=self.dev) + 0.5 - T / 2; V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]; gv = torch.gradient(H, dim=1)[0]; nl = torch.sqrt(1 + gu ** 2 + gv ** 2)
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]                               # unit normals (S,T,T,3)
        ks = torch.arange(self.layers, device=self.dev) - self.layers // 2; ks = -ks                                    # from the verso to the recto
        P = torch.zeros((S, T, T), device=self.dev); G = torch.zeros_like(P); occ = torch.zeros(S, device=self.dev); vol = x[None, None]
        for i in range(0, S, self.batch):
            c = base[None] + H[i:i + self.batch][..., None] * w; B = c.shape[0]
            q = c[:, None] + ks.view(1, -1, 1, 1, 1) * N[i:i + self.batch][:, None]                                      # (B,K,T,T,3)
            ins = (q.abs() <= half).all(-1)
            lay = F.grid_sample(vol, (q / (size / 2)).flip(-1).view(1, B * self.layers, T, T, 3), mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            lay = lay.view(B, self.layers, T, T); ok = ins & (lay > 0); occ[i:i + B] = ok.float().mean((1, 2, 3))
            if not (occ[i:i + B] > 0.02).any():
                continue
            inp = fast_mad(lay, ok)[:, None]; p = 0
            with torch.autocast(self.dev.type, dtype=half_type(), enabled=self.dev.type == "cuda"):
                for net in self.nets:
                    p = p + torch.sigmoid(net(inp).float()).reshape(B, T, T)
                    if self.turn:
                        p = p + torch.sigmoid(net(inp.flip((3, 4))).float()).reshape(B, T, T).flip((1, 2))
            G[i:i + B] = (ok.float().mean(1) > 0.5).float(); P[i:i + B] = p / (len(self.nets) * (1 + self.turn)) * G[i:i + B]
        # back to voxels: per (v,u) column, linear interpolation between neighbouring height fields
        wi = torch.arange(int(math.floor(float(s[0]))) - 2, int(math.ceil(float(s[-1]))) + 3, device=self.dev).float()
        Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous(); Pc = P.permute(1, 2, 0).reshape(-1, S)
        W = wi[None].expand(Hc.shape[0], -1).contiguous(); j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j); t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1)
        mixw = lambda A: A.gather(1, j - 1) * (1 - t) + A.gather(1, j) * t
        inr = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float()            # answers exist only between the first and the last surface
        Rv = torch.stack([mixw(Pc) * inr, mixw(G.permute(1, 2, 0).reshape(-1, S)) * inr])
        Rv = Rv.reshape(-1, T * T, len(wi)).transpose(1, 2).reshape(1, -1, len(wi), T, T)
        g = torch.arange(size, device=self.dev) - half; Z, Y, X = torch.meshgrid(g, g, g, indexing="ij"); Q = torch.stack([Z, Y, X], -1)
        cu, cv, cw = Q @ u, Q @ v, Q @ w
        co = torch.stack([cu / (T / 2), cv / (T / 2), 2 * (cw - wi[0] + 0.5) / len(wi) - 1], -1)[None]
        out = F.grid_sample(Rv, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        self.valid = out[1]
        return out[0] * (x > 0)                                         # blend: sum(window * answer) / sum(window * valid)
