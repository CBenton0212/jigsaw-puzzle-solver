"""Shared geometry, colour and layout code for the jigsaw solver.

Units: every puzzle is rescaled so that a typical piece has sqrt(area) = 82 units,
so the thresholds below hold for any photo size.
A layout is a dict {(piece_id, flipped): (u, t)}: a contour point z goes to z*u + t,
with u a unit complex number (rotation). flipped=1 uses the mirror image of the piece
as photographed, i.e. the piece turned over.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import math
import pickle
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

cv2.setNumThreads(1)
UNIT, STEP = 82.0, 2.0
NEAR = 3.6          # two outlines closer than this are touching
font = ImageFont.load_default


def load_image(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def xy(z):
    return np.c_[z.real, z.imag]


def even(z, step, smooth):
    s = np.r_[0, np.cumsum(abs(np.diff(np.r_[z, z[0]])))]
    n = max(int(round(s[-1] / step)), 8)
    q, zz = np.arange(n) * s[-1] / n, np.r_[z, z[0]]
    z = np.interp(q, s, zz.real) + 1j * np.interp(q, s, zz.imag)
    return ndi.gaussian_filter1d(z.real, smooth, mode="wrap") + 1j * ndi.gaussian_filter1d(z.imag, smooth, mode="wrap")


def resample(z, step=STEP, smooth=0.6):
    """Evenly spaced closed curve, oriented so the inside is at +1j * tangent.
    Two passes: a traced outline is a staircase, whose raw length depends on its angle."""
    z = even(even(z, step / 4, 3.0), step, smooth)
    return z if signed_area(z) > 0 else z[::-1]


def signed_area(z):
    return float(np.sum(z.real * np.roll(z.imag, -1) - np.roll(z.real, -1) * z.imag)) / 2


def outward(z):
    t = np.roll(z, -3) - np.roll(z, 3)
    return -1j * t / (abs(t) + 1e-9)


def windows(a, L):
    return a[(np.arange(len(a))[:, None] + np.arange(L)) % len(a)]


def outer_edge(z, min_len=60.0, tol=0.75, min_radius=200.0):
    """Mask of contour points on a long straight or gently curved run: the puzzle's outer border."""
    L = 23
    if len(z) < L + 4:
        return np.zeros(len(z), bool)
    w = windows(z, L)
    ch = w[:, -1] - w[:, 0]
    q = (w - w.mean(1, keepdims=True)) * np.exp(-1j * np.angle(ch))[:, None]
    x, y = q.real, q.imag
    A = np.stack([x * x, x, np.ones_like(x)], 2)
    AtA = np.einsum("nki,nkj->nij", A, A) + np.eye(3) * 1e-6
    co = np.linalg.solve(AtA, np.einsum("nki,nk->ni", A, y)[..., None])[..., 0]
    res = abs(np.einsum("nki,ni->nk", A, co) - y).max(1)
    ok = (res < tol * 1.6) & (abs(2 * co[:, 0]) < 1 / min_radius) & (abs(ch) > (L - 1) * STEP * 0.96)
    m = np.zeros(len(z), bool)
    for i in np.nonzero(ok)[0]:
        m[(i + np.arange(L)) % len(z)] = True
    if m.all() or not m.any():
        return np.zeros(len(z), bool)
    s = int(np.nonzero(~m)[0][0])
    r = np.roll(m, -s)
    lab, n = ndi.label(r)
    for j in range(1, n + 1):
        if (lab == j).sum() * STEP < min_len:
            r[lab == j] = False
    return np.roll(r, s)


# Weights learned by logistic regression from about 40,000 candidate joins with known answers
# (one real 82-piece wooden puzzle and four synthetic ones). Shape and colour count most.
WEIGHTS = np.array([-3.5, 1.9, -3.6, 1.7, 0.7, 0.6])


def seam_features(fit, L, cc, nc, sd, bend, noise=0.95):
    """noise: how loosely good joins fit in this photo (measured by calibrate). In a blurry photo
    shape says less, so it is scaled down and colour decides more."""
    return [fit * 0.95 / max(noise, 0.95), min(L, 170) / 40, cc / (1 + sd / 15) / 5, nc, min(bend, 10) / 5, 1.0]


class Puzzle:
    """Pieces cut from one photo. Built by segment.py, stored in WORK/pieces.pkl."""

    def __init__(self, work):
        self.work = work
        with open(os.path.join(work, "pieces.pkl"), "rb") as fh:
            self.d = pickle.load(fh)
        self.im = load_image(self.d["photo"])
        self.ids = sorted(self.d["contours"])
        self.sides = (0, 1) if self.d.get("sides", 2) == 2 else (0,)
        self.build()

    def save(self):
        with open(os.path.join(self.work, "pieces.pkl"), "wb") as fh:
            pickle.dump(self.d, fh)

    # photo pixels <-> flat puzzle units (scale, then perspective, then small stretch)
    def flat(self, z, p=None):
        kx, ky, a, b = self.d["persp"] if p is None else p
        X = (z - self.d["centre"]) / self.d["px_per_unit"]
        X = X / (1 + kx * X.real + ky * X.imag)
        return X.real * (1 + a) + X.imag * b + 1j * (X.imag * (1 - a) + X.real * b)

    def photo(self, Z):
        kx, ky, a, b = self.d["persp"]
        D = 1 - a * a - b * b
        x, y = ((1 - a) * Z.real - b * Z.imag) / D, ((1 + a) * Z.imag - b * Z.real) / D
        X = (x + 1j * y) / (1 - kx * x - ky * y)
        return X * self.d["px_per_unit"] + self.d["centre"]

    def build(self):
        self.Z, self.C, self.N, self.E, self.area = {}, {}, {}, {}, {}
        g = cv2.GaussianBlur(self.im, (0, 0), max(0.6, 1.2 / 82 * UNIT * self.d["px_per_unit"])).astype("float32")
        for i in self.ids:
            z = resample(self.flat(self.d["contours"][i]))
            z = resample(z - self.d["inset"] * outward(z))
            n = outward(z)
            smp = [self.photo(z - d * n) for d in (3.0, 4.5, 6.0)]
            col = np.mean([np.stack([ndi.map_coordinates(g[..., c], [p.imag, p.real], order=1, mode="nearest")
                                     for c in range(3)], 1) for p in smp], 0) * self.d["gain"][i]
            lab = cv2.cvtColor((np.clip(col, 0, 255) / 255).astype("float32")[None], cv2.COLOR_RGB2LAB)[0]
            c = ndi.gaussian_filter1d(lab * np.float32([0.6, 1, 1]), 1.0, axis=0, mode="wrap")
            e = outer_edge(z, 40.0, 1.5, 120.0) if i in self.d.get("rim", ()) else outer_edge(z)
            if i in self.d.get("not_rim", ()):
                e[:] = False
            if self.d["shape"] == "circle":
                e = self._round_edge(z, e)
            self.area[i] = signed_area(z)
            self.Z[i, 0], self.C[i, 0], self.E[i, 0] = z, c, e
            self.Z[i, 1], self.C[i, 1], self.E[i, 1] = z.conj()[::-1], c[::-1], e[::-1]
        for k in self.Z:
            self.N[k] = outward(self.Z[k])
        self.R = math.sqrt(sum(self.area.values()) / math.pi)
        if self.d["shape"] == "circle":
            for i in self.ids:
                if self.E[i, 0].any():
                    e = self._trim_edge(i)
                    self.E[i, 0], self.E[i, 1] = e, e[::-1]
        self.rim = [i for i in self.ids if self.E[i, 0].any()]
        self.RC = {}
        if self.d["shape"] == "circle":
            for i in self.rim:
                c = self._rim_centre(i)
                self.RC[i, 0], self.RC[i, 1] = c, c.conjugate()

    def _round_edge(self, z, e):
        """On a round puzzle a border piece has one border run, bulging outward."""
        if not e.any() or e.all():
            return e
        st = int(np.nonzero(~e)[0][0])
        lab, n = ndi.label(np.roll(e, -st))
        best = np.zeros(len(z), bool)
        for j in range(1, n + 1):
            m = np.roll(lab == j, st)
            q = (z[m] - z[m].mean()) * np.exp(-1j * np.angle(outward(z)[m].mean()))
            bulge = -np.polyfit(q.imag, q.real, 2)[0] * 2 * 82 * 4   # about 1 for a 50-80 piece puzzle
            if m.sum() > best.sum() and bulge > -0.15:
                best = m
        return best

    def _trim_edge(self, i):
        """On a pointed piece the border run can turn the corner onto an inside edge, which then
        repels the true neighbour. Keep only the stretch that lies on the puzzle's own circle."""
        z, n, e = self.Z[i, 0], self.N[i, 0], self.E[i, 0]
        best = np.zeros(len(z), bool)
        st = int(np.nonzero(~e)[0][0]) if not e.all() else 0
        run = (np.nonzero(np.roll(e, -st))[0] + st) % len(z)
        for a in range(0, max(1, len(run) - 14), 4):       # try circles through different stretches
            p = run[a:a + 22]
            c = z[p].mean() - self.R * n[p].mean() / abs(n[p].mean())
            for _ in range(3):
                r = z - c
                ok = e & (abs(abs(r) - self.R) < 3.0) & ((n * r.conj()).real > 0.94 * abs(r))
                if ok.sum() < 12:
                    break
                c = least_squares(lambda q: abs(z[ok] - q[0] - 1j * q[1]) - self.R, [c.real, c.imag], loss="soft_l1").x @ [1, 1j]
            lab, m = ndi.label(np.roll(ok, -st))
            if m:
                big = np.roll(lab == 1 + np.argmax(np.bincount(lab)[1:]), st)
                if big.sum() > best.sum():
                    best = big
        return best if best.sum() * STEP >= 48 or i in self.d.get("rim", ()) else np.zeros(len(z), bool)

    def _rim_centre(self, i):
        z, n, e = self.Z[i, 0], self.N[i, 0], self.E[i, 0]
        c = z[e].mean() - self.R * n[e].mean() / abs(n[e].mean())
        s = least_squares(lambda q: abs(z[e] - q[0] - 1j * q[1]) - self.R, [c.real, c.imag], loss="soft_l1")
        return s.x[0] + 1j * s.x[1]

    # ---------- placed pieces and seams ----------
    def at(self, k, T):
        u, t = T[k]
        return self.Z[k] * u + t

    def overlap(self, za, zb, half=140):
        o = zb.mean() - half * (1 + 1j)
        return int((fill(za, o, 2 * half) & fill(zb, o, 2 * half)).sum())

    def seam(self, a, za, b, zb):
        """Compare two placed outlines where they touch.
        Returns (log-odds that this is a true join, contact length) or None."""
        d, ix = cKDTree(xy(za)).query(xy(zb), distance_upper_bound=4.4)
        g = np.isfinite(d)
        if g.sum() < 13:
            return None
        p, q = za[ix[g]], zb[g]
        h = ((q - q.mean()).conj() * (p - p.mean())).sum()
        fit = float(np.sqrt((abs((p - p.mean()) - (q - q.mean()) * h / abs(h)) ** 2).mean()))
        x, y = self.C[a][ix[g]], self.C[b][g]
        cc = float(np.sqrt(((x - y) ** 2).sum(1)).mean())
        x, y = x - x.mean(0), y - y.mean(0)
        vx, vy = (x ** 2).sum(), (y ** 2).sum()
        nc, sd = float((x * y).sum() / np.sqrt(vx * vy + 1)), float(np.sqrt(np.sqrt(vx * vy) / g.sum()))
        w = xy(p - p.mean())
        bend = float(np.linalg.eigvalsh(w.T @ w / len(w))[0] ** 0.5)
        L = int(g.sum() * 2)
        f = seam_features(fit, L, cc, nc, sd, bend, self.d.get("noise", 0.95))
        return float(np.dot(WEIGHTS, f)), L, fit

    def seams(self, A, B):
        """All seams between two placed groups, with total overlap."""
        out, ov = [], 0
        zb = {b: self.at(b, B) for b in B}
        for a in A:
            za = self.at(a, A)
            for b in B:
                if abs(za.mean() - zb[b].mean()) > 260:
                    continue
                o = self.overlap(za, zb[b])
                ov += o
                s = self.seam(a, za, b, zb[b])
                if s:
                    out.append((a, b, s[0], s[1], o))
        return out, ov

    def border_clashes(self, T, new):
        """Border rules broken by putting pieces `new` into T, as [(piece, other piece or None)].
        Border pieces must share one circle (or one set of square directions), and nothing may
        sit on the outside of a border edge."""
        rk = [k for k in T if self.E[k].any()]
        out = []
        if rk and self.d["shape"] == "circle":
            c = np.array([self.RC[k] * T[k][0] + T[k][1] for k in rk])
            m = min(c, key=lambda v: np.median(abs(c - v))) if len(c) > 2 else c.mean()
            near = abs(c - m) < 25 + 0.03 * self.R
            m = c[near].mean() if near.any() else m
            tol = np.array([10 + 1000 / (self.E[k].sum() * STEP) for k in rk]) * (1 + len(c) * 0.08)
            if len(c) > 1:
                out += [(k, None) for k, v, t in zip(rk, c, tol) if abs(v - m) > t]
            out += [(k, None) for k in T if k not in rk and abs(self.at(k, T) - m).max() > self.R + 14 + len(c)]
        elif len(rk) > 1:
            a = np.array([((self.N[k][self.E[k]] * T[k][0]) ** 4).mean() for k in rk])
            m = np.median(a.real) + 1j * np.median(a.imag)
            tol = [6.0 + 130.0 / (self.E[k].sum() * STEP) for k in rk]
            turn = np.degrees(np.angle(a / m)) / 4
            out += [(k, None) for k, v, t in zip(rk, turn, tol) if abs(v) > t]
            # a straight border is a wall: no piece may lie beyond it, however far along
            base = np.exp(1j * np.angle(m) / 4)
            mid = {k: self.at(k, T).mean() for k in T}
            for k in rk:
                e = self.E[k]
                z, side = self.at(k, T)[e], np.round(np.angle(self.N[k][e] * T[k][0] / base) / (math.pi / 2)) % 4
                for q in range(4):
                    if (side == q).sum() * STEP < 40:
                        continue
                    n, o = base * 1j ** q, z[side == q].mean()
                    for j in (new if k not in new else [i for i in T if i not in new]):
                        v = (mid[j] - o) * n.conjugate()
                        if v.real > 12 + 0.09 * abs(v.imag):
                            out.append((k, j))
        for k in rk:
            z, e = self.at(k, T), self.E[k]
            p = xy((z + self.N[k] * T[k][0] * 9)[e][4:-4])
            others = new if k not in new else [j for j in T if j not in new]
            for j in others:
                if j == k or abs(self.at(j, T).mean() - z.mean()) > 260:
                    continue
                c = np.float32(xy(self.at(j, T))).reshape(-1, 1, 2)
                if sum(cv2.pointPolygonTest(c, (float(x), float(y)), False) > 0 for x, y in p[::3]) > 3:
                    out.append((k, j))
        return out

    def border_ok(self, T, new):
        return not self.border_clashes(T, new)

    def judge(self, A, B, border=True):
        """How believable it is that group B belongs where it now lies next to group A.
        Lower is better: minus the summed log-odds of all seams, plus a charge for overlap and
        for slivers left open. A piece that closes a corner between several neighbours gains
        from each of them, so it beats a lucky match on one side."""
        sm, ov = self.seams(A, B)
        if not sm or any(q[4] > 3.2 * q[3] + 160 for q in sm):
            return None
        PA = np.concatenate([self.at(a, A) for a in A])
        PB = np.concatenate([self.at(b, B) for b in B])
        d, _ = cKDTree(xy(PA)).query(xy(PB))
        con, gap = int((d < NEAR).sum() * 2), int(((d >= NEAR) & (d < 9)).sum() * 2)
        if con < 40 or (border and not self.border_ok({**A, **B}, list(B))):
            return None
        # The best seam counts in full. A further seam that also fits is unlikely to be luck, so it
        # adds support according to how good it looks for its length; a poor one subtracts.
        s = sorted(((q[2], q[3]) for q in sm), reverse=True)
        score = s[0][0] + sum(np.clip(v - 1.9 * min(L, 170) / 40 + 9.0, -4, 4) * min(1, L / 70) for v, L in s[1:])
        return -score + max(0, ov - 1.6 * con) / 60 + max(0, gap - 0.12 * con) / 30, con, gap, ov, sm

    # ---------- alignment ----------
    def facing(self, T, lim):
        """Pairs of facing outline points between neighbouring placed pieces."""
        ks = list(T)
        P = {k: self.at(k, T) for k in ks}
        M = {k: self.N[k] * T[k][0] for k in ks}
        w = lim * 0.8
        tr = {k: cKDTree(np.c_[xy(P[k]), xy(-M[k]) * w]) for k in ks}
        out = []
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                if abs(P[a].mean() - P[b].mean()) > 260:
                    continue
                _, ix = tr[a].query(np.c_[xy(P[b]), xy(M[b]) * w])
                g = np.nonzero((abs(P[b] - P[a][ix]) < lim) & ((M[b] * M[a][ix].conj()).real < -0.55)
                               & ~self.E[b] & ~self.E[a][ix])[0]
                if len(g) >= 9:
                    out.append((a, b, ix[g[::2]], g[::2]))
        return out

    def settle(self, T, lims=(9.0, 7.0, 6.0)):
        """Move all placed pieces together to close gaps and undo overlaps."""
        if len(T) < 2:
            return dict(T)
        T, ks = dict(T), list(T)
        ix = {k: i for i, k in enumerate(ks)}
        mu = {k: self.Z[k].mean() for k in ks}
        rk = [k for k in ks if k in self.RC]
        for lim in lims:
            F = self.facing(T, lim)
            if not F:
                return T
            n = sum(len(f[2]) for f in F)
            arc = {k: np.nonzero(self.E[k])[0][::2] for k in rk}
            m = 2 * n + sum(map(len, arc.values()))
            x0 = np.zeros(3 * len(ks) + 3)
            for k in ks:
                p = mu[k] * T[k][0] + T[k][1]
                x0[3 * ix[k]:3 * ix[k] + 3] = np.angle(T[k][0]), p.real / 100, p.imag / 100
            c = np.mean([self.RC[k] * T[k][0] + T[k][1] for k in rk]) if rk else 0j
            x0[-3:] = c.real / 100, c.imag / 100, self.R / 100
            J, r = lil_matrix((m, len(x0)), dtype=int), 0
            for a, b, i, _ in F:
                for k in (a, b):
                    J[r:r + 2 * len(i), 3 * ix[k]:3 * ix[k] + 3] = 1
                r += 2 * len(i)
            for k in rk:
                J[r:r + len(arc[k]), 3 * ix[k]:3 * ix[k] + 3] = 1
                J[r:r + len(arc[k]), -3:] = 1
                r += len(arc[k])

            def pos(x, k, z):
                a, p, q = x[3 * ix[k]:3 * ix[k] + 3]
                return (z - mu[k]) * np.exp(1j * a) + (p + 1j * q) * 100

            def res(x):
                o = []
                for a, b, i, j in F:
                    d = pos(x, a, self.Z[a][i]) - pos(x, b, self.Z[b][j])
                    o += [d.real, d.imag]
                cc = (x[-3] + 1j * x[-2]) * 100
                for k in rk:
                    o.append(abs(pos(x, k, self.Z[k][arc[k]]) - cc) - x[-1] * 100)
                return np.concatenate(o)

            x = least_squares(res, x0, jac_sparsity=J, loss="soft_l1", f_scale=2.0, max_nfev=30).x
            for k in ks:
                a, p, q = x[3 * ix[k]:3 * ix[k] + 3]
                u = np.exp(1j * a)
                T[k] = (u, (p + 1j * q) * 100 - mu[k] * u)
        return T

    # ---------- whole-layout checks ----------
    def centre(self, T):
        rk = [k for k in T if k in self.RC]
        if rk:
            c = np.array([self.RC[k] * T[k][0] + T[k][1] for k in rk])
            return np.median(c.real) + 1j * np.median(c.imag)
        P = np.concatenate([self.at(k, T) for k in T])
        return (P.real.min() + P.real.max()) / 2 + 0.5j * (P.imag.min() + P.imag.max())

    def raster(self, T, pad=40):
        P = np.concatenate([self.at(k, T) for k in T])
        c = self.centre(T)
        S = int(2 * abs(np.r_[P.real - c.real, P.imag - c.imag]).max()) + 2 * pad
        o = c - S / 2 * (1 + 1j)
        m = np.zeros((S, S), "uint8")
        for k in T:
            m |= fill(self.at(k, T), o, S)
        return m, o

    def holes(self, T, min_area=700):
        """Uncovered areas inside the puzzle: [(area, centre, mask, origin)]."""
        m, o = self.raster(T)
        S = len(m)
        if any(k in self.RC for k in T):
            c = self.centre(T) - o
            yy, xx = np.mgrid[:S, :S]
            inside = np.hypot(xx - c.real, yy - c.imag) < self.R - 3
        else:
            inside = ndi.binary_fill_holes(m > 0)
        free = ndi.binary_opening(inside & (m == 0), iterations=3)
        lab, n = ndi.label(free)
        out = []
        for i in range(1, n + 1):
            q = lab == i
            if q.sum() >= min_area:
                y, x = np.nonzero(q)
                out.append((int(q.sum()), o + x.mean() + 1j * y.mean(), q, o))
        return sorted(out, key=lambda h: -h[0])

    def piece_scores(self, T):
        """How believable each placed piece is given all the others, worst first:
        (score, piece, share of its outline touching, overlap, seams). Below 0 is good."""
        out = []
        for k in T:
            rest = {j: v for j, v in T.items() if j != k}
            sm, ov = self.seams(rest, {k: T[k]})
            v = self.judge(rest, {k: T[k]}, border=False)
            free = max(int((~self.E[k]).sum() * 2), 1)
            out.append((v[0] if v else 9.0, k, sum(q[3] for q in sm) / free, ov, sm))
        return sorted(out, key=lambda x: -x[0])

    # ---------- drawing ----------
    def draw(self, T, size, labels=0, bg=255, margin=10, window=None):
        P = np.concatenate([self.at(k, T) for k in T])
        lo, hi = P.real.min() + 1j * P.imag.min(), P.real.max() + 1j * P.imag.max()
        if window:
            lo, hi = window[0] - window[1] * (1 + 1j), window[0] + window[1] * (1 + 1j)
        c, s = (lo + hi) / 2, (size - 2 * margin) / max((hi - lo).real, (hi - lo).imag)
        out = np.full((size, size, 3), bg, "float32")
        scr = lambda z: (z - c) * s + size / 2 * (1 + 1j)
        for k in T:
            u, t = T[k]
            q = scr(self.at(k, T))
            x0, y0 = max(int(q.real.min()) - 1, 0), max(int(q.imag.min()) - 1, 0)
            x1, y1 = min(int(q.real.max()) + 2, size), min(int(q.imag.max()) + 2, size)
            if x1 <= x0 or y1 <= y0:
                continue
            a = np.zeros((y1 - y0, x1 - x0), "uint8")
            cv2.fillPoly(a, [np.round((xy(q) - [x0, y0]) * 16).astype("int32")], 255, cv2.LINE_AA, 4)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype("float32")
            w = ((xx + 1j * yy) - size / 2 * (1 + 1j)) / s + c
            w = (w - t) / u
            p = self.photo(w.conj() if k[1] else w)
            tex = cv2.remap(self.im, p.real.astype("float32"), p.imag.astype("float32"), cv2.INTER_CUBIC)
            al = a[..., None] / 255.0
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - al) + al * np.clip(tex * self.d["gain"][k[0]], 0, 255)
        img = Image.fromarray(out.clip(0, 255).astype("uint8"))
        if labels:
            d = ImageDraw.Draw(img)
            for k in T:
                p = scr(self.inner_point(k, T))
                d.text((p.real, p.imag), f"{k[0]}" + ("'" if k[1] else ""), fill="white", stroke_width=2,
                       stroke_fill="black", font=font(labels), anchor="mm")
        self.to_screen = scr
        return img

    def inner_point(self, k, T):
        """A point well inside the piece, for its label."""
        z = self.at(k, T)
        o = z.mean() - 160 * (1 + 1j)
        dt = cv2.distanceTransform(fill(z, o, 320), cv2.DIST_L2, 5)
        yy, xx = np.mgrid[:320, :320]
        y, x = np.unravel_index((dt - 0.12 * np.hypot(xx - 160, yy - 160)).argmax(), dt.shape)
        return o + x + 1j * y


def fill(z, o, S):
    m = np.zeros((S, S), "uint8")
    cv2.fillPoly(m, [np.round(xy(z - o) * 16).astype("int32")], 1, cv2.LINE_8, 4)
    return m


def flip_group(T):
    """The same group seen from the other side."""
    return {(i, 1 - p): (u.conjugate(), t.conjugate()) for (i, p), (u, t) in T.items()}


def move_group(T, u, t):
    return {k: (v[0] * u, v[1] * u + t) for k, v in T.items()}


def fit_to(za, zb, it=6, lim=5.0):
    """Rigid move (u, t) that brings outline zb onto the parts of za it already nearly touches."""
    tr, u, t = cKDTree(xy(za)), 1 + 0j, 0j
    for _ in range(it):
        q = zb * u + t
        d, ix = tr.query(xy(q), distance_upper_bound=lim)
        g = np.isfinite(d)
        if g.sum() < 12:
            break
        p, s = za[ix[g]], zb[g]
        h = ((s - s.mean()).conj() * (p - p.mean())).sum()
        u = h / abs(h)
        t = p.mean() - s.mean() * u
    return u, t


def load_layout(work, name="layout.pkl"):
    p = os.path.join(work, name)
    if not os.path.exists(p):
        return []
    with open(p, "rb") as fh:
        return pickle.load(fh)


def save_layout(work, groups, name="layout.pkl"):
    """groups: list of layouts, biggest first; the first one is the main assembly."""
    groups = sorted(groups, key=len, reverse=True)
    with open(os.path.join(work, name), "wb") as fh:
        pickle.dump(groups, fh)
    return groups
