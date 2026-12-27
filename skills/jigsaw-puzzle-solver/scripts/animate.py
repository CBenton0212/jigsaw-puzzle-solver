#!/usr/bin/env python3
"""Video of the pieces moving from where they lie in the photo to their places in the puzzle.

  python animate.py WORK OUT.mp4 [--size 1080x1920] [--seconds 22] [--rotate DEG] [--mirror] [--stills DIR]

Use the same --rotate/--mirror as for render.py. Pieces that must be turned over flip in mid-air.
--stills DIR writes a few full-size frames instead of the video: look at them before the full render.
A 22 s portrait video takes about 2-4 minutes on two cores. No sound.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jig import Puzzle, cv2, load_layout, np, xy
from render import numbering, oriented

FPS = 30
PHOTO_T, LIFT_T, TIDY_T, FLY_T, HOLD_T = 1.4, 0.8, 1.2, 1.1, 3.0
SHADOW = np.float32([22, 26, 38])


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * x * (x * (6 * x - 15) + 10)


def mat(a, s, d=1.0):
    return s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1.0, d])


class Film:
    def __init__(self, P, groups, W, H, seconds, rotate, mirror):
        self.W, self.H = W, H
        T = oriented(P, groups, rotate, mirror)
        self.order = numbering(P, T)
        self.loose = [k for g in groups[1:] for k in g]
        n, k_ = len(self.order), [*self.order, *self.loose]
        # where the finished puzzle and the waiting pieces go
        z = np.concatenate([P.at(k, T) for k in T])
        lo, hi = z.real.min() + 1j * z.imag.min(), z.real.max() + 1j * z.imag.max()
        tall = H >= W
        box = (W, H * 0.6) if tall else (W * 0.62, H)
        self.DR = min(box[0] * 0.95 / (hi - lo).real, box[1] * 0.95 / (hi - lo).imag)
        size = np.array([(hi - lo).real, (hi - lo).imag]) * self.DR
        self.home = np.array([W / 2, max(size[1] / 2 + 0.02 * H, H * 0.29)]) if tall else np.array([size[0] / 2 + 0.02 * W, H / 2])
        self.final = self.home if self.loose else np.array([W / 2, H / 2])
        mid = (lo + hi) / 2
        self.outline = self._outline(P, T, mid)
        area = (np.array([40, self.home[1] + size[1] / 2 + 50]), np.array([W - 40, H - 40])) if tall else \
               (np.array([self.home[0] + size[0] / 2 + 50, 40]), np.array([W - 40, H - 40]))
        # the photo fills the frame around the pieces
        c = np.concatenate([P.d["contours"][k[0]] for k in k_])
        a, b = np.array([c.real.min(), c.imag.min()]), np.array([c.real.max(), c.imag.max()])
        fit = min(W * 0.94 / (b - a)[0], H * 0.94 / (b - a)[1])
        cover = max(W / P.im.shape[1], H / P.im.shape[0])
        kp = max(fit, cover) if cover <= fit * 1.05 else fit
        off = np.array([W / 2, H / 2]) - (a + b) / 2 * kp
        shp = np.array([P.im.shape[1], P.im.shape[0]]) * kp
        for i, full in enumerate((W, H)):
            if shp[i] >= full:
                off[i] = np.clip(off[i], full - shp[i], 0)
        A = np.float32([[kp, 0, off[0]], [0, kp, off[1]]])
        self.photo = cv2.warpAffine(P.im, A, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if (shp < [W - 1, H - 1]).any():        # photo narrower than the frame: soft copy of it around the sides
            small = cv2.resize(P.im, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
            soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), W / 60), (W, H), interpolation=cv2.INTER_CUBIC)
            m = cv2.warpAffine(np.full(P.im.shape[:2], 255, "uint8"), A, (W, H))
            self.photo[m < 128] = soft[m < 128]
        # poses: (angle, scale, flip, position); piece coordinates are flat puzzle units
        self.start, self.end, self.sprite = {}, {}, {}
        scales = sorted({kp * P.d["px_per_unit"] * 1.15, self.DR * 1.2, self.DR * 0.6}, reverse=True)
        for k in k_:
            z = P.Z[k[0], 0]
            q = P.photo(z) * kp
            u = ((z - z.mean()).conj() * (q - q.mean())).sum() / (abs(z - z.mean()) ** 2).sum()
            self.sprite[k] = self._sprite(P, k[0], z, scales)
            ce = self.sprite[k][0]
            p = q.mean() + u * (ce - z.mean())
            self.start[k] = (np.angle(u), abs(u), 1.0, np.array([p.real, p.imag]) + off)
            if k in T:
                u, t = T[k]
                p = ((ce.conjugate() if k[1] else ce) * u + t - mid) * self.DR
                self.end[k] = (np.angle(u), self.DR, -1.0 if k[1] else 1.0, np.array([p.real, p.imag]))
        # waiting pieces: a grid that keeps roughly the order they had in the photo
        room = area[1] - area[0]
        cols = max(1, int(np.ceil(np.sqrt(len(k_) * room[0] / room[1]))))
        rows = -(-len(k_) // cols)
        cell = room / [cols, rows]
        wide = np.median([np.ptp(xy(P.Z[k[0], 0]), axis=0).max() for k in k_])
        sw = min(self.start[k_[0]][1], cell.min() * 1.02 / wide)
        self.wait, byrow = {}, sorted(k_, key=lambda k: self.start[k][3][1])
        for r in range(rows):
            line = sorted(byrow[r * cols:(r + 1) * cols], key=lambda k: self.start[k][3][0])
            for c, k in enumerate(line):
                x = c + 0.5 + (cols - len(line)) / 2
                self.wait[k] = (self.start[k][0], sw, 1.0, area[0] + cell * [x, r + 0.5])
        self.t1 = PHOTO_T + LIFT_T
        self.t3 = self.t1 + TIDY_T + 0.15
        self.step = max(0.05, (seconds - self.t3 - FLY_T - 1.4 - HOLD_T) / max(n - 1, 1))
        self.done = self.t3 + self.step * (n - 1) + FLY_T
        self.total = self.done + 1.4 + HOLD_T
        yy, xx = np.mgrid[:H, :W].astype("float32")
        g = np.clip(np.hypot((xx - W / 2) / W, (yy - H * 0.42) / H) * 1.35, 0, 1)[..., None]
        bg = np.float32([247, 245, 240]) * (1 - g) + np.float32([228, 224, 217]) * g
        self.bg = (bg + np.random.default_rng(0).normal(0, 0.8, (H, W, 1))).clip(0, 255).astype("uint8")
        self.layer, self.count = None, 0

    def _outline(self, P, T, mid):
        """Outer edge of the finished puzzle, used as an empty tray for the pieces to land in."""
        m, o = P.raster(T)
        m = cv2.morphologyEx((m > 0).astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
        cs = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
        c = cs[:, 0] + 1j * cs[:, 1] + o - mid
        c = np.convolve(np.r_[c[-6:], c, c[:6]], np.ones(13) / 13, "valid")     # smooth the pixel steps
        return xy(c) * self.DR

    @staticmethod
    def _sprite(P, i, z, scales):
        x0, x1, y0, y1 = z.real.min() - 4, z.real.max() + 4, z.imag.min() - 4, z.imag.max() + 4
        out = []
        for s in scales:
            ss = s * 2
            w, h = int((x1 - x0) * ss), int((y1 - y0) * ss)
            yy, xx = np.mgrid[:h, :w].astype("float32")
            q = P.photo((xx + 0.5) / ss + x0 + 1j * ((yy + 0.5) / ss + y0))
            tex = np.clip(cv2.remap(P.im, q.real.astype("float32"), q.imag.astype("float32"), cv2.INTER_CUBIC) * P.d["gain"][i], 0, 255)
            m = np.zeros((h, w), "uint8")
            cv2.fillPoly(m, [np.round((xy(z) - [x0, y0]) * ss * 16 - 8).astype("int32")], 255, cv2.LINE_AA, 4)
            pm = np.dstack([tex * (m[..., None] / 255.0), m]).astype("float32")
            pm = cv2.resize(pm, (max(2, int((x1 - x0) * s)), max(2, int((y1 - y0) * s))), interpolation=cv2.INTER_AREA)
            pad = int(20 * s) + 4
            pm = cv2.copyMakeBorder(pm, pad, pad, pad, pad, cv2.BORDER_CONSTANT).clip(0, 255).astype("uint8")
            sh = cv2.GaussianBlur(pm[..., 3], (0, 0), max(1.0, 5 * s))
            out.append((s, pm, sh, np.array([(pm.shape[1] - 1) / 2, (pm.shape[0] - 1) / 2])))
        return complex((x0 + x1) / 2, (y0 + y1) / 2), out

    def blit(self, img, k, M, p, alpha=1.0, lift=0.0, shade=0.0):
        s = np.sqrt((M ** 2).sum(0).max())
        L = self.sprite[k][1]
        sc, pm, sh, o = min((q for q in L if q[0] >= s * 0.95), key=lambda q: q[0], default=L[0])

        def put(src, shift, op, shadow):
            N = M / sc
            t = p + shift - N @ o
            h, w = src.shape[:2]
            c = (N @ np.array([[0, w, 0, w], [0, 0, h, h]])).T + t
            x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 2, [self.W, self.H])
            if x1 <= x0 or y1 <= y0:
                return
            A = np.float32([[*N[0], t[0] - x0], [*N[1], t[1] - y0]])
            r = cv2.warpAffine(src, A, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR).astype("float32")
            roi = img[y0:y1, x0:x1].astype("float32")
            if shadow:
                a = r[..., None] / 255 * op
                roi = roi * (1 - a) + SHADOW * a
            else:
                roi = roi * (1 - r[..., 3:] / 255 * op) + r[..., :3] * op
            img[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype("uint8")

        if shade > 0.01:
            put(sh, np.array([4 * s + 26 * lift, 7 * s + 40 * lift]), shade * alpha, True)
        if alpha > 0.004:
            put(pm, np.array([0.0, -14 * lift]), alpha, False)

    def tray(self, img, ctr, op):
        if op <= 0.01:
            return img
        o = img.copy()
        q = [np.round((self.outline + ctr) * 16).astype("int32")]
        cv2.polylines(o, q, True, (208, 203, 196), 12, cv2.LINE_AA, 4)
        cv2.fillPoly(o, q, (58, 66, 92), cv2.LINE_AA, 4)
        return cv2.addWeighted(o, op, img, 1 - op, 0)

    def frame(self, t):
        if t < PHOTO_T:
            return self.photo
        e, g = ease((t - PHOTO_T) / LIFT_T), ease((t - self.t1) / TIDY_T)
        slide = ease((t - self.done - 0.3) / 1.1) if self.final is not self.home else 0.0
        ctr = self.home + (self.final - self.home) * slide
        x = [(t - self.t3 - i * self.step) / FLY_T for i in range(len(self.order))]
        n = sum(v >= 1 for v in x)
        if slide > 0 or e < 1 or (t - self.t1 - 0.35) < 0.8:
            img = cv2.addWeighted(self.photo, 1 - e, self.bg, e, 0) if e < 1 else self.bg.copy()
            img = self.tray(img, ctr, ease((t - self.t1 - 0.35) / 0.8))
            for k in self.order[:n]:
                self.blit(img, k, mat(*self.end[k][:3]), self.end[k][3] + ctr)
        else:                       # landed pieces no longer change: keep them in one layer
            if self.layer is None or n < self.count:
                self.layer, self.count = self.tray(self.bg.copy(), ctr, 1.0), 0
            for k in self.order[self.count:n]:
                self.blit(self.layer, k, mat(*self.end[k][:3]), self.end[k][3] + ctr)
            self.count = n
            img = self.layer.copy()
        for k in self.loose + [k for k, v in zip(self.order, x) if v <= 0]:
            a, s, _, p = self.start[k]
            w = self.wait[k]
            self.blit(img, k, mat(a, s * (w[1] / s) ** g), p + (w[3] - p) * g, np.clip(e * 1.6, 0, 1), 0.0, 0.34 * e)
        for v, i in sorted((v, i) for i, v in enumerate(x) if 0 < v < 1):
            k = self.order[i]
            (a0, s0, _, p0), (a1, s1, d1, p1) = self.wait[k], self.end[k]
            p1, u, up = p1 + ctr, ease(v), np.sin(np.pi * v)
            turn = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            s = s0 * (s1 / s0) ** u * (1 + 0.16 * up)
            way = p1 - p0
            p = p0 + way * u + np.array([-way[1], way[0]]) * (0.13 if i % 2 else -0.13) * np.sin(np.pi * u)
            d = 1.0
            if d1 < 0:
                d = np.cos(np.pi * ease((v - 0.12) / 0.7))
                d = np.copysign(max(abs(d), 0.035), d)
            self.blit(img, k, mat(a0 + turn * u, s, d), p, 1.0, up, 0.34 * (1 - 0.35 * up) * min(1, (1 - v) / 0.1))
        return img


def encode(job):
    film, a, b, fn = job
    cv2.setNumThreads(1)
    tmp = fn + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{film.W}x{film.H}",
                          "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                          "-color_primaries", "bt709", "-color_trc", "bt709", tmp], stdin=subprocess.PIPE)
    last, still = None, film.done + 1.4
    for i in range(a, b):
        t = i / FPS
        if last is None or PHOTO_T <= t <= still + 0.1:
            last = film.frame(t).tobytes()
        p.stdin.write(last)
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    os.replace(tmp, fn)
    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--seconds", type=float, default=22)
    ap.add_argument("--rotate", type=float, default=0.0)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--stills")
    a = ap.parse_args()
    P, groups = Puzzle(a.work), load_layout(a.work)
    if not groups or len(groups[0]) < 2:
        sys.exit("Nothing assembled yet. Run solve.py WORK auto first.")
    W, H = (int(v) // 2 * 2 for v in a.size.split("x"))
    F = Film(P, groups, W, H, a.seconds, a.rotate, a.mirror)
    n = int(F.total * FPS)
    print(f"{F.total:.1f} s, {n} frames, {len(F.order)} pieces move, {len(F.loose)} stay loose")
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
        for t in (0.0, F.t1, F.t3, (F.t3 + F.done) / 2, F.done - FLY_T / 2, F.total - 0.1):
            fn = os.path.join(a.stills, f"at_{t:04.1f}s.jpg")
            cv2.imwrite(fn, cv2.cvtColor(F.frame(t), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print("wrote", fn)
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    c = max(1, min(4, os.cpu_count() or 1))
    cut = [round(n * i / c) for i in range(c + 1)]
    parts = [f"{a.out}.{i}.mp4" for i in range(c)]
    with mp.get_context("fork").Pool(c) as pool:
        pool.map(encode, [(F, cut[i], cut[i + 1], parts[i]) for i in range(c)])
    with open(a.out + ".txt", "w") as fh:
        fh.write("".join(f"file '{os.path.abspath(q)}'\n" for q in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", a.out + ".txt", "-c", "copy",
                    "-movflags", "+faststart", a.out], check=True)
    for q in parts + [a.out + ".txt"]:
        os.remove(q)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
