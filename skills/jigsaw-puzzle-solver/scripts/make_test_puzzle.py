#!/usr/bin/env python3
"""Make a photo-like picture of a scattered puzzle whose answer is known, to test the solver.

  python make_test_puzzle.py OUT_DIR [--shape circle|rect] [--pieces 60] [--px 90] [--no-flips]
                             [--picture some.jpg] [--seed 1]

Writes OUT_DIR/photo.jpg and OUT_DIR/truth.pkl. After solving:
  python make_test_puzzle.py OUT_DIR --grade WORK
"""
import argparse
import os
import pickle
import sys
import numpy as np
import cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def art(S, rng):
    """Busy, colourful picture with lines that cross seams."""
    yy, xx = np.mgrid[:S, :S] / S
    h = np.zeros((S, S))
    for _ in range(5):
        cx, cy, f, k = rng.random(), rng.random(), rng.uniform(4, 11), rng.integers(1, 5)
        h += np.sin(np.hypot(xx - cx, yy - cy) * f * 6 + k * np.arctan2(yy - cy, xx - cx)) * rng.uniform(0.4, 1)
    hue = (h * 28 + 120 * xx + 60 * yy) % 180
    v = 165 + 70 * np.sin(h * 7)
    a = cv2.cvtColor(np.dstack([hue, np.full_like(h, 170), v]).astype("uint8"), cv2.COLOR_HSV2RGB)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(a, tuple(int(v) for v in rng.integers(0, S, 2)), int(rng.uniform(0.008, 0.035) * S), c, -1, cv2.LINE_AA)
    return a


def cut(shape, n, q, rng):
    """Label map of interlocking pieces, q pixels across each."""
    S = int(np.sqrt(n) * q * (1.13 if shape == "circle" else 1.0))
    g = int(round(np.sqrt(n * (4 / np.pi if shape == "circle" else 1))))
    s = S / g
    pts = np.array([[(i + 0.5) * s, (j + 0.5) * s] for j in range(g) for i in range(g)])
    pts += rng.uniform(-0.13, 0.13, pts.shape) * s
    if shape == "circle":
        r = np.hypot(*(pts - S / 2).T)
        pts = pts[r < S / 2 - 0.22 * s]
    yy, xx = np.mgrid[:S, :S]
    d = np.stack([(xx - p[0]) ** 2 + (yy - p[1]) ** 2 for p in pts])
    lab = d.argmin(0) + 1
    inside = np.hypot(xx - S / 2, yy - S / 2) < S / 2 - 2 if shape == "circle" else np.ones_like(lab, bool)
    lab[~inside] = 0
    base = lab.copy()
    for a in range(1, len(pts) + 1):
        near = ndi.binary_dilation(base == a, iterations=2) & (base > a)
        for b in np.unique(base[near]):
            y, x = np.nonzero(near & (base == b))
            if len(x) / 2 < 0.45 * s:
                continue
            c = np.array([x.mean(), y.mean()])
            v = pts[b - 1] - pts[a - 1]
            v = v / np.hypot(*v)
            u = np.array([-v[1], v[0]])
            if rng.random() < 0.5:
                src, dst, v = b, a, v
            else:
                src, dst, v = a, b, -v
            c = c + u * rng.uniform(-0.1, 0.1) * s
            w, L, r = rng.uniform(0.07, 0.1) * s, rng.uniform(0.15, 0.2) * s, rng.uniform(0.11, 0.15) * s
            m = np.zeros((S, S), "uint8")
            cv2.fillPoly(m, [np.int32([c - v * 4 - u * w * 1.3, c - v * 4 + u * w * 1.3, c + v * L + u * w, c + v * L - u * w])], 1)
            cv2.ellipse(m, tuple(int(t) for t in c + v * L), (int(r), int(r * rng.uniform(0.8, 1.1))), np.degrees(np.arctan2(u[1], u[0])), 0, 360, 1, -1)
            lab[(m > 0) & (lab == src)] = dst
    out = np.zeros_like(lab)
    for i in range(1, len(pts) + 1):
        c, k = ndi.label(lab == i)
        if k:
            out[c == np.bincount(c.ravel())[1:].argmax() + 1] = i
    return out, pts


def make(a):
    rng = np.random.default_rng(a.seed)
    q = 190
    lab, pts = cut(a.shape, a.pieces, q, rng)
    S = len(lab)
    pic = art(S, rng)
    if a.picture:
        p = cv2.imread(a.picture)[..., ::-1]
        m = min(p.shape[:2])
        y, x = (p.shape[0] - m) // 2, (p.shape[1] - m) // 2
        pic = cv2.resize(p[y:y + m, x:x + m], (S, S), interpolation=cv2.INTER_AREA)
    n = lab.max()
    cols = int(np.ceil(np.sqrt(n * 0.8)))
    rows = int(np.ceil(n / cols))
    k, cell = a.px / q, int(a.px * 2.05)
    H, W = rows * cell + 80, cols * cell + 80
    ss = 2
    board = np.full((H * ss, W * ss, 3), (205, 208, 206), "float32")
    truth, order = {}, rng.permutation(n) + 1
    for j, i in enumerate(order):
        m = (lab == i)
        if m.sum() < 50:
            continue
        m = ndi.binary_erosion(m, iterations=1).astype("float32")
        y, x = np.nonzero(m)
        c0 = np.array([x.mean(), y.mean()])
        ang, fl = rng.uniform(0, 2 * np.pi), (not a.no_flips) and rng.random() < 0.5
        M = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.diag([-1 if fl else 1, 1]) * k * ss
        c1 = np.array([(j % cols + 0.5) * cell + 40, (j // cols + 0.5) * cell + 40]) * ss + rng.uniform(-0.12, 0.12, 2) * a.px * ss
        T = np.c_[M, c1 - M @ c0]
        al = cv2.warpAffine(m, T, (W * ss, H * ss), flags=cv2.INTER_AREA)[..., None]
        sh = cv2.GaussianBlur(cv2.warpAffine(m, T + [[0, 0, 4], [0, 0, 5]], (W * ss, H * ss)), (0, 0), 5)[..., None]
        tx = cv2.warpAffine(pic, T, (W * ss, H * ss), flags=cv2.INTER_LINEAR).astype("float32")
        board = board * (1 - 0.25 * sh)
        board = board * (1 - al) + tx * al
        truth[int(i)] = dict(where=c1 / ss, flip=bool(fl), M=T / ss)
    light = np.linspace(1.03, 0.86, W * ss)[None, :, None] * np.linspace(0.95, 1.02, H * ss)[:, None, None]
    img = cv2.resize((board * light).clip(0, 255).astype("uint8"), (W, H), interpolation=cv2.INTER_AREA)
    # slight camera tilt, as in a hand-held photo
    t = a.tilt
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[W * t, H * t * 0.6], [W * (1 - t), 0], [W, H], [0, H * (1 - t * 0.4)]])
    G = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, G, (W, H), borderMode=cv2.BORDER_REPLICATE)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype("uint8")
    for v in truth.values():
        p = G @ np.r_[v["where"], 1]
        v["where"] = p[:2] / p[2]
    nb = set()
    for dy, dx in ((0, 3), (3, 0)):
        x, y = lab[:S - dy, :S - dx], lab[dy:, dx:]
        g = (x != y) & (x > 0) & (y > 0)
        u, c = np.unique(np.sort(np.stack([x[g], y[g]]), 0), axis=1, return_counts=True)
        nb |= {(int(p), int(q_)) for (p, q_), c_ in zip(u.T, c) if c_ > 60}
    cen = {i: np.array(ndi.center_of_mass(lab == i))[::-1] for i in truth}
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, "photo.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(a.out, "answer.jpg"), pic[..., ::-1])
    pickle.dump(dict(pieces=truth, neighbours=nb, centres=cen, unit=S), open(os.path.join(a.out, "truth.pkl"), "wb"))
    print(f"{len(truth)} pieces, {W}x{H} px photo, {len(nb)} true joins")


def grade(out, work, quiet=False):
    from jig import Puzzle, load_layout
    P, t = Puzzle(work), pickle.load(open(os.path.join(out, "truth.pkl"), "rb"))
    who = {}
    for i in P.ids:
        c = P.d["contours"][i]
        c = np.array([c.real.mean(), c.imag.mean()])
        d = {j: np.hypot(*(v["where"] - c)) for j, v in t["pieces"].items()}
        who[i] = min(d, key=d.get)
    res = []
    for T in load_layout(work):
        if len(T) < 2:
            continue
        ks = list(T)
        X = np.array([t["centres"][who[k[0]]] for k in ks])
        X = X[:, 0] + 1j * X[:, 1]
        Y = np.array([P.at(k, T).mean() for k in ks])
        best = np.zeros(len(ks), bool)
        side = np.array([k[1] ^ int(t["pieces"][who[k[0]]]["flip"]) for k in ks])
        for mir in (0, 1):
            # largest set of pieces that sits right relative to each other
            Xm = X.conj() if mir else X
            for i in range(len(ks)):
                for j in range(len(ks)):
                    if i == j or abs(X[i] - X[j]) < 1 or abs(X[i] - X[j]) > 700:
                        continue
                    s = (Y[j] - Y[i]) / (Xm[j] - Xm[i])
                    e = abs(Xm * s + Y[i] - Xm[i] * s - Y) < 30
                    e &= side == mir
                    if e.sum() > best.sum():
                        best = e
        res.append((len(ks), int(best.sum()), [k[0] for k, b in zip(ks, best) if not b]))
    if not quiet:
        n, big = len(P.ids), res[0] if res else (0, 0, [])
        print(f"pieces {n}/{len(t['pieces'])} | main group {big[0]}, of which right {big[1]} | wrong in main: {big[2]}")
        print("other groups (size, right):", [(a, b) for a, b, _ in res[1:]])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--shape", default="circle", choices=["circle", "rect"])
    ap.add_argument("--pieces", type=int, default=60)
    ap.add_argument("--px", type=int, default=90)
    ap.add_argument("--tilt", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-flips", action="store_true")
    ap.add_argument("--picture")
    ap.add_argument("--grade", metavar="WORK")
    a = ap.parse_args()
    grade(a.out, a.grade) if a.grade else make(a)
