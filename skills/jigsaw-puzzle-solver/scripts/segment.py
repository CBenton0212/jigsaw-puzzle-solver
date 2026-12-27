#!/usr/bin/env python3
"""Cut the pieces out of a photo of spread-out pieces.

  python segment.py PHOTO WORK [--roi x0,y0,x1,y1] [--thresh 0.75] [--shape auto|circle|rect|none]
                               [--fixes fixes.json] [--sides 1|2]
  python segment.py PHOTO WORK --zoom 40      WORK/zoom.png: piece 40 enlarged with pixel coordinates,
                                              for choosing cut lines and outline points

--sides 1: ordinary puzzle, every piece lies picture side up. --sides 2 (default): pieces may be
turned over and are printed on both sides (common for wooden puzzles), so mirror images are tried too.

Writes WORK/pieces.pkl and WORK/check_*.png (outlines in magenta, outer border edges in
yellow, piece numbers). Always look at the check images before solving.

fixes.json (all optional, photo pixel coordinates):
  {"cut":   [[x0,y0,x1,y1], ...],   separate two touching pieces along a line
   "merge": [[2,10], ...],          parts of one piece that were split (keeps the lowest number)
   "drop":  [5],                    not a piece
   "poly":  {"7": [[x,y], ...]},    replace an outline that was traced badly
   "not_rim": [12],                 a smooth inside piece mistaken for a border piece
   "rim": [3]}                      a border piece that was not recognised (no yellow edge)
Cuts change the numbering, so do cuts first, rerun, then the rest.
"""
import argparse
import json
import os
import pickle
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jig import Puzzle, even, font, load_image, signed_area, xy, UNIT


def lab_of(im):
    return cv2.cvtColor((im / 255).astype("float32"), cv2.COLOR_RGB2LAB)


def background(im, roi, known=None):
    """Smooth model of the board, robust to pieces covering part of it and to uneven light."""
    H, W = roi.shape
    f = min(1.0, 600 / max(H, W))
    sm = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    r = cv2.resize(roi.astype("uint8"), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if known is None:
        sm[~r] = np.median(sm[r], 0)
        k = int(max(sm.shape[:2]) * 0.10) | 1
        b = cv2.medianBlur(sm, k).astype("float32")
    else:
        ok = r & (cv2.resize(known.astype("float32"), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA) < 0.02)
        w = ok.astype("float32")
        s = max(sm.shape[:2]) * 0.02
        den = cv2.GaussianBlur(w, (0, 0), s) + 1e-3
        b = cv2.GaussianBlur(sm * w[..., None], (0, 0), s) / den[..., None]
        far = den < 0.02
        b[far] = np.median(sm[ok], 0)
        b = cv2.GaussianBlur(b, (0, 0), 2)
    return cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC)


def difference(im, bg):
    a, b = lab_of(cv2.GaussianBlur(im, (0, 0), 0.6)), lab_of(np.clip(bg, 0, 255))
    d = a - b
    chroma, dark = np.hypot(d[..., 1], d[..., 2]) / 11, -d[..., 0] / 22
    s = np.maximum(chroma, dark)
    # on a light board a brighter spot is glare or a white bevel; on a dark board it is a piece
    return np.maximum(s, d[..., 0] / 22) if np.median(b[..., 0]) < 60 else s


def components(sc, roi, thresh, U, cuts=()):
    S = cv2.resize(sc.astype("float32"), None, fx=U, fy=U, interpolation=cv2.INTER_CUBIC)
    R = cv2.resize(roi.astype("uint8"), (S.shape[1], S.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    m = ((S > thresh) & R).astype("uint8")
    for x0, y0, x1, y1 in cuts:
        cv2.line(m, (int(x0 * U), int(y0 * U)), (int(x1 * U), int(y1 * U)), 0, max(2, U))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * U + 1, 2 * U + 1))
    if not len(cuts):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = ndi.binary_fill_holes(m).astype("uint8")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.connectedComponentsWithStats(m, connectivity=4)


def contour(mask, U, x0, y0):
    g = cv2.GaussianBlur(np.pad(mask, 6).astype("float32"), (0, 0), 0.8 * U)
    c = max(cv2.findContours((g > 0.5).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
    return (c[:, 0] + x0 - 6 + 0.5) / U - 0.5 + 1j * ((c[:, 1] + y0 - 6 + 0.5) / U - 0.5)


def sharpen(c, im, bg):
    """Move the outline to where the colour is halfway between board and piece. A plain
    threshold cuts strongly coloured parts too large and pale parts too small, by about a
    pixel, which is enough to hide true joins."""
    z = even(c, 0.5, 2.0)
    if signed_area(z) < 0:
        z = z[::-1]
    t = np.roll(z, -4) - np.roll(z, 4)
    n = -1j * t / (abs(t) + 1e-9)
    at = lambda a, p: np.stack([ndi.map_coordinates(a[..., k], [p.imag, p.real], order=1, mode="nearest") for k in range(3)], -1)
    B = at(bg, z)
    F = np.mean([at(im, z - s * n) for s in (2.0, 2.6, 3.2)], 0) - B
    F = ndi.gaussian_filter1d(F, 2, axis=0, mode="wrap")
    s = np.arange(-2.5, 2.51, 0.25)
    I = np.stack([(at(im, z + v * n) - B) for v in s], 1)
    a = (I * F[:, None]).sum(2) / ((F ** 2).sum(1)[:, None] + 1e-3)
    out = np.zeros(len(z))
    ok = (F ** 2).sum(1) > 25 ** 2
    for i in np.nonzero(ok)[0]:
        j = np.nonzero((a[i, :-1] >= 0.5) & (a[i, 1:] < 0.5))[0]
        if len(j):
            j = j[np.argmin(abs(s[j]))]
            out[i] = s[j] + 0.25 * (a[i, j] - 0.5) / (a[i, j] - a[i, j + 1] + 1e-6)
        else:
            ok[i] = False
    w = ndi.gaussian_filter1d(ok.astype(float), 3, mode="wrap")
    mv = ndi.gaussian_filter1d(ndi.median_filter(out, 5, mode="wrap") * ok, 3, mode="wrap") / (w + 1e-3)
    return z + np.clip(mv, -1.6, 1.6) * n


def check_images(P, work, roi):
    x0, y0, x1, y1 = roi
    side = 9.5 * UNIT * P.d["px_per_unit"]
    nx, ny = max(1, round((x1 - x0) / side)), max(1, round((y1 - y0) / side))
    k, w, h = 0, (x1 - x0) / nx, (y1 - y0) / ny
    for f in os.listdir(work):
        if f.startswith("check_"):
            os.remove(os.path.join(work, f))
    for j in range(ny):
        for i in range(nx):
            a, b = int(x0 + i * w - 0.06 * w), int(y0 + j * h - 0.06 * h)
            a, b = max(a, 0), max(b, 0)
            c, d = min(int(a + 1.12 * w), P.im.shape[1]), min(int(b + 1.12 * h), P.im.shape[0])
            z = 1400 / max(c - a, d - b)
            t = cv2.resize(P.im[b:d, a:c], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA).copy()
            tr = lambda q: np.round(((xy(q) - [a, b] + 0.5) * z - 0.5) * 8).astype("int32")
            for n in P.ids:
                q = P.photo(P.Z[n, 0])
                cv2.polylines(t, [tr(q)], True, (255, 0, 255), 1, cv2.LINE_AA, 3)
                for p in tr(q[P.E[n, 0]])[::2]:
                    cv2.circle(t, tuple(int(v) for v in p), 16, (255, 230, 0), -1, cv2.LINE_AA, 3)
            im = Image.fromarray(t)
            dr = ImageDraw.Draw(im)
            for n in P.ids:
                q = P.d["contours"][n]
                p = ((q.real.min() + q.real.max()) / 2 - a) * z, (q.imag.min() - b) * z - 12
                dr.text(p, str(n), fill="red", font=font(24), stroke_width=3, stroke_fill="white", anchor="mm")
            im.save(os.path.join(work, f"check_{k}.png"))
            k += 1
    return k


def zoom(work, n):
    P = Puzzle(work)
    c = P.d["contours"][n]
    x0, y0 = max(int(c.real.min()) - 12, 0), max(int(c.imag.min()) - 12, 0)
    t = P.im[y0:int(c.imag.max()) + 13, x0:int(c.real.max()) + 13]
    z = max(1, int(1300 / max(t.shape[:2])))
    t = cv2.resize(t, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC).copy()
    cv2.polylines(t, [np.round(((xy(c) - [x0, y0] + 0.5) * z - 0.5) * 8).astype("int32")], True, (255, 0, 255), 1, cv2.LINE_AA, 3)
    im = Image.fromarray(t)
    d = ImageDraw.Draw(im)
    st = 10 if z >= 5 else 20
    for v in range(-(-x0 // st) * st, x0 + t.shape[1] // z, st):
        d.line([((v - x0) * z, 0), ((v - x0) * z, t.shape[0])], fill=(255, 255, 255))
        d.text(((v - x0) * z + 2, 2), str(v), fill="yellow", font=font(16), stroke_width=2, stroke_fill="black")
    for v in range(-(-y0 // st) * st, y0 + t.shape[0] // z, st):
        d.line([(0, (v - y0) * z), (t.shape[1], (v - y0) * z)], fill=(255, 255, 255))
        d.text((2, (v - y0) * z + 2), str(v), fill="yellow", font=font(16), stroke_width=2, stroke_fill="black")
    im.save(os.path.join(work, "zoom.png"))
    print("wrote", os.path.join(work, "zoom.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("work")
    ap.add_argument("--roi")
    ap.add_argument("--thresh", type=float, default=0.75)
    ap.add_argument("--shape", default="auto", choices=["auto", "circle", "rect", "none"])
    ap.add_argument("--fixes")
    ap.add_argument("--sides", type=int, default=2, choices=[1, 2])
    ap.add_argument("--zoom", type=int)
    a = ap.parse_args()
    if a.zoom is not None:
        return zoom(a.work, a.zoom)
    os.makedirs(a.work, exist_ok=True)
    fx = json.load(open(a.fixes)) if a.fixes else {}
    im = load_image(a.photo)
    H, W = im.shape[:2]
    roi = [int(v) for v in a.roi.split(",")] if a.roi else [0, 0, W, H]
    rm = np.zeros((H, W), bool)
    rm[roi[1]:roi[3], roi[0]:roi[2]] = True
    bg = background(im, rm)
    sc = difference(im, bg)
    for _ in range(2):
        n, lab, st, _c = components(sc, rm, a.thresh, 1)
        ar = st[1:, cv2.CC_STAT_AREA]
        big = ar[ar > max(80, 0.15 * np.percentile(ar, 90))] if len(ar) else ar
        if not len(big):
            sys.exit("No pieces found. Set --roi to the area holding the pieces, or lower --thresh.")
        px = float(np.sqrt(np.median(big)))
        known = ndi.binary_dilation(np.isin(lab, 1 + np.nonzero(ar > 40)[0]), iterations=max(2, int(px * 0.1)))
        bg = background(im, rm, known)
        sc = difference(im, bg)
    U = int(np.clip(round(230 / px), 1, 4))
    n, lab, st, _c = components(sc, rm, a.thresh, U, fx.get("cut", ()))
    med = np.median([s for s in st[1:, cv2.CC_STAT_AREA] if s > 0.15 * (px * U) ** 2])
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.06 * med]
    # number in reading order
    rows = sorted(keep, key=lambda i: st[i, 1] + st[i, 3] / 2)
    order, row = [], []
    for i in rows:
        y = st[i, 1] + st[i, 3] / 2
        if row and y - np.mean([st[j, 1] + st[j, 3] / 2 for j in row]) > 0.6 * px * U:
            order += sorted(row, key=lambda j: st[j, 0])
            row = []
        row.append(i)
    order += sorted(row, key=lambda j: st[j, 0])
    groups = {k: [i] for k, i in enumerate(order, 1)}
    for g in fx.get("merge", ()):
        g = sorted(g)
        for j in g[1:]:
            groups[g[0]] += groups.pop(j)
    for j in fx.get("drop", ()):
        groups.pop(j, None)
    con, soft = {}, im.astype("float32")
    for k, g in groups.items():
        x0, y0 = min(st[i, 0] for i in g), min(st[i, 1] for i in g)
        x1, y1 = max(st[i, 0] + st[i, 2] for i in g), max(st[i, 1] + st[i, 3] for i in g)
        m = np.pad(np.isin(lab[y0:y1, x0:x1], g).astype("uint8"), 40)
        s = 3
        while len(g) > 1 and cv2.connectedComponents(m)[0] > 2 and s < 79:
            s += 4
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s)))
        con[k] = sharpen(contour(ndi.binary_fill_holes(m), U, x0 - 40, y0 - 40), soft, bg)
    for k, p in fx.get("poly", {}).items():
        p = np.array(p, float)
        con[int(k)] = p[:, 0] + 1j * p[:, 1]
    lum = {k: np.median(bg[int(c.imag.min()):int(c.imag.max()) + 1, int(c.real.min()):int(c.real.max()) + 1].reshape(-1, 3), 0)
           for k, c in con.items()}
    ref = np.median(np.array(list(lum.values())), 0)
    ar = {k: abs(np.sum(c.real * np.roll(c.imag, -1) - np.roll(c.real, -1) * c.imag)) / 2 for k, c in con.items()}
    allc = np.concatenate(list(con.values()))
    d = dict(photo=os.path.abspath(a.photo), contours=con, gain={k: np.clip(ref / v, 0.6, 2.0) for k, v in lum.items()},
             px_per_unit=float(np.sqrt(np.median(list(ar.values())))) / UNIT,
             centre=complex((allc.real.min() + allc.real.max()) / 2, (allc.imag.min() + allc.imag.max()) / 2),
             persp=[0.0, 0.0, 0.0, 0.0], inset=0.0, sides=a.sides, shape="none", not_rim=fx.get("not_rim", []), rim=fx.get("rim", []))
    if a.fixes and os.path.exists(os.path.join(a.work, "pieces.pkl")):
        old = pickle.load(open(os.path.join(a.work, "pieces.pkl"), "rb"))
        d["persp"], d["inset"] = old["persp"], old["inset"]
        d.update({k: old[k] for k in ("noise",) if k in old})
    pickle.dump(d, open(os.path.join(a.work, "pieces.pkl"), "wb"))
    P = Puzzle(a.work)
    rad = []
    for i in P.rim:
        z = P.Z[i, 0][P.E[i, 0]]
        n_ = P.N[i, 0][P.E[i, 0]].mean()
        q = (z - z.mean()) * np.exp(-1j * np.angle(n_))
        rad.append(-2 * np.polyfit(q.imag, q.real, 2)[0] * P.R)
    guess = "none" if len(rad) < 4 else "circle" if 0.5 < np.median(rad) < 2 else "rect"
    P.d["shape"] = guess if a.shape == "auto" else a.shape
    P.save()
    P = Puzzle(a.work)
    n_img = check_images(P, a.work, roi)
    m = np.median(list(ar.values()))
    print(f"{len(con)} pieces, about {np.sqrt(m):.0f} px across. Shape: {P.d['shape']}. Border pieces ({len(P.rim)}): {P.rim}")
    small, large = [k for k in ar if ar[k] < 0.4 * m], [k for k in ar if ar[k] > 1.7 * m]
    print("Unusually small (part of a split piece, or dirt?):", small, "| unusually large (two touching?):", large)
    if np.sqrt(m) < 50:
        print("WARNING: pieces are under 50 px across. Matching will be weak; ask for a closer or larger photo.")
    print(f"Look at {a.work}/check_0.png .. check_{n_img - 1}.png before solving.")


if __name__ == "__main__":
    main()
