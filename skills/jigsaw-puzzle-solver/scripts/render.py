#!/usr/bin/env python3
"""Draw the result for the person.

  python render.py WORK OUT_DIR [--rotate DEG] [--mirror]

Writes to OUT_DIR:
  puzzle_solved.png            the assembled picture (or puzzle_progress.png: main group, then other joined
                               sections and single pieces, lettered)
  puzzle_numbered_layout.png   the same with every placed piece numbered
  puzzle_piece_finder.png      the photo with the same numbers on the pieces
Blue number: use the side that shows in the photo. Orange: turn the piece over.
Border pieces come first, clockwise from the top, then the inside from top to bottom.
--rotate turns the picture (clockwise) so it stands upright (rectangles are squared up already); --mirror shows it from the other side.
"""
import argparse
import os
import pickle
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jig import Image, ImageDraw, Puzzle, cv2, flip_group, font, load_layout, move_group, np

BLUE, ORANGE, RED = "#0a5fc0", "#e06a00", "#c81e1e"


def oriented(P, groups, rotate=0.0, mirror=False):
    """Main group, turned as asked, seen from the side that needs fewer pieces turned over."""
    T = groups[0]
    if (sum(k[1] for k in T) > len(T) / 2) != mirror:
        T = flip_group(T)
    c = P.centre(T)
    if P.d["shape"] == "rect":          # square up with the picture frame, then turn as asked
        e = [((P.N[k][P.E[k]] * T[k][0]) ** 4).mean() for k in T if P.E[k].any()]
        rotate -= np.degrees(np.angle(np.sum(e))) / 4 if e else 0
    u = np.exp(1j * np.radians(rotate))
    return move_group(T, u, -c * u)


def numbering(P, T):
    c = P.centre(T)
    rim = [k for k in T if P.E[k].any()]
    ang = lambda k: (np.degrees(np.angle((P.at(k, T)[P.E[k]]).mean() - c)) + 90) % 360
    order = sorted(rim, key=ang)
    rest = sorted([k for k in T if k not in rim], key=lambda k: P.at(k, T).mean().imag)
    row = max(1, round(np.sqrt(len(T)) * 0.9))
    for i in range(0, len(rest), row):
        order += sorted(rest[i:i + row], key=lambda k: P.at(k, T).mean().real)
    return order


def tag(d, p, n, col, r):
    d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col, outline="white", width=max(2, r // 9))
    n = str(n)
    d.text(p, n, fill="white", font=font(int(r * (1.05 if len(n) < 3 else 0.8))), anchor="mm")


def legend(img, both):
    if not both:
        return img
    h = int(img.width * 0.05)
    o = Image.new("RGB", (img.width, img.height + h), "white")
    o.paste(img, (0, h))
    d = ImageDraw.Draw(o)
    for x, col, t in ((0.02, BLUE, "use the side showing in the photo"), (0.56, ORANGE, "turn the piece over")):
        tag(d, (img.width * x + h * 0.3, h / 2), "", col, int(h * 0.27))
        d.text((img.width * x + h * 0.75, h / 2), t, fill="#222", font=font(int(h * 0.42)), anchor="lm")
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--rotate", type=float, default=0.0)
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()
    P = Puzzle(a.work)
    groups = load_layout(a.work)
    if not groups or len(groups[0]) < 2:
        sys.exit("Nothing assembled yet. Run solve.py WORK auto first.")
    os.makedirs(a.out, exist_ok=True)
    T = oriented(P, groups, a.rotate, a.mirror)
    order = numbering(P, T)
    num = {k: i for i, k in enumerate(order, 1)}
    rest = [flip_group(g) if sum(k[1] for k in g) > len(g) / 2 else g for g in groups[1:]]
    loose = [k for g in rest for k in g]
    both = any(k[1] for k in T)
    size = int(np.clip(1500 * max(1, (82 * P.d["px_per_unit"] / 90)), 1500, 2600))
    pic = P.draw(T, size)
    name = lambda i: chr(65 + i) if i < 26 else f"{chr(64 + i // 26)}{chr(65 + i % 26)}"
    letters = {k: name(i) + ("*" if k[1] else "") for i, k in enumerate(loose)}
    if loose:
        # joined sections (a little smaller when there are many), then the single pieces, packed in rows
        ext = lambda g: float(np.ptp(np.column_stack([(z := np.concatenate([P.at(k, g) for k in g])).real, z.imag]), axis=0).max())
        s, x, y, tall, tiles = (size - 20) / ext(T) * (0.75 if len(loose) > 12 else 1), 10, size + 90, 0, []
        for g in rest:
            w = min(size - 20, int(ext(g) * s) + 24)
            t = P.draw(g, w)
            d = ImageDraw.Draw(t)
            for k in g:
                p = P.to_screen(P.inner_point(k, g))
                tag(d, (p.real, p.imag), letters[k], RED, 17)
            ink = (np.asarray(t) < 250).any(2)
            r, c = np.nonzero(ink.any(1))[0], np.nonzero(ink.any(0))[0]
            t = t.crop((max(c[0] - 8, 0), max(r[0] - 8, 0), min(c[-1] + 8, w), min(r[-1] + 8, w)))
            w = t.width
            if x + w > size:
                x, y, tall = 10, y + tall + 10, 0
            tiles.append((t, x, y))
            x, tall = x + w + 6, max(tall, t.height)
        o = Image.new("RGB", (size, y + tall + 20), "white")
        o.paste(pic, (0, 0))
        note = f"{len(T)} placed, {len(loose)} not placed yet" + ("  (* = turned over)" if any(k[1] for k in loose) else "")
        ImageDraw.Draw(o).text((size / 2, size + 40), note, fill="#222", font=font(40), anchor="mm")
        for t, x, y in tiles:
            o.paste(t, (x, y))
        pic = o
    names = ("puzzle_progress.png", "puzzle_solved.png")
    if os.path.exists(old := os.path.join(a.out, names[bool(loose)])):
        os.remove(old)              # don't leave an outdated picture next to the new one
    pic.save(os.path.join(a.out, names[not loose]))
    img = P.draw(T, size)
    d, r = ImageDraw.Draw(img), max(15, int(size / np.sqrt(len(P.ids)) * 0.11))
    for k in order:
        p = P.to_screen(P.inner_point(k, T))
        tag(d, (p.real, p.imag), num[k], ORANGE if k[1] else BLUE, r)
    legend(img, both).save(os.path.join(a.out, "puzzle_numbered_layout.png"))
    al = np.concatenate(list(P.d["contours"].values()))
    m = 40 * P.d["px_per_unit"]
    x0, y0 = int(max(al.real.min() - m, 0)), int(max(al.imag.min() - m, 0))
    x1, y1 = int(min(al.real.max() + m, P.im.shape[1])), int(min(al.imag.max() + m, P.im.shape[0]))
    s = float(np.clip(2300 / max(x1 - x0, y1 - y0), 0.5, 3))
    img = Image.fromarray(cv2.resize(P.im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA))
    d, r = ImageDraw.Draw(img), max(13, int(82 * P.d["px_per_unit"] * s * 0.2))
    one = {(i, 0): (1 + 0j, 0j) for i in P.ids}
    for k in order + loose:
        p = P.photo(np.array([P.inner_point((k[0], 0), one)]))[0]
        col = RED if k in letters else ORANGE if k[1] else BLUE
        tag(d, ((p.real - x0) * s, (p.imag - y0) * s), letters.get(k, num.get(k)), col, r)
    legend(img, both).save(os.path.join(a.out, "puzzle_piece_finder.png"))
    print(f"{len(T)} placed ({sum(k[1] for k in T)} to turn over), {len(loose)} loose. Files in {a.out}")
    if both and sum(k[1] for k in T):
        print("Check a few 'turn over' pieces by eye: the mirror image in the layout must differ from the photo.")


if __name__ == "__main__":
    main()
