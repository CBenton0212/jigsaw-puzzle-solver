#!/usr/bin/env python3
"""Put the pieces together. State lives in WORK/layout.pkl, so every command can be rerun.

  python solve.py WORK auto [--minutes 9]     build as much as possible; rerun to continue
  python solve.py WORK status                 counts, weakest pieces, holes; writes WORK/layout.png
  python solve.py WORK calibrate              correct camera tilt from the joins found so far
  python solve.py WORK try 17 [--near 4]      best places for loose piece/group 17 -> WORK/try.png
  python solve.py WORK holes                  best loose piece for each hole -> WORK/try.png
  python solve.py WORK accept 2 [5 ...]       place option 2 of the last try/holes sheet
  python solve.py WORK remove 8 31            take pieces out again (they become loose)
  python solve.py WORK keep 1 4 9 ...         keep only these in the main group, free the rest
  python solve.py WORK reset
"""
import argparse
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jig import (Puzzle, NEAR, cKDTree, cv2, fill, fit_to, flip_group, font, least_squares, load_layout,
                 move_group, ndi, np, outward, resample, save_layout, windows, xy)
from PIL import Image, ImageDraw
from scipy.optimize import minimize

P = None
FEAT = {}      # outline features per group
CACHE = {}     # candidate joins per pair of groups; cleared when the calibration changes
STRICT = -1.2               # minus log-odds of a join: about 93% right
STEPS = (0.0, 0.8, 1.6)     # later passes, after credit for having no rival


# ---------- matching two groups along their outlines ----------
def outline(T):
    if len(T) == 1:
        k = next(iter(T))
        return [(P.at(k, T), P.C[k], P.E[k])]
    m, o = P.raster(T)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    pts = np.concatenate([P.at(k, T) for k in T])
    col, edge = np.concatenate([P.C[k] for k in T]), np.concatenate([P.E[k] for k in T])
    tr, out = cKDTree(xy(pts)), []
    for c in cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 80:
            continue
        z = c[:, 0, 0] + 1j * c[:, 0, 1] + o
        inner = m[tuple(np.round(xy(z - o)[len(z) // 2][::-1]).astype(int))] == 0
        z = resample(z)
        d, ix = tr.query(xy(z))
        z = np.where(d < 3, pts[ix], z)
        z = ndi.gaussian_filter1d(z.real, 0.8, mode="wrap") + 1j * ndi.gaussian_filter1d(z.imag, 0.8, mode="wrap")
        # a hole's outline must run the other way round, so that its inside is the pieces
        q = np.round(xy(z - 5 * outward(z) - o)).astype(int).clip(0, len(m) - 1)
        if m[q[:, 1], q[:, 0]].mean() < 0.5:
            z, ix = z[::-1], ix[::-1]
        out.append((z, col[ix], edge[ix]))
    return out


def features(T, L):
    key = (frozenset(T), L)
    if key not in FEAT:
        if (key[0], 0) not in FEAT:
            FEAT[key[0], 0] = outline(T)
        parts = []
        for z, c, e in FEAT[key[0], 0]:
            if len(z) < L + 4:
                continue
            w = windows(z, L)
            mu = w.mean(1)
            w = w - mu[:, None]
            q = np.stack([w.real, w.imag], 1)
            bend = np.linalg.eigvalsh(np.einsum("nik,njk->nij", q, q) / L)[:, 0] ** 0.5
            cw = windows(c, L)
            cm = cw.mean(1)
            c0 = (cw - cm[:, None]).astype("float32")
            parts.append((w.astype("complex64"), mu, (abs(w) ** 2).sum(1), bend, c0.reshape(len(w), -1), cm,
                          (c0 ** 2).sum((1, 2)), c0[:, ::-1].reshape(len(w), -1), windows(e, L).mean(1)))
        FEAT[key] = [np.concatenate(p) for p in zip(*parts)] if parts else None
    return FEAT[key]


def candidates(A, B, Ls=(38, 56, 78), keep=6, lim=5.0, rmax=3.2, bend=4.0, top=3, flips=None, refine=True):
    """Best ways to join group B to group A: [(score, moved B, details)]."""
    res = []
    za = np.concatenate([P.at(k, A) for k in A])
    for L in Ls:
        FA = features(A, L)
        for f in (P.sides if flips is None else flips):
            BB = flip_group(B) if f else B
            FB = features(BB, L)
            if FA is None or FB is None:
                continue
            ip = FA[0].conj() @ FB[0][:, ::-1].T
            r = np.sqrt(np.maximum(FA[2][:, None] + FB[2][None] - 2 * abs(ip), 0) / L)
            x = FA[4] @ FB[7].T
            va, vb = FA[6][:, None], FB[6][None]
            cd = np.sqrt(np.maximum((va + vb - 2 * x) / L + ((FA[5][:, None] - FB[5][None]) ** 2).sum(2), 0))
            sd = np.sqrt(np.sqrt(va * vb) / L)      # how much the picture varies along the edge
            s = 3.2 * r + 0.62 * cd / (1 + sd / 15) - 2.2 * x / np.sqrt(va * vb + 1) - 0.18 * np.minimum(FA[3][:, None], 10) - L / 10
            s[(r > rmax) | (FA[3][:, None] < bend) | (FB[3][None] < bend) | (FA[8][:, None] > 0.4) | (FB[8][None] > 0.4)] = 99
            for _ in range(keep):
                i, j = divmod(int(s.argmin()), s.shape[1])
                if s[i, j] > lim:
                    break
                u = np.exp(-1j * np.angle(ip[i, j]))
                B2 = move_group(BB, u, FA[1][i] - FB[1][j] * u)
                s[max(0, i - 9):i + 9, max(0, j - 9):j + 9] = 99
                if refine:
                    B2 = move_group(B2, *fit_to(za, np.concatenate([P.at(k, B2) for k in B2])))
                v = judge_or_evict(A, B2)
                if v:
                    res.append((v[0], B2, v[1:]))
    out = []
    for s, B2, v in unique(res)[:top]:
        # Two big groups are each bent by a hair, so a long true join is never quite flush.
        # Let the pieces settle before judging it.
        if s > STRICT and v[0] > 300 and not v[-1]:
            T = P.settle({**A, **B2}, (10.0, 8.0, 6.0))
            w = P.judge({k: T[k] for k in A}, {k: T[k] for k in B2})
            if w:
                s = min(s, w[0])
        out.append((s, B2, v + (contact_set(A, B2),)))
    return sorted(out, key=lambda q: q[0])


def judge_or_evict(A, B):
    """P.judge, but a few misplaced pieces cannot veto a join that the rest supports strongly:
    they are listed for removal instead. Returns (score, contact, gap, overlap, seams, evicted)."""
    v = P.judge(A, B)
    if v:
        return v + (frozenset(),)
    n = len(A) + len(B)
    if n < 6 or min(len(A), len(B)) < 2:
        return None
    T = {**A, **B}
    d, _ = cKDTree(xy(np.concatenate([P.at(k, A) for k in A]))).query(xy(np.concatenate([P.at(k, B) for k in B])))
    if (d < NEAR).sum() * 2 < 150:
        return None
    sm, _ = P.seams(A, B)
    L = {(q[0], q[1]): (q[3], q[4]) for q in sm}
    clash = [(a, b) for (a, b), (l, o) in L.items() if o > 3.2 * l + 160]
    for a in A:
        for b in B:
            if (a, b) not in L and abs(P.at(a, A).mean() - P.at(b, B).mean()) < 200 and P.overlap(P.at(a, A), P.at(b, B)) > 200:
                clash.append((a, b))
    clash += P.border_clashes(T, list(B))
    good = {}
    for a, b, s, l, o in sm:
        if o <= 3.2 * l + 160:
            good[a], good[b] = good.get(a, 0) + l, good.get(b, 0) + l
    out = set()
    while clash and len(out) <= max(1, 0.15 * n):
        cnt = {}
        for c in clash:
            for k in c:
                if k is not None:
                    cnt[k] = cnt.get(k, 0) + (2 if None in c else 1)
        k = max(cnt, key=lambda k: (cnt[k], -good.get(k, 0), k in (A if len(A) < len(B) else B)))
        out.add(k)
        clash = [c for c in clash if k not in c]
    if clash or len(out) > max(1, 0.15 * n):
        return None
    A2, B2 = ({k: t for k, t in X.items() if k not in out} for X in (A, B))
    if not A2 or not B2:
        return None
    v = P.judge(A2, B2)
    return (v[0] + 1.5 * len(out),) + v[1:] + (frozenset(k[0] for k in out),) if v else None


def contact_set(A, B):
    """Which stretches of which outlines a join uses, to find joins that compete for the same edge."""
    out = set()
    for X, Y in ((A, B), (B, A)):
        tr = cKDTree(xy(np.concatenate([P.at(k, Y) for k in Y])))
        for k in X:
            i = np.nonzero(tr.query(xy(P.at(k, X)), distance_upper_bound=NEAR)[0] < NEAR)[0]
            i = i if k[1] == 0 else len(P.Z[k]) - 1 - i
            out |= {(k[0], int(v) // 6) for v in i}
    return frozenset(out)


def with_margin(opts):
    """Credit joins whose edges nobody else wants, charge joins that have a close rival."""
    opts = sorted(opts, key=lambda o: o[0])[:900]
    use = {}
    for n, o in enumerate(opts):
        for c in o[4]:
            use.setdefault(c, []).append(n)
    out = []
    for n, o in enumerate(opts):
        if o[0] > 4:
            break
        cnt = {}
        for c in o[4]:
            for m in use[c]:
                cnt[m] = cnt.get(m, 0) + 1
        rival = min([opts[m][0] for m, k in cnt.items() if m != n and k > 0.35 * min(len(o[4]), len(opts[m][4]))], default=9.0)
        out.append((o[0] - 0.6 * float(np.clip(rival - o[0], -2, 3)) + 0.6,) + o[1:])
    return sorted(out, key=lambda o: o[0])


def unique(res, dist=9):
    out = []
    for r in sorted(res, key=lambda x: x[0]):
        k = next(iter(r[1]))
        c = P.at(k, r[1]).mean()
        if not any(k in o[1] and abs(P.at(k, o[1]).mean() - c) < dist for o in out):
            out.append(r)
    return out


def _job(a):
    i, j, kw = a
    A, B = G[i], G[j]
    if len(A) < len(B):
        A, B = B, A
    return i, j, A, candidates(A, B, **kw)


# ---------- growing ----------
def grow(groups, stop, seconds, only_main=False, verbose=True, **kw):
    """Join the best-matching pair of groups, over and over."""
    global G, FEAT
    t0 = time.time()
    groups = sorted(groups, key=len, reverse=True)
    while len(groups) > 1 and time.time() - t0 < seconds:
        G = groups
        ids = [signature(g) for g in groups]
        opt = tuple(sorted((k, str(v)) for k, v in kw.items()))
        cache = CACHE.setdefault(opt, {})
        todo = [(i, j, kw) for i in range(len(G)) for j in range(i + 1, len(G))
                if (ids[i], ids[j]) not in cache and (not only_main or i == 0)]
        live = {frozenset(g) for g in groups} | {frozenset(flip_group(g)) for g in groups}
        FEAT = {k: v for k, v in FEAT.items() if k[0] in live}
        for g in groups:
            for f in (g, flip_group(g)):
                for L in kw.get("Ls", (38, 56, 78)):
                    features(f, L)
        if len(todo) > 12:
            with mp.Pool(os.cpu_count()) as pool:
                done = pool.map(_job, todo, chunksize=max(1, len(todo) // 60))
        else:
            done = [_job(t) for t in todo]
        for i, j, A, r in done:
            cache[ids[i], ids[j]] = cache[ids[j], ids[i]] = (A, r)
        opts = []
        for i in range(len(G)):
            for j in range(i + 1, len(G)):
                c = cache.get((ids[i], ids[j]))
                if c:
                    opts += [(r[0], i, j, (c[0], [r]), r[2][-1]) for r in c[1]]
        opts = with_margin(opts)
        used, new = set(), []
        for s, i, j, (A, r), _ in opts:
            # take several independent strong joins per round
            if s > stop or i in used or j in used or (used and s > min(stop, STRICT / 2)):
                continue
            used |= {i, j}
            gone = r[0][2][4]
            T = {k: t for k, t in {**A, **r[0][1]}.items() if k[0] not in gone}
            new += [{(k, 0): (1 + 0j, 0j)} for k in gone]
            if len(T) >= 4:
                T = P.settle(T, (6.0,) if len(T) < 12 else (7.0, 6.0))
            new.append(T)
            if verbose:
                v = r[0][2]
                print(f"{s:6.1f} +{sorted(k[0] for k in r[0][1])[:6]} -> {len(T)} pieces | contact {v[0]} gap {v[1]} "
                      f"overlap {v[2]} | " + " ".join(f"{q[0][0]}-{q[1][0]}" for q in v[3])
                      + (f" | pushed out {sorted(gone)}" if gone else ""), flush=True)
        if not new:
            break
        groups = sorted([g for i, g in enumerate(groups) if i not in used] + new, key=len, reverse=True)
    return groups


def signature(T):
    """Same pieces in the same arrangement give the same key, whatever the position on the table."""
    k0 = min(T)
    T = flip_group(T) if k0[1] else T
    k0 = (k0[0], 0)
    u0, m0 = T[k0][0], P.at(k0, T).mean()
    return frozenset((k, round(((P.at(k, T).mean() - m0) / u0).real / 6), round(((P.at(k, T).mean() - m0) / u0).imag / 6)) for k in T)


def repair(groups, limit=1.5, verbose=True):
    """Free pieces that disagree with their neighbours, and anything cut off by that."""
    out = []
    for T in groups:
        T = dict(T)
        while len(T) > 2:
            s = P.piece_scores(T)
            if s[0][0] < limit:
                break
            if verbose:
                print(f"freeing {s[0][1][0]} (disagrees with its neighbours, {s[0][0]:.1f})")
            out.append({s[0][1]: (1 + 0j, 0j)})
            T.pop(s[0][1])
        out += pieces_of(T)
    return sorted(out, key=len, reverse=True)


def evidence(groups):
    """Total support for a set of groups: higher is better. Used to keep or undo a rework."""
    e = 0.0
    for T in groups:
        if len(T) > 1:
            sm, ov = [], 0
            ks = list(T)
            for i, k in enumerate(ks[1:], 1):
                q, o = P.seams({j: T[j] for j in ks[:i]}, {k: T[k]})
                sm += q
                ov += o
            e += sum((q[2] - 1.9 * min(q[3], 170) / 40 + 9.0) * q[3] / 100 for q in sm) - max(0, ov - 1.6 * sum(q[3] for q in sm)) / 80
    return e


def weakest_cut(T):
    """Split a group in two where the least evidence holds it together (Stoer-Wagner minimum cut)."""
    ks = list(T)
    n = len(ks)
    W = np.zeros((n, n))
    for i in range(n):
        sm, _ = P.seams({k: T[k] for k in ks[:i]}, {ks[i]: T[ks[i]]})
        for q in sm:
            j = ks.index(q[0])
            W[i, j] = W[j, i] = max(0.05, q[2] + 6)
    parts, alive, best = [[i] for i in range(n)], list(range(n)), (np.inf, None)
    while len(alive) > 1:
        w, order = W[alive[0], alive].copy(), [0]
        w[0] = -1
        while len(order) < len(alive):
            j = int(w.argmax())
            c = w[j]
            order.append(j)
            w += W[alive[j], alive]
            w[order] = -1
        s, t = alive[order[-2]], alive[order[-1]]
        if c < best[0]:
            best = (c, list(parts[t]))
        parts[s] += parts[t]
        W[s] += W[t]
        W[:, s] = W[s]
        W[s, s] = 0
        alive.remove(t)
    side = {ks[i] for i in best[1]}
    return {k: v for k, v in T.items() if k in side}, {k: v for k, v in T.items() if k not in side}


def split_weak(groups, limit, verbose=True):
    todo, out = list(groups), []
    while todo:
        T = todo.pop()
        if len(T) < 3:
            out.append(T)
            continue
        A, B = weakest_cut(T)
        A, B = sorted((A, B), key=len)
        v = P.judge(B, A)
        if v is None or v[0] > limit:
            if verbose:
                print(f"doubting {sorted(k[0] for k in A)[:8]} next to {sorted({q[0][0] for q in v[4]}) if v else '?'}"
                      + (f" ({v[0]:.1f})" if v else ""))
            todo += pieces_of(A) + pieces_of(B)
        else:
            out.append(T)
    return out


def rework(groups, limit, seconds):
    """Undo doubtful joins, then regrow. Early mistakes are the main thing that keeps good groups
    from joining, and with more of the puzzle in place the right spot usually wins the second time."""
    new = split_weak(groups, limit)
    if len(new) == len(groups):
        return groups
    return repair(grow(new, STEPS[-1], seconds))


def pieces_of(T):
    """Split a layout into groups that are really connected."""
    ks, left, out = list(T), set(T), []
    trees = {k: cKDTree(xy(P.at(k, T))) for k in ks}
    link = {k: [j for j in ks if j != k and abs(P.at(j, T).mean() - P.at(k, T).mean()) < 260
                and (trees[k].query(xy(P.at(j, T)))[0] < 6).sum() > 12] for k in ks}
    while left:
        st, seen = [left.pop()], set()
        while st:
            k = st.pop()
            seen.add(k)
            for j in link[k]:
                if j in left:
                    left.discard(j)
                    st.append(j)
        out.append({k: T[k] for k in ks if k in seen})
    return out


def calibrate(groups, verbose=True, rounds=7):
    """Correct camera tilt (far pieces look smaller) and any constant error in outline size.
    With few joins so far it uses the best single-pair candidates: true ones all improve under
    the same correction, false ones do not, so a robust fit finds it without knowing which is which."""
    joined = [T for T in groups if len(T) > 1]
    pairs = [({a: T[a]}, {b: T[b]}) for T in joined for a, b, _, _ in P.facing(T, 5.5)]
    known = len(pairs) >= 0.5 * len(P.ids)
    if not known:
        pairs = [(A, B) for _, A, B, _ in all_pairs(groups, top=2)[:14 * len(P.ids)]
                 if len(A) == len(B) == 1]
    if len(pairs) < 12:
        print("Not enough material to calibrate.")
        return groups
    H = max(abs(P.flat(np.concatenate(list(P.d["contours"].values())), [0, 0, 0, 0])))
    S = np.array([0.01 / H, 0.01 / H, 0.01, 0.01, 1.0])

    def facing():
        F = []
        for n, (A, B) in enumerate(pairs):
            (a, ta), (b, tb) = *A.items(), *B.items()
            B = move_group(B, *fit_to(P.at(a, A), P.at(b, B), 4, 5.0))
            pairs[n] = (A, B)
            f = P.facing({**A, **B}, 5.5)
            if f and len(f[0][2]) >= 14:
                _, _, i, j = f[0]
                F.append((raw(a)[i], raw(b)[j], a[1], b[1], P.N[a][i], P.N[b][j]))
        return F

    def err(q, F):
        q, o = q * S, []
        for za, zb, fa, fb, na, nb in F:
            a, b = P.flat(za, q[:4]), P.flat(zb, q[:4])
            a, b = (a.conj() if fa else a) - q[4] * na, (b.conj() if fb else b) - q[4] * nb
            a, b = a - a.mean(), b - b.mean()
            h = (b.conj() * a).sum()
            o.append((abs(a - b * h / abs(h)) ** 2).mean())
        return np.array(o)

    def use(q, inset, state, was):
        """Switch to a correction; keep every piece where it was, since the correction shifts its outline."""
        P.d["persp"], P.d["inset"] = [float(v) for v in (q * S)[:4]], float(np.clip(inset, -2, 2))
        P.build()
        pin = lambda T: {k: (u, t + u * (was[k] - P.Z[k].mean())) for k, (u, t) in T.items()}
        return [tuple(pin(T) for T in g) for g in state]

    # number of snug fits, counting better ones more; compared after re-matching the outlines
    snug = lambda q, F: float((1 / (1 + (err(q, F) / 0.5) ** 2)).sum())
    q, inset = np.r_[P.d["persp"], 0.0] / S, P.d["inset"]
    F = facing()
    means = lambda: {k: z.mean() for k, z in P.Z.items()}
    was0 = means()
    best = start = (snug(q, F), q, inset, list(pairs), was0)
    more = 1.0
    for r in range(rounds):
        cost = lambda v: (lambda e: (e / (e + 0.49)).sum() + 0.02 * abs(v).sum())(err(v, F))
        x0 = best[1]
        if r == 0 and not known:
            x0 = np.array(min((cost(np.r_[x, y, x0[2:]]), x, y) for x in range(-10, 11, 2) for y in range(-10, 11, 2))[1:] + tuple(x0[2:]))
        n = minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=200, xatol=0.03, fatol=0.02,
                     initial_simplex=x0 + np.vstack([np.zeros(5), np.diag([1.5, 1.5, 0.5, 0.5, 0.3])]))).x
        # matched points lag behind the true correction, so try going a bit further too
        got = []
        for m in (1.0 + more, 1.0):
            v = np.r_[best[1][:4] + m * (n[:4] - best[1][:4]), 0.0]
            pairs[:] = use(v, best[2] + n[4], best[3], best[4])
            f = facing()
            got.append((snug(v, f), v, P.d["inset"], list(pairs), means(), f))
        got = max(got, key=lambda g: g[0])
        if got[0] <= best[0] * 1.002:
            break
        step = abs(got[1] - best[1]).max()
        best, F = got[:5], got[5]
        if step < 0.1:
            break
    groups = [g for (g,) in use(best[1], best[2], [(T,) for T in groups], was0)]
    if not known:
        # how snugly do the most convincing joins fit in this photo?
        t = sorted((q for A, B in pairs for q in P.seams(A, B)[0]), key=lambda q: -q[2])[:max(12, len(P.ids) // 2)]
        P.d["noise"] = float(np.median([P.seam(a, P.at(a, A), b, P.at(b, B))[2] for q in t for A, B in pairs
                                        if q[0] in A and q[1] in B for a, b in [q[:2]]]))
    P.save()
    FEAT.clear()
    CACHE.clear()
    if verbose:
        q = best[1]
        print(f"calibrated on {len(pairs)} {'joins' if known else 'candidate joins'}: tilt {q[0]:.1f}% / {q[1]:.1f}%, "
              f"outline size {-P.d['inset']:+.2f}; fit quality {start[0]:.0f} -> {best[0]:.0f}; "
              f"photo noise {P.d.get('noise', 0.95):.2f} (under 1.1 is good, over 1.5 is hard)")
    return [P.settle(T) if len(T) > 1 else T for T in groups]


def all_pairs(groups, **kw):
    """Best candidate joins between every two groups, best first: [(score, A, moved B, details)]."""
    global G
    G = groups
    for g in groups:
        for f in (g, flip_group(g)):
            for L in kw.get("Ls", (38, 56, 78)):
                features(f, L)
    todo = [(i, j, kw) for i in range(len(G)) for j in range(i + 1, len(G))]
    with mp.Pool(os.cpu_count()) as pool:
        done = pool.map(_job, todo, chunksize=max(1, len(todo) // 60))
    return sorted([(r[0], A, r[1], r[2]) for _, _, A, rs in done for r in rs], key=lambda r: r[0])


def raw(k):
    z = P.photo(P.Z[k[0], 0])
    return z[::-1] if k[1] else z


def auto(groups, seconds):
    t0 = time.time()
    left = lambda: seconds - (time.time() - t0)
    n = len(P.ids)
    stage = P.d.get("stage", 0)
    if stage == 0:
        groups = calibrate(groups)
        print("== strict pass")
        groups = grow(groups, STRICT, left())
        if left() > 0:
            groups = calibrate(groups)
            P.d["stage"] = stage = 1
            P.save()
            save_layout(P.work, groups)
    for stop in STEPS:
        if left() < 5 or len(groups) == 1:
            break
        print(f"== pass with threshold {stop}")
        for lap in range(3):
            before = sorted(map(len, groups))
            groups = repair(grow(groups, stop, left()))
            save_layout(P.work, groups)
            if left() > 20 and stop == 0 and lap == 0:
                groups = calibrate(groups)
            if sorted(map(len, groups)) == before or left() < 5:
                break
    for limit in (-2.0, -3.5, -5.0):
        if left() < 30 or len(groups) == 1:
            break
        print(f"== second look, doubting joins weaker than {limit}")
        e0, new = evidence(groups), rework(groups, limit, left())
        e1 = evidence(new)
        print(f"   support {e0:.0f} -> {e1:.0f}" + ("" if e1 > e0 else ", keeping the earlier version"))
        if e1 > e0:
            groups = new
            save_layout(P.work, groups)
    if left() > 5 and 1 < len(groups) and len(groups[0]) > 0.3 * n:
        print("== loose pass, main group only")
        groups = grow(groups, STEPS[-1], left(), only_main=True, Ls=(28, 44, 64), keep=10, lim=9.0, rmax=3.6, bend=2.5)
        groups = repair(groups, 2.5)
    if left() < 5:
        print("Time is up; run auto again to continue.")
    return groups


# ---------- inspection ----------
def sheet(opts, path, main):
    z, cols = 380, 4
    img = Image.new("RGB", (cols * z, max(1, -(-len(opts) // cols)) * z), "white")
    d = ImageDraw.Draw(img)
    for i, (s, B, v) in enumerate(opts):
        T = {**main, **B}
        c = np.mean([P.at(k, T).mean() for k in B])
        near = {k: t for k, t in T.items() if abs(P.at(k, T).mean() - c) < 230}
        img.paste(P.draw(near, z - 6, 13, window=(c, 150)), (i % cols * z, i // cols * z))
        d.text((i % cols * z + 6, i // cols * z + 4), f"{i}: {','.join(str(k[0]) for k in B)}  {s:.1f}", fill="red",
               font=font(20), stroke_width=3, stroke_fill="white")
    img.save(path)


def by_shape(T, B, hole, step=5, keep=12):
    """Ways to lay group B over a hole, by shape alone: covers the hole, overlaps little."""
    area, _, m, o = hole
    occ, o2 = P.raster(T)
    S = len(m)
    f = 0.5
    W = np.where(m, 1.0, -1.0).astype("float32")
    W = cv2.resize(W, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    n = W.shape[0]
    F, out = np.fft.rfft2(W), []
    for fl in P.sides:
        BB = flip_group(B) if fl else B
        pts = np.concatenate([P.at(k, BB) for k in BB])
        c = (pts.real.min() + pts.real.max()) / 2 + 0.5j * (pts.imag.min() + pts.imag.max())
        mid = o + S / 2 * (1 + 1j)
        for a in range(0, 360, step):
            u = np.exp(1j * math.radians(a))
            B2 = move_group(BB, u, mid - c * u)
            q = np.zeros((S, S), "uint8")
            for k in B2:
                q |= fill(P.at(k, B2), o, S)
            g = np.fft.irfft2(F * np.conj(np.fft.rfft2(cv2.resize(q.astype("float32"), (n, n), interpolation=cv2.INTER_AREA))), s=(n, n))
            y, x = np.unravel_index(g.argmax(), g.shape)
            t = ((x + n // 2) % n - n // 2 + 1j * ((y + n // 2) % n - n // 2)) / f
            ar = q.sum()
            out.append(((g[y, x] / f / f + ar) / 2 / ar, move_group(B2, 1, t)))
    out.sort(key=lambda r: -r[0])
    sel = []
    for s, B2 in out:
        k = next(iter(B2))
        if not any(k in p[1] and abs(P.at(k, p[1]).mean() - P.at(k, B2).mean()) < 14 and abs(p[1][k][0] - B2[k][0]) < 0.3 for p in sel):
            sel.append((s, B2))
        if len(sel) >= keep:
            break
    return sel


def _settled(a):
    """Score a trial by letting the whole layout settle around it: a small overlap that the
    neighbours can absorb is fine, a wrong shape is not."""
    main, inside, B = a
    near = {k: v for k, v in main.items() if abs(P.at(k, main).mean() - np.mean([P.at(j, B).mean() for j in B])) < 330}
    T = P.settle({**near, **B}, (14.0, 10.0, 7.0, 6.0))
    B2, rest = {k: T[k] for k in B}, {k: T[k] for k in near}
    sm, ov = P.seams(rest, B2)
    if not sm:
        return None
    v = P.judge(rest, B2, border=False)
    odd = [k[0] for c in P.border_clashes(T, list(B)) for k in c if k]
    L = sum(q[3] for q in sm)
    free = sum(int((~P.E[k]).sum() * 2) for k in B)
    s = (v[0] if v else 6 + ov / 200) - 6 * min(L / free, 1) + (3 if odd else 0)
    return s, B, (L, 0, ov, sm, sorted(set(odd)))


def report(opts):
    for i, (s, B, v) in enumerate(opts):
        print(f"{i:3d}: {','.join(str(k[0]) + (chr(39) if k[1] else '') for k in B):12s} {s:5.1f}  contact {v[0]} overlap {v[2]}  touches "
              + " ".join(f"{q[0][0]}({q[2]:.1f})" for q in v[3])
              + (f"  ! breaks the border rule with {v[4]}: wrong place, or one of these is not a border piece (not_rim)" if v[4] else ""))


def trial(groups, which, near=None, top=12):
    main = groups[0]
    B = next((g for g in groups[1:] if any(k[0] == which for k in g)), None)
    if B is None:
        sys.exit(f"Piece {which} is already in the main group. Use remove first.")
    res = candidates(main, B, (24, 36, 54, 76), keep=14, lim=12.0, rmax=4.0, bend=2.0, top=60)
    jobs = [(main, 0, r[1]) for r in res[:24]]
    for h in P.holes(main)[:8]:
        jobs += [(main, 0, x[1]) for x in by_shape(main, B, h, keep=4) if x[0] > 0.55]
    with mp.Pool(os.cpu_count()) as pool:
        res = [r for r in pool.map(_settled, jobs, chunksize=1) if r]
    res = unique(res)
    if near is not None:
        res = [r for r in res if any(q[0][0] == near for q in r[2][3])]
    return res[:top]


def fill_holes(groups, top=4):
    main, loose, out = groups[0], groups[1:], []
    for h in P.holes(main)[:6]:
        jobs = []
        for B in loose:
            if sum(P.area[k[0]] for k in B) < 2.2 * h[0]:
                jobs += [(main, 0, x[1]) for x in by_shape(main, B, h, keep=4) if x[0] > 0.5]
        with mp.Pool(os.cpu_count()) as pool:
            r = unique([r for r in pool.map(_settled, jobs, chunksize=1) if r])
        print(f"hole of {h[0]} units: loose groups' areas " + ", ".join(f"{','.join(str(k[0]) for k in B)}={sum(P.area[k[0]] for k in B):.0f}" for B in loose[:12]))
        out += r[:top]
    return out


def status(groups):
    main = groups[0]
    print(f"{len(main)} of {len(P.ids)} pieces in the main group; other groups: "
          f"{[sorted(k[0] for k in g) for g in groups[1:] if len(g) > 1]}; loose: {sorted(next(iter(g))[0] for g in groups[1:] if len(g) == 1)}")
    if len(main) < 2:
        return
    s = P.piece_scores(main)
    print("weakest in main (score, piece, share of outline touching):", [(round(float(q[0]), 1), q[1][0], round(float(q[2]), 2)) for q in s[:8]])
    print("holes (area; a piece is about %d):" % np.median(list(P.area.values())), [h[0] for h in P.holes(main)])
    print("worst overlaps:", sorted([(int(q[4]), q[0][0], q[1][0]) for x in s for q in x[4] if q[4] > 250], reverse=True)[:8:2])
    z = 1500
    img = P.draw(main, z, 15)
    others = [g for g in groups[1:]]
    if others:
        c = 150
        w = Image.new("RGB", (z, z + -(-len(others) // 10) * c), "white")
        w.paste(img, (0, 0))
        for i, g in enumerate(others):
            w.paste(P.draw(g, c - 6, 13), (i % 10 * c, z + i // 10 * c))
        img = w
    img.save(os.path.join(P.work, "layout.png"))
    print("wrote", os.path.join(P.work, "layout.png"))


def main():
    global P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("cmd", choices=["auto", "status", "calibrate", "try", "holes", "accept", "remove", "keep", "reset"])
    ap.add_argument("n", nargs="*", type=int)
    ap.add_argument("--near", type=int)
    ap.add_argument("--minutes", type=float, default=9)
    a = ap.parse_args()
    P = Puzzle(a.work)
    single = lambda i: {(i, 0): (1 + 0j, 0j)}
    groups = load_layout(a.work)
    if a.cmd == "reset" or not groups:
        groups = [single(i) for i in P.ids]
        P.d["stage"] = 0
        P.save()
    pick = os.path.join(a.work, "try.pkl")
    if a.cmd == "auto":
        groups = auto(groups, a.minutes * 60)
    elif a.cmd == "calibrate":
        groups = calibrate(groups)
    elif a.cmd in ("try", "holes"):
        opts = trial(groups, a.n[0], a.near) if a.cmd == "try" else fill_holes(groups)
        report(opts)
        sheet(opts, os.path.join(a.work, "try.png"), groups[0])
        pickle.dump(opts, open(pick, "wb"))
        print("wrote", os.path.join(a.work, "try.png"))
        return
    elif a.cmd == "accept":
        opts = pickle.load(open(pick, "rb"))
        for i in a.n:
            B = opts[i][1]
            ids = {k[0] for k in B}
            groups = [{**groups[0], **B}] + [g for g in groups[1:] if not ids & {k[0] for k in g}]
        groups[0] = P.settle(groups[0], (14.0, 11.0, 9.0, 7.0, 6.0))
    elif a.cmd in ("remove", "keep"):
        m = groups[0]
        out = [k for k in m if (k[0] in a.n) == (a.cmd == "remove")]
        for k in out:
            m.pop(k)
        groups = groups[1:] + [single(k[0]) for k in out] + ([P.settle(m)] if m else [])
    groups = save_layout(a.work, groups)
    status(groups)


if __name__ == "__main__":
    try:
        main()
        sys.stdout.flush()
    except BrokenPipeError:      # output cut short by "| head"; the state is already saved
        os._exit(0)
