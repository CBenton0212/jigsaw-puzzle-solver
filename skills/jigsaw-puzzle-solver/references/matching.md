# Matching and assembling

Outlines are lists of complex numbers, one point every 2 units (see `cutting-out.md`). A placed piece is a rotation `u` of length 1 and a shift `t`, so a point `z` goes to `z*u + t`. A group is a set of placed pieces.

## Find candidate joins

Compare fixed-length stretches of outline: 38, 56 and 78 points. For a stretch of one piece, the matching stretch of its neighbour runs the other way. With both stretches centred on zero, the best rotation and the fit come from one inner product, so all stretch pairs of two pieces are a single matrix product:

```python
ip = np.conj(A) @ B[:, ::-1].T                      # A, B: one centred stretch per row
rms = np.sqrt((sumsqA[:, None] + sumsqB[None] - 2*abs(ip)).clip(0) / L)
rotation = np.exp(-1j * np.angle(ip))               # turns B onto A
```

Do the same with the edge colours for the colour distance `cd` and the pattern correlation `corr`. Rank stretch pairs by

```python
rank = 3.2*rms + 0.62*cd/(1 + sd/15) - 2.2*corr - 0.18*min(bend, 10) - L/10   # lower is better
```

`sd` is how much the colour varies along the stretch. `bend` is the spread of the stretch across its main direction. Ignore pairs with `rms` over 3.2, `bend` under 4 (a straight edge fits anything), or more than 40% border points. Take the best 6 per pair of pieces and per side, blocking out about 9 points around each one taken.

Then slide each candidate into place: match points closer than 5 units, solve for the rotation and shift, and repeat 6 times.

## Score a placed join

Take the points of the two outlines that lie within 4.4 units of each other. You need at least 13. Measure:

- `fit`: root mean square distance after the best small rotation and shift
- `L`: contact length in units
- `cc`: average colour distance between the paired points (a plain average, not root mean square, or true joins score too low)
- `sd`: colour variation along the seam
- `corr`: correlation of the colour pattern along the seam
- `bend`: as above

```python
logodds = -3.5*fit*0.95/max(noise, 0.95) + 1.9*min(L, 170)/40 - 3.6*cc/(1 + sd/15)/5 + 1.7*corr + 0.7*min(bend, 10)/5 + 0.6
```

These weights were learned from about 40,000 candidate joins with known answers. Above +1.2, a join was right about 93% of the time on sharp photos. `noise` is the median `fit` of the most convincing joins in this photo. Start with 0.95 and measure it after the calibration below. In blurry photos it makes shape count less and colour more.

## Score a group next to a group

Add up the evidence of all seams between them:

- The best seam counts in full.
- Every further seam adds `clip(logodds - 1.9*min(L, 170)/40 + 9, -4, 4) * min(1, L/70)`. A second seam that also fits is unlikely to be luck, so closed corners win.
- Charge overlap: `max(0, overlap area - 1.6*contact)/60`.
- Charge slivers: `max(0, length 3.6 to 9 units apart - 0.12*contact)/30`.
- Refuse it when the contact is under 40 units, or two pieces overlap by more than `3.2*L + 160`, or two pieces without a seam overlap by more than 200.
- Refuse it when it breaks a border rule.

**Border rules.** Nothing may lie just outside a border edge. On a round puzzle, all border edges share one circle: compare the centres they imply, and allow about `10 + 1000/edge length` units. On a rectangle, all border edges run in the same two directions to within about `6 + 130/edge length` degrees, and each is a wall: no piece may lie beyond its line anywhere in the puzzle.

**Rivals.** Collect the candidates of all pairs before joining anything. For each one, find its best rival, meaning another candidate that uses more than about a third of the same outline stretch. Add `0.6*clip(own evidence - rival evidence, -2, 3) - 0.6` to its evidence, counting a missing rival as far behind. A fair join that nobody competes with is safer than a good one with a close rival.

## Correct the camera tilt

Do this before the first join. Pieces further from the camera look smaller, and without the correction groups bend as they grow.

Model the flat position as `X / (1 + kx*x + ky*y)` followed by a small stretch, with `X` measured from the middle of the photo, plus one number for outlines that are uniformly too large or small. That is five numbers. Take the best candidates of all single-piece pairs, about 14 per piece. True joins all improve under the same correction and false ones don't, so:

1. Minimise the sum of `e / (e + 0.49)` over the candidates, where `e` is the mean squared misfit after the best rotation and shift. This ignores the false ones by itself.
2. Start from a coarse grid over the two tilt numbers, up to 10% across the photo, then refine all five with Nelder-Mead.
3. Rebuild the outlines, match the points again, and repeat until the number of snug candidates stops growing. Keep a step only if it improves that number.

Typical tilt is 0 to 3%. Measure `noise` now. Up to about 1.2 is a good photo, over 1.5 is a hard one. Calibrate again once about 15 pieces are joined, this time from the joins themselves.

## Grow the groups

1. Find candidates between all pairs of groups. Cache them, since most pairs don't change between rounds. For a group, use the outline of its merged shape, including the edges of any holes in it, and take colours and border flags from the nearest piece point.
2. Take the best join above the threshold, then others in the same round that touch neither group.
3. Settle the new group.
4. Repeat until nothing passes, then lower the threshold.

Thresholds for the evidence: first +1.2, then 0, -0.8 and -1.6. The low ones are safe only because of the credit for having no rival.

**Settle.** Move all pieces of a group together by least squares. Pair up facing points within 9, then 7, then 6 units whose normals oppose each other, skip border points, and minimise the distances with a soft L1 loss at scale 2. On a round puzzle, also pull border points onto one shared circle.

**Long joins.** Two big groups are each bent by a hair, so a long true join is never quite flush. When the contact is over 300 units, settle first and score afterwards.

**One bad piece must not veto a big join.** If two groups fit along a long edge but one or two pieces clash, join them and set those pieces free.

**Second look.** After each pass, score every piece against the rest of its group and free those with evidence under about -1.5. When growth stops, split groups at their weakest place, free the weaker side, and grow again. Keep the result only if the total evidence went up. Early mistakes are the main thing that stops good groups from joining.

## Checkpoints

| After | You should see | If not |
|---|---|---|
| Candidates for single pieces | The top 20, drawn side by side, are mostly convincing | Outlines, direction of travel, or mirrored pieces are wrong |
| Tilt correction | More snug candidates than before | Points were not matched again after the change |
| First strict pass | Many groups of 2 to 5, no visible gaps | Threshold too low, or colours not evened out |
| Middle passes | Groups merge, and border pieces form one curve or line | Look for a false border flag |
| End | One main group, few leftovers | Finish by hand |
