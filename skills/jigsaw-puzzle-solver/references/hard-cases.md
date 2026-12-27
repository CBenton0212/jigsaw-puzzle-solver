# Hard cases

Read the part you need: [small or blurry pieces](#small-or-blurry-pieces) · [two photos](#two-photos) · [solver stalls](#solver-stalls) · [repeating pictures](#repeating-pictures) · [how joins are scored](#how-joins-are-scored) · [what to expect](#what-to-expect) · [testing a change](#testing-a-change)

## Small or blurry pieces

Below about 90 px per piece, edges blur by a pixel or two, which is as large as the difference between a right and a wrong neighbour. Shape alone stops being enough.

- Ask for a larger photo first. Two or three closer photos also help, but the scripts use one photo at a time, so treat them as in "Two photos".
- Draw bad outlines by hand with `poly`, using `--zoom`.
- Run `auto`, keep only groups that look right, and add pieces one at a time with `try`, judging by the picture on the sheet.
- Tell the person early that the result may be partial.

## Two photos

A box photo and a spread-out photo of the same pieces are two independent readings.

- Solve from the sharper one. Use the other to check: a join that fits well in both is very likely right.
- Match pieces between photos by outline, trying the mirror image too. Someone who moves the pieces may turn some over.
- When making the turn-over list, compare with the photo the person will use as the piece finder. A piece turned between photos otherwise gets the wrong marker.

## Solver stalls

Work through these in order:

1. Look at the check images again. One missed shadow or merged piece is the usual cause.
2. Check the border: every border piece needs a yellow edge, no inside piece may have one. The border is a shared circle or four straight lines, so one false edge blocks good joins.
3. Look at the smaller groups in `layout.png`. Two groups that clearly belong together point to a wrong piece on the facing edge. `remove` it and run `auto` again.
4. `keep` the sound core and run `auto` again. Wrong pieces placed early block the right ones, and nothing gets past them until they are out.
5. `calibrate` after a good core of about 15 pieces. Tilt spreads over distance: joins fit, yet a ring of pieces won't close.

If the group keeps growing while overlaps rise, stop and go back. That growth is not progress.

## Repeating pictures

In busy, repeating art many wrong neighbours also match in colour. Expect more false joins among the weaker ones. Trust shape and closed corners first, and judge larger things that cross several pieces, such as a planet, a face, lettering or a long line.

## How joins are scored

Each join gets log-odds from: average distance between the facing edges, contact length, colour difference relative to how varied the colours are, how well the colour pattern along the seam agrees, and how curvy the seam is (a straight seam proves little). The weights were learned from about 40,000 candidate joins with known answers. A new piece also gains from every further seam it closes, gains when no rival wants the same edge, and pays for gaps and overlaps. In `solve.py` lower totals are better; around -1.2 a join was right about 93% of the time on sharp photos, less on blurry ones.

Things that mattered most when this was built:

- trace the edge at the half-way colour between piece and board; an outline 1% too large breaks large assemblies
- correct brightness per piece before comparing colours
- correct tilt before trusting fit
- test both sides of every piece when pieces can be turned over
- prefer joins with no rival over joins with a high score

## What to expect

Measured while building this, one run of `auto` each unless noted:

| Puzzle | Placed by one `auto` | Of those, right | After `holes`/`accept` |
|---|---|---|---|
| Round, 74 pieces, not used while building | 72 | 72 | 74 of 74 right |
| Round, 45 pieces, not used while building; two touching pieces needed one `cut` | 42 | 42 | 45 of 45 right |
| Rectangle, 49 pieces | 48 | 48 | 49 of 49 right |
| Rectangle, 49 pieces, very repetitive picture | 45 | 45 | 49 of 49 right |
| Round, 61 pieces | 61 | 61 | complete |
| Round, 74 pieces cut out as 77 parts, because pale areas split off | 75 parts | 75 | 2 scraps left over |
| Rectangle, pale picture on a pale board | 36 of 68 cut-outs | 36 | not continued |
| Real 82-piece double-sided wooden puzzle, small phone photo, outlines corrected by hand | 48 | 76 of 80 joins | not continued with these scripts |

All but the last are made-up puzzles from `make_test_puzzle.py`, which are cleaner than life.

So sharp photos mostly solve themselves, a board the colour of the picture costs a lot, and a real phone photo needs the hand loop. The 82-piece puzzle was finished in the end, by an earlier hand-driven version of this method with many rounds of looking and correcting. Plan for that, and tell the person it takes a while.

## Testing a change

```
python scripts/make_test_puzzle.py TEST --shape circle --pieces 60 --px 90
python scripts/segment.py TEST/photo.jpg TEST/w
python scripts/solve.py TEST/w auto
python scripts/make_test_puzzle.py TEST --grade TEST/w
```

This makes a scattered puzzle with a known answer and counts how many placed pieces are right.
