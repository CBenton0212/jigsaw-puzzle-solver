---
name: jigsaw-puzzle-solver
description: Puts a real jigsaw puzzle together from a photo of its loose pieces, without needing the picture on the box, and shows the finished puzzle, a numbered layout, a piece finder drawn on the photo and an optional assembly video. Use this whenever someone shares a photo of puzzle pieces, or asks to solve, assemble, finish or put together a jigsaw, asks which pieces fit together or where a piece goes, mentions flipped or double-sided wooden puzzle pieces, or wants an animation of pieces moving into place, even if they only say "can you solve this?" or "give it your best shot". Not for crosswords, sudoku, sliding puzzles or making new puzzles.
---

# Jigsaw puzzle solver

Work from a photo of the loose pieces to a finished layout the person can build by hand. The scripts cut out the pieces, compare every edge with every other edge by shape and colour, and grow the assembly from its surest joins. Your part is the judgement: getting a usable photo, checking the outlines, looking at the results, and saying honestly how sure you are.

Needs Python with `opencv-python-headless`, `numpy`, `scipy`, `pillow`, and `ffmpeg` for the video. Run the scripts from this skill's `scripts/` folder; `WORK` is any folder you choose for the saved state.

## 1. Get a photo that can be solved

The photo decides the outcome more than anything else. Look at it first. It is good enough when:

- every piece lies flat, apart from the others, none overlapping or cut off by the frame
- the board underneath is plain and a different colour from the pieces
- the light is even, and the camera points straight down
- each piece is about 90 pixels across or more in the file you received

Chat apps shrink photos, so check the real pixel size. If pieces are still in the box, touching, or small, say so early and ask for a better photo in one short message that lists the points above, and suggest sending the original as a file. Start on the poor photo meanwhile if they want a best shot, but tell them what it limits.

Ask, or work out, two things:

- **Are the pieces printed on both sides?** Many wooden puzzles are, with a mirror image on the back, so some pieces may lie wrong side up. Use `--sides 2` for those, or if you can't tell. Ordinary cardboard puzzles with a plain back use `--sides 1`, which is faster and more reliable. Don't tell the person that no pieces are flipped unless mirrored pieces were actually tried.
- **Do they want a reference picture used?** It helps, but many people want to see it solved without one. If they say no, don't ask again.

## 2. Cut out the pieces, then check them by eye

```
python scripts/segment.py PHOTO WORK --sides 2
```

Open every `WORK/check_*.png` before going on. A bad outline can't be matched, and one bad piece can spoil its neighbours. Check that:

- the piece count matches what the person or the box says
- magenta outlines follow the wood or card itself, not the shadow
- each piece is one shape, and no two pieces are joined
- yellow marks sit on the true outer edges only; the printed `shape` (circle, rect, none) is right

Fix problems with a `fixes.json` (see the top of `segment.py`) and `--fixes fixes.json`. `--zoom ID` enlarges one piece with pixel coordinates. Do cuts first because they renumber the pieces. If pale parts are missed, lower `--thresh`; if shadows are included, raise it; use `--roi` to leave out clutter.

## 3. Solve

```
python scripts/solve.py WORK auto --minutes 9
python scripts/solve.py WORK status
```

`auto` saves as it goes. If it says time is up, run it again to continue. Keep each command under 10 minutes, because longer ones may be stopped.

It first works out the camera tilt, then makes only sure joins, then less sure ones, then takes weak groups apart and rebuilds them. The line `photo noise` tells you what to expect: up to about 1.2 it usually places most pieces by itself, above about 1.5 expect several separate sections that you help to join (step 4).

Then look at `WORK/layout.png` at full size and ask of each area: do lines and colours run across the seam, do corners close with no gap, do pieces overlap? Trust your eyes over the score.

- **Correct pieces leave no gaps.** A white sliver between two "joined" pieces, or a dark overlap, means one of them is wrong.
- **A closed corner is the best proof.** Three or four pieces meeting at one point with all seams tight is far stronger than any single good join.
- **Small and right beats big and wrong.** A few sound sections are a base to build on. A forced full circle with bad joins is useless to the person and hides the errors.

## 4. Finish by hand

```
python scripts/solve.py WORK remove 8 31        # doubtful pieces become loose again
python scripts/solve.py WORK keep 1 4 9 12      # or keep only the sound core
python scripts/solve.py WORK holes              # best loose piece for each hole
python scripts/solve.py WORK try 17 [--near 4]  # best places for one piece or group
python scripts/solve.py WORK accept 0           # place an option from the last sheet
```

`holes` and `try` write `WORK/try.png` with the options side by side. Lower scores are better. A right answer usually wins by a clear margin (for example -2 against +13). Options that differ by a hair and look the same are one place, so take the first. If the top options are different places with close scores, leave that piece for later.

`try` works on whole sections too: give it any piece number in the section. This loop does most of the work on a hard photo:

1. `try` each separate section, biggest first.
2. `accept` only clear winners that also look right on the sheet.
3. Run `auto` again. It rechecks everything with the new neighbours, often throws out its own earlier mistakes, and frees the way for more. The main group may shrink a little while getting better.
4. Repeat until nothing clear is left, then fill holes.

For the last few pieces, compare the area of each hole with the area of each loose piece (`holes` prints both). A hole twice the size of a piece needs two pieces. If nothing fits a hole, suspect the pieces around it before the loose piece. A clear winner that looks right but carries the border warning usually means an inside piece with a smooth side was marked as border: accept it. If a border piece is refused everywhere, check its yellow edge and use `rim` or `not_rim`.

Read `references/hard-cases.md` when the photo is poor, the solver stalls below about half, or a second photo is available.

## 5. Deliver

```
python scripts/render.py WORK OUT [--rotate DEG] [--mirror]
```

This gives `puzzle_solved.png` (or `puzzle_progress.png` with the loose pieces shown), `puzzle_numbered_layout.png`, and `puzzle_piece_finder.png`, the person's own photo with the same numbers. Blue means use the side showing, orange means turn the piece over. Turn the picture upright with `--rotate`, and use `--mirror` if words or scenes read backwards. Check three or four orange pieces against the photo before sending: a piece marked "turn over" must look mirrored in the layout.

If they want a video, look at the stills first and then render once:

```
python scripts/animate.py WORK OUT/puzzle_assembly.mp4 --stills OUT/stills
python scripts/animate.py WORK OUT/puzzle_assembly.mp4 [--size 1920x1080] [--seconds 22]
```

Give both scripts the same `--rotate` and `--mirror`.

Say in one or two sentences how many pieces are placed, how many need turning over, and which spots you are least sure of. It was worked out from a photo and nobody has pushed the pieces together yet, so call it a solution to try, not a proven one. If pieces are left over, show them and say so. If the person says a result looks wrong, believe them: go back to the sound core and rebuild from there.
