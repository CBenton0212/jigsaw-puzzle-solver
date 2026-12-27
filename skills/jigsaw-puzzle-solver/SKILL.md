---
name: jigsaw-puzzle-solver
description: Puts a real jigsaw puzzle together from a photo of its loose pieces, without needing the picture on the box, and shows the finished puzzle, a numbered layout, a piece finder drawn on the photo and an optional assembly video. Use this whenever someone shares a photo of puzzle pieces, or asks to solve, assemble, finish or put together a jigsaw, asks which pieces fit together or where a piece goes, mentions flipped or double-sided wooden puzzle pieces, or wants an animation of pieces moving into place, even if they only say "can you solve this?" or "give it your best shot". Not for crosswords, sudoku, sliding puzzles or making new puzzles.
---

# Jigsaw puzzle solver

Work from a photo of the loose pieces to a finished layout the person can build by hand. This skill holds the method, not a program: write your own code for it, in the order below, and check each stage before starting the next. A mistake in the outlines or the tilt correction looks like a bad solver later on, and is much harder to find there.

You need Python with OpenCV, NumPy, SciPy and Pillow, and ffmpeg if the person wants a video.

## 1. Get a photo that can be solved

The photo decides the outcome more than anything else. Look at it first. It is good enough when:

- every piece lies flat, apart from the others, none overlapping or cut off by the frame
- the board underneath is plain and a different colour from the pieces
- the light is even, and the camera points straight down
- each piece is about 90 pixels across or more in the file you received

Chat apps shrink photos, so check the real pixel size. If pieces are still in the box, touching, or small, say so early and ask for a better photo in one short message that lists the points above, and suggest sending the original as a file. Start on the poor photo meanwhile if they want a best shot, but tell them what it limits.

Ask, or work out, two things:

- **Are the pieces printed on both sides?** Many wooden puzzles are, with a mirror image on the back, so some pieces may lie wrong side up. Then test every piece both ways. Ordinary cardboard puzzles with a plain back only need one way, which is faster and more reliable. Don't tell the person that no pieces are flipped unless mirrored pieces were actually tried.
- **Do they want a reference picture used?** It helps, but many people want to see it solved without one. If they say no, don't ask again.

Tell the person at the start that this takes a while, because the solver has to be written and checked first.

## 2. Cut out the pieces, then check them by eye

Follow `references/cutting-out.md`. Then draw every outline and piece number on enlarged parts of the photo and look at all of them. Go on only when:

- the piece count matches what the person or the box says
- outlines follow the piece itself, not its shadow
- no two pieces are joined, and no piece is split
- outer border edges are marked on the true border only

Repair problems by hand: a cut line between two touching pieces, a merge of two halves, or a redrawn outline. A piece with 1.7 times the usual area is probably two.

## 3. Solve

Follow `references/matching.md`. In short:

1. Bring all outlines to one common scale.
2. Compare every edge stretch of every piece with every other, by shape and by colour just inside the edge.
3. Use the best of these to correct the camera tilt and the outline size, then compare again.
4. Join only what is sure, settle the pieces together, and repeat with groups instead of single pieces.
5. Loosen the threshold step by step. Take doubtful pieces out again before each step.

Save the state after every step. Keep each command under about 10 minutes, because longer ones may be stopped, and use all processor cores for the pair comparison.

Draw the layout often and look at it at full size. Do lines and colours run across each seam? Do pieces overlap? Trust your eyes over the score.

- **Correct pieces leave no gaps.** A sliver of background between two joined pieces, or a dark overlap, means one of them is wrong.
- **A closed corner is the best proof.** Three or four pieces meeting at one point with all seams tight is far stronger than any single good join.
- **Small and right beats big and wrong.** A few sound sections are a base to build on. A forced full circle with bad joins is useless to the person and hides the errors.

## 4. Finish by hand

When the automatic part stops growing:

1. Take out pieces that disagree with their neighbours.
2. For each separate section, biggest first, list its best places next to the main group, let the pieces settle, score them again, and draw the options side by side. Accept one only if it wins clearly and looks right.
3. Run the automatic part again. New neighbours often settle what was open.
4. For the last gaps, compare the area of each hole with the area of each loose piece, then lay the piece over the hole in every rotation and look. A hole twice the size of a piece needs two. If nothing fits, suspect the pieces around the hole first.

Read `references/hard-cases.md` when the photo is poor, the solver stalls below about half, or a second photo is available.

## 5. Deliver

Make three pictures, as described in `references/pictures.md`: the assembled puzzle, the same with a number on every piece, and the person's own photo with the same numbers. Mark which pieces must be turned over. Check three or four of those against the photo before sending: a piece marked "turn over" must look mirrored in the layout. Make a video only if they want one.

Say in one or two sentences how many pieces are placed, how many need turning over, and which spots you are least sure of. It was worked out from a photo and nobody has pushed the pieces together yet, so call it a solution to try, not a proven one. If pieces are left over, show them and say so. If the person says a result looks wrong, believe them: go back to the sound core and rebuild from there.
