# Hard cases

Read the part you need: [small or blurry pieces](#small-or-blurry-pieces) · [two photos](#two-photos) · [solver stalls](#solver-stalls) · [repeating pictures](#repeating-pictures) · [what to expect](#what-to-expect) · [testing your solver](#testing-your-solver)

## Small or blurry pieces

Below about 90 px per piece, edges blur by a pixel or two, which is as large as the difference between a right and a wrong neighbour. Shape alone stops being enough.

- Ask for a larger photo first. Two or three closer photos also help. Treat them as in "Two photos".
- Redraw bad outlines by hand, using enlarged crops with pixel coordinates.
- Keep only groups that look right, then add pieces one at a time and judge each by the picture.
- Tell the person early that the result may be partial.

## Two photos

A box photo and a spread-out photo of the same pieces are two independent readings.

- Solve from the sharper one. Use the other to check: a join that fits well in both is very likely right.
- Match pieces between photos by outline, trying the mirror image too. Someone who moves the pieces may turn some over.
- When making the turn-over list, compare with the photo the person will use as the piece finder. A piece turned between photos otherwise gets the wrong marker.

## Solver stalls

Work through these in order:

1. Look at the outlines again. One missed shadow or two joined pieces is the usual cause.
2. Check the border flags. Every border piece needs one, and no inside piece may have one. The border is a shared circle or four straight lines, so one false flag blocks good joins.
3. Look for sections that are clearly correct but stay separate. Work out where one belongs next to the other and print the score of that join, part by part. The part that is far off shows what is wrong: outline size, colour, a border flag, or an error in the scoring code.
4. Look at the smaller groups. Two groups that clearly belong together point to a wrong piece on the facing edge. Free it and run again.
5. Keep only the sound core and run again. Wrong pieces placed early block the right ones, and nothing gets past them until they are out.
6. Correct the tilt again after a good core of about 15 pieces. Tilt adds up over distance: joins fit, yet a ring of pieces won't close.

If the group keeps growing while overlaps rise, stop and go back. That growth is not progress.

## Repeating pictures

In busy, repeating art many wrong neighbours also match in colour. Expect more false joins among the weaker ones. Trust shape and closed corners first, and judge larger things that cross several pieces, such as a planet, a face, lettering or a long line.

## What to expect

These instructions were tested by writing a new solver from them, about 500 lines of Python, and running it for up to 10 minutes per puzzle. One mistake in the instructions was found and fixed on the way. The tester had also worked out the method, so a first attempt may do worse:

| Puzzle | Largest section | Of those, right |
|---|---|---|
| Computer-made, round, printed on both sides, 74 pieces | 71 | 71 |
| Computer-made, round, printed on both sides, 58 pieces | 56 | 56 |
| Computer-made, rectangle, 49 pieces | 48 | 48 |
| Real 82-piece wooden puzzle printed on both sides, small phone photo, outlines corrected by hand | 17, plus nine smaller sections | 77 of 86 joins overall |

So sharp photos mostly solve themselves, and a real phone photo needs the hand steps. Plan for that, and tell the person it takes a while.

## Testing your solver

If results look poor and you can't tell why, test on a puzzle with a known answer. Cut a colourful picture into interlocking pieces, turn and scatter them on a plain grey board with soft shadows, a little blur, noise and slight tilt, and count how many joins come out right. If that works and the real photo doesn't, the photo or the outlines are the problem. If it fails too, it is the code.
