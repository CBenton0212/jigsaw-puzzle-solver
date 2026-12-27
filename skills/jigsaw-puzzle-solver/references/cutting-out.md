# Cutting out the pieces

The goal is one closed outline per piece, accurate to a fraction of a pixel. An outline that is 1% too large is enough to hide true joins and to bend a large assembly.

## Find the pieces

1. Load the photo with its rotation tag applied, as RGB.
2. Model the bare board: shrink the photo to about 600 px, take a very wide median blur (about a tenth of the width), and scale it back up. After the first rough mask, model it again from board pixels only (blur the board pixels and divide by the blurred mask), which copes with uneven light.
3. Measure how different each pixel is from the board in Lab colour. Use the larger of colour difference divided by 11 and darkness divided by 22. On a light board, ignore pixels that are only brighter, since those are glare or a white bevel. On a dark board, count brighter pixels too.
4. Call a pixel "piece" above about 0.75. Pale parts missing: lower it. Shadows included: raise it.
5. Work at 2 to 3 times enlargement for small pieces. Close small gaps, fill holes, remove specks, and label the connected areas. Drop areas under 6% of the typical piece.
6. Number the pieces in reading order.

## Sharpen the outline

A plain threshold cuts strongly coloured parts too large and pale parts too small, by about a pixel. Correct it point by point:

1. Trace the outline, resample it every half pixel, and smooth it slightly.
2. At each point take the board colour (from the board model) and the piece colour (average of 2 to 3 px inside).
3. Sample the photo along the outward normal from -2.5 to +2.5 px and project each sample onto the line from board colour to piece colour, so 0 is board and 1 is piece.
4. Move the point to where that value crosses 0.5. Skip points where board and piece colour hardly differ, median-filter and smooth the shifts along the outline, and limit them to 1.6 px.

## Common scale

Scale everything so that a typical piece has an area of 82 × 82 units. All numbers in `matching.md` are in these units. Resample every outline to a point every 2 units, always running the same way round, with the inside on the same side. Do this in two passes, first every half unit with smoothing and then every 2 units, because a traced outline is a staircase whose raw length depends on its angle.

For each point also store:

- **Outward normal**, from the points 3 steps before and after.
- **Edge colour**, averaged 3 to 6 units inside the outline, in Lab, with lightness multiplied by 0.6 because it is the least reliable. First multiply each piece's colour by the typical board brightness divided by the board brightness around that piece. This evens out the light across the photo.
- **Border flag**, true on the puzzle's outer edge.

## Find the border

A border edge is a run of at least 60 units that is straight or very gently curved. Slide a 44-unit window along the outline, fit a parabola, and accept it when no point is more than about 1.2 units off and the bend radius is over 200 units.

Then decide the puzzle's shape from the median curvature of these runs. If their radius is close to the square root of the total piece area divided by pi, the puzzle is round. If they are straight, it is rectangular.

- **Round:** each border piece has one border run, bulging outward. Fit a circle of the known radius to it and keep only points within 3 units of that circle whose normals point away from its centre. Otherwise the run turns the corner on pointed pieces and blocks the true neighbour, which costs several pieces at the end.
- **Rectangular:** a piece can have two border runs, at a corner.

Inside pieces with a smooth side can be marked by mistake. Let yourself override the flag per piece.

## Turned-over pieces

The mirror image of an outline is its complex conjugate in reversed order, with colours and border flags reversed too. Store both versions of every piece if the puzzle is printed on both sides.
