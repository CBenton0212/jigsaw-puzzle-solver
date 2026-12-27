# Jigsaw puzzle solver

A Claude skill that puts a jigsaw puzzle together from a photo of its loose pieces. It doesn't need the picture on the box. Pieces can be lying wrong side up, as long as both sides are printed.

| 1. Your photo | 2. Piece finder |
|---|---|
| ![Loose pieces spread out](docs/1-photo.jpg) | ![The same photo with a number on every piece](docs/2-piece-finder.jpg) |
| **3. Numbered layout** | **4. Finished picture** |
| ![Where each numbered piece goes](docs/3-numbered-layout.jpg) | ![The assembled puzzle](docs/4-solved.jpg) |

Blue numbers: use the side showing in the photo. Orange numbers: turn the piece over. The example is a computer-made test puzzle with 74 pieces. The pictures come from an earlier version of this skill that included ready-made programs, so yours may look a little different.

Claude can also make a video of the pieces moving from the photo to their places.

## How it works

This skill is a set of written instructions, with no programs inside. It teaches Claude how to cut the pieces out of the photo, compare their edges by shape and color, correct for a tilted camera, and build up from small, sure sections. Claude writes its own code for each puzzle, so expect it to take a while and use more of your plan's limits than a normal question.

## Add it to Claude

- **Claude Code:** copy `skills/jigsaw-puzzle-solver` into `~/.claude/skills/`, or start Claude Code with `claude --plugin-dir` and the path to this repository.
- **Claude app:** zip the `skills/jigsaw-puzzle-solver` folder and upload it where you manage your skills.

Then send Claude a photo of the pieces and ask it to solve the puzzle.

## Things to ask

- "Here's a photo of my puzzle pieces spread out on the table. Can you put it together?"
- "Which pieces fit together in this photo? Start with the edges."
- "Where does the piece in the bottom left corner go?"
- "This is a wooden puzzle printed on both sides, so some pieces may be upside down. Give me a numbered layout and tell me which ones to turn over."
- "Make a video of the pieces moving into place."

## Take a good photo

This matters more than anything else.

- Lay every piece flat, with none touching.
- Use a plain board that is a different color from the puzzle.
- Shoot straight down, in even light.
- Send the original file, since chat apps shrink photos. Aim for 90 pixels or more across each piece.

## Troubleshooting

- **Two pieces were cut out as one, or a piece is missing.** The pieces are touching, or the board is too close to the puzzle's color. Spread them out on a contrasting board and take the photo again, or ask Claude to fix the outlines.
- **Only small sections come together.** The photo is probably too small or blurry. Send the original file, or take it from closer up.
- **A section looks wrong.** Tell Claude which pieces don't fit. It can take them out and carry on from the parts that are right.
- **It stops partway.** Solving can take several minutes. Progress is saved, so ask Claude to continue.
- **Pieces marked "turn over" look wrong.** Check whether your puzzle is printed on both sides. If it isn't, tell Claude that every piece is picture side up.

## How well it works

Claude tested the instructions by building a new solver from them, fixing one mistake they contained, and running it for up to 10 minutes per puzzle:

| Puzzle | Largest section built | Right |
|---|---|---|
| Computer-made, 74 pieces | 71 | all 71 |
| Computer-made, 58 pieces | 56 | all 56 |
| Computer-made, 49 pieces | 48 | all 48 |
| Real 82-piece wooden puzzle, small phone photo | 17, plus nine smaller sections | 77 of 86 joins |

Real photos are harder than computer-made ones. The real puzzle also had its piece outlines corrected by hand first. The Claude that ran these tests had also worked out the method, and Claude writes its own code each time, so your results may be weaker. Expect a few rounds of checking and correcting, and treat the result as a solution to try. There is more in [`hard-cases.md`](skills/jigsaw-puzzle-solver/references/hard-cases.md).

## What it runs and where your photos go

Claude writes and runs Python code wherever it is working, using common image and math packages. If a package is missing, Claude may install it. The instructions don't ask Claude to send your photo or results anywhere, and this skill collects no data. The photo you share is part of your Claude conversation, like any other.

## Help and security reports

[Open an issue](https://github.com/CBenton0212/jigsaw-puzzle-solver/issues) for questions, bugs or security problems. Issues are public, so leave out anything private.

## License

[MIT](LICENSE)
