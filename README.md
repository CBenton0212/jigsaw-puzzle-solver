# Jigsaw puzzle solver

A Claude skill that puts a jigsaw puzzle together from a photo of its loose pieces. It doesn't need the picture on the box. Pieces can be lying wrong side up, as long as both sides are printed.

| 1. Your photo | 2. Piece finder |
|---|---|
| ![Loose pieces spread out](docs/1-photo.jpg) | ![The same photo with a number on every piece](docs/2-piece-finder.jpg) |
| **3. Numbered layout** | **4. Finished picture** |
| ![Where each numbered piece goes](docs/3-numbered-layout.jpg) | ![The assembled puzzle](docs/4-solved.jpg) |

Blue numbers: use the side showing in the photo. Orange numbers: turn the piece over. The example is a computer-made test puzzle with 74 pieces. The solver placed 72 by itself and the last 2 took one guided step.

It can also make a video of the pieces moving from the photo to their places.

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

## Use the scripts without Claude

You need Python 3 and, for the video, `ffmpeg`.

```
pip install -r requirements.txt
cd skills/jigsaw-puzzle-solver

python scripts/segment.py photo.jpg work --sides 2   # cut out the pieces, then look at work/check_*.png
python scripts/solve.py work auto                    # run again to continue if time runs out
python scripts/solve.py work holes                   # suggestions for the gaps that are left
python scripts/solve.py work accept 0                # take a suggestion
python scripts/render.py work out                    # the pictures shown above
python scripts/animate.py work out/puzzle.mp4        # the video
```

Don't skip the look at `work/check_*.png`. In a 24-piece test, two touching pieces were cut out as one and left that way, and only 17 pieces were placed, one of them wrongly. The top of `segment.py` shows how to separate them.

Use `--sides 1` for ordinary cardboard puzzles with a plain back. [`SKILL.md`](skills/jigsaw-puzzle-solver/SKILL.md) has the full method.

To try it without a real puzzle:

```
python scripts/make_test_puzzle.py test --shape circle --pieces 60
python scripts/segment.py test/photo.jpg test/work
python scripts/solve.py test/work auto
python scripts/make_test_puzzle.py test --grade test/work
```

## How well it works

| Puzzle | Placed by itself | After guided steps |
|---|---|---|
| Computer-made, 74 pieces | 72, all correct | 74 of 74 |
| Computer-made, 45 pieces | 42, all correct | 45 of 45 |
| Real 82-piece wooden puzzle, small phone photo | 48, with 76 of 80 joins correct | not taken further |

Real photos are harder than computer-made ones. The real puzzle also had its piece outlines corrected by hand first. Expect a few rounds of checking and correcting, and treat the result as a solution to try. More results, including weaker ones, are in [`hard-cases.md`](skills/jigsaw-puzzle-solver/references/hard-cases.md).

## What it runs and where your photos go

The skill runs the Python scripts in this repository wherever Claude is working, or on your computer if you run them yourself. It uses `ffmpeg` to make the video. If Python packages from `requirements.txt` are missing, Claude may install them with `pip`.

The scripts read the photo you give them and write their results to a folder you choose. They don't connect to the internet, collect data or send your photos anywhere. When you use the skill through Claude, the photo you share is part of your Claude conversation, like any other.

## Help and security reports

[Open an issue](https://github.com/CBenton0212/jigsaw-puzzle-solver/issues) for questions, bugs or security problems. Issues are public, so leave out anything private.

## License

[MIT](LICENSE)
