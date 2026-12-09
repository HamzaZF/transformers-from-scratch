"""Generate the tiny local corpus used by the CPU smoke test.

    python scripts/make_tiny_corpus.py            # writes data/tiny_fables.txt

The corpus is 2,000 very short fables produced by a seeded template grammar, so
it is deterministic, needs no download and has no licence. It is small and
regular on purpose: a two-layer character model can learn it in about two
minutes on a laptop CPU, which is what a smoke test needs. It is NOT natural
language; the TinyStories experiment is the first step toward that.

Stories are separated by a blank line. The data pipeline splits train and
validation on those story boundaries.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

ANIMALS = ["fox", "crow", "hare", "tortoise", "ant", "lion", "mouse", "owl", "frog", "wolf", "goat", "bee", "heron", "crab", "stag"]
TRAITS = ["clever", "proud", "patient", "hungry", "small", "old", "quick", "kind", "greedy", "quiet", "bold", "lazy"]
PLACES = ["by the river", "in the old forest", "near the stone bridge", "on the hill", "at the edge of the field",
          "under the fig tree", "beside the well", "in the meadow"]
THINGS = ["a piece of cheese", "a jar of honey", "a bunch of grapes", "a grain of wheat", "a silver bell",
          "a red apple", "a warm nest", "a clear pool"]
TIMES = ["One morning", "One evening", "At noon", "On a cold day", "In the spring", "After the rain"]

# Each template: (sentences with slots, morals that fit it)
TEMPLATES = [
    (["{time}, a {t1} {a1} met a {t2} {a2} {place}.",
      "\"I am the finest of all the animals,\" said the {a1}.",
      "The {a2} smiled and said nothing.",
      "By nightfall the {a1} had lost {thing}, and the {a2} had found it."],
     ["Pride walks ahead of a fall.", "Those who boast the most often keep the least.", "A quiet mind sees what a loud mouth misses."]),
    (["A {t1} {a1} found {thing} {place}.",
      "A {t2} {a2} came by and asked for a share.",
      "\"There is enough for two,\" said the {a1}, and they sat down together.",
      "From that day the {a2} kept watch while the {a1} slept."],
     ["What is shared is doubled.", "A gift given freely comes back as a friend.", "Kindness is never wasted."]),
    (["{time}, a {t1} {a1} and a {t2} {a2} agreed to race {place}.",
      "The {a1} ran ahead and then lay down to rest.",
      "The {a2} did not stop, not even once.",
      "When the {a1} woke, the {a2} was already home."],
     ["Slow and steady wins the race.", "The one who keeps going arrives first.", "Do not rest before the work is done."]),
    (["A {t1} {a1} wanted {thing} that hung too high {place}.",
      "It jumped three times and fell three times.",
      "\"I never wanted it,\" said the {a1}, and walked away.",
      "A {t2} {a2} heard this and laughed for a long time."],
     ["It is easy to scorn what you cannot reach.", "A sour word hides a sore wish.", "Be honest about what you want."]),
    (["{time}, a {t1} {a1} warned a {t2} {a2} that winter was near.",
      "\"There is time,\" said the {a2}, and went on singing {place}.",
      "The {a1} carried {thing} home, one small step at a time.",
      "When the snow came, only one of them was warm."],
     ["Prepare today for the needs of tomorrow.", "Work before the snow, rest after it.", "A warning is a gift; use it."]),
    (["A {t1} {a1} was caught in a net {place}.",
      "A {t2} {a2} heard the cry and came to help.",
      "\"You are too weak to save me,\" said the {a1}.",
      "The {a2} said nothing, bit through the rope, and set the {a1} free."],
     ["No one is too small to help.", "Do not measure a friend by size.", "Help can come from where you least expect it."]),
]


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def make_story(rng: random.Random) -> str:
    sentences, morals = rng.choice(TEMPLATES)
    a1, a2 = rng.sample(ANIMALS, 2)
    t1, t2 = rng.sample(TRAITS, 2)
    slots = {"a1": a1, "a2": a2, "t1": t1, "t2": t2, "place": rng.choice(PLACES), "thing": rng.choice(THINGS), "time": rng.choice(TIMES)}
    text = " ".join(s.format(**slots) for s in sentences)
    # fix "a old owl" -> "an old owl"
    for t in TRAITS + ANIMALS:
        text = text.replace(f" a {t} ", f" {article(t)} {t} ").replace(f"A {t} ", f"{article(t).capitalize()} {t} ")
    return f"{text} Moral: {rng.choice(morals)}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/tiny_fables.txt"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    stories = [make_story(rng) for _ in range(args.stories)]
    text = "\n\n".join(stories) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: {len(stories)} stories, {len(text):,} characters, {len(set(text))} distinct characters")
    print("first story:\n " + stories[0])


if __name__ == "__main__":
    main()
