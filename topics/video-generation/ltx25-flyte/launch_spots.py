"""Launch each commercial as its OWN Flyte run, one after another.

    .venv/bin/python launch_spots.py                      # kite nimbus dragonbreath clank orbit
    .venv/bin/python launch_spots.py kite clank           # just these
    .venv/bin/python launch_spots.py --all-at-once kite clank

One run per spot keeps each storyboard + final cut on its own page, so a spot can be
refined and re-run alone: edit a shot in commercial.py, re-run that concept, and only
the changed shot re-renders (render_shot is cached on its inputs).

Sequential by default: the box has one GPU, so launching all spots at once interleaves
their shots and every spot finishes at the very end.
"""

import sys

import flyte

from commercial import CONCEPTS, commercial

DEFAULT = ["kite", "nimbus", "dragonbreath", "clank", "orbit"]


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    at_once = "--all-at-once" in sys.argv
    names = args or DEFAULT
    bad = [n for n in names if n not in CONCEPTS]
    if bad:
        sys.exit(f"unknown concept(s) {bad}; pick from {list(CONCEPTS)}")
    flyte.init_from_config()
    runs = []
    for n in names:
        r = flyte.run(commercial, concept=n)
        print(f"{CONCEPTS[n].brand:28} {r.url}", flush=True)
        runs.append(r)
        if not at_once:
            r.wait(quiet=True)
            print(f"  -> {r.phase}", flush=True)


if __name__ == "__main__":
    main()
