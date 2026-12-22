"""Deterministic, non-biological pipeline check. All regions are random."""

import random
import sys
from pathlib import Path


def make(out):
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(17)
    seq = "".join(rng.choices("ACGT", k=50000))
    with (out / "toy.fa").open("w") as ref:
        print(">chrToy", file=ref)
        for j in range(0, len(seq), 60):
            print(seq[j : j + 60], file=ref)
    for y, name in enumerate(("group_b", "group_a")):
        with (out / (name + ".bed")).open("w") as bed:
            print("#genome-build=toy1", file=bed)
            for i in range(40):
                c = 300 + 600 * i + 25000 * y
                length = rng.randint(33, 420)
                print("chrToy", c - length // 2, c - length // 2 + length, sep="\t", file=bed)


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "data/toy"))
