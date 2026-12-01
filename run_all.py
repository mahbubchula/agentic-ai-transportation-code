"""Run every worked example of the book and check the printed numbers.

Usage
    python run_all.py              run all 15 chapters
    python run_all.py 3 9          run Chapters 3 and 9 only
    python run_all.py --update     overwrite the stored reference outputs

Each chapter script prints the numbers used in the worked examples of that
chapter. The printed output is
compared with examples/chNN/reference_output.txt, number by number, with a
relative tolerance of 1e-6.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def same(a, b, rtol=1e-6):
    """True when two outputs agree in text and agree in numbers within rtol."""
    if NUM.sub("#", a) != NUM.sub("#", b):
        return False
    for x, y in zip(NUM.findall(a), NUM.findall(b)):
        x, y = float(x), float(y)
        if abs(x - y) > rtol * max(1.0, abs(x), abs(y)):
            return False
    return True


def run_chapter(ch, update=False):
    folder = os.path.join(ROOT, "examples", f"ch{ch:02d}")
    res = subprocess.run([sys.executable, "worked_examples.py"], cwd=folder,
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Chapter {ch:2d}: ERROR\n{res.stderr[-800:]}")
        return False
    ref = os.path.join(folder, "reference_output.txt")
    if update or not os.path.exists(ref):
        with open(ref, "w") as fh:
            fh.write(res.stdout)
        print(f"Chapter {ch:2d}: reference output written")
        return True
    ok = same(res.stdout, open(ref).read())
    print(f"Chapter {ch:2d}: {'matches the book' if ok else 'DIFFERS from reference_output.txt'}")
    return ok



def main():
    args = sys.argv[1:]
    chapters = [int(a) for a in args if a.isdigit()] or list(range(1, 16))
    ok = all([run_chapter(c, "--update" in args) for c in chapters])
    print("All checks passed." if ok else "Some checks failed; see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
