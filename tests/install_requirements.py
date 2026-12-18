# -*- coding: utf-8 -*-
"""
Check and install the Python packages the tests need, then (optionally) run the tests.

  python tests/install_requirements.py               check, install what is missing or too old
  python tests/install_requirements.py --check       check only, install nothing (exit 1 if something is missing)
  python tests/install_requirements.py --run         check, install, then run the fast tests
  python tests/install_requirements.py --run --sample            ... and the sample-subject tests (about 5 min)
  python tests/install_requirements.py --pytest      also install pytest (to run the tests with pytest)

The packages and minimum versions are read from requirements.txt (the same as pyproject.toml).
They are installed with pip into the Python that runs this script (use a virtual environment if you
do not want them in your system Python). If pip has no write permission there, it retries with --user.
"""
import argparse
import importlib
import importlib.metadata as md
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY_MIN = (3, 9)
IMPORT_NAME = {"scikit-image": "skimage"}           # distribution name -> module name, when they differ
SAMPLE_FILES = ["data/IXI258/inputs", "data/IXI258/reference"]


def requirements():
    """[(distribution, minimum version or None, spec)] from requirements.txt."""
    out = []
    with open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8") as f:
        for line in f:
            spec = line.split("#", 1)[0].strip()
            if not spec:
                continue
            m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:>=\s*([0-9][0-9A-Za-z.]*))?", spec)
            out.append((m.group(1), m.group(2), spec))
    return out


def version_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def status(dist, vmin):
    """'ok' / 'missing' / 'old' / 'broken', and the installed version."""
    try:
        v = md.version(dist)
    except md.PackageNotFoundError:
        return "missing", None
    if vmin and version_tuple(v) < version_tuple(vmin):
        return "old", v
    try:
        importlib.import_module(IMPORT_NAME.get(dist, dist))
    except Exception as e:                                            # noqa: BLE001
        return f"broken ({type(e).__name__}: {e})", v
    return "ok", v


def pip_install(specs):
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *specs]
    print("$", " ".join(cmd), flush=True)
    if subprocess.call(cmd) == 0:
        return True
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if not in_venv:
        print("pip failed; retrying with --user", flush=True)
        return subprocess.call(cmd[:4] + ["--user"] + cmd[4:]) == 0
    return False


def check_all(reqs):
    todo, rows = [], []
    for dist, vmin, spec in reqs:
        st, v = status(dist, vmin)
        rows.append((dist, v or "-", f">={vmin}" if vmin else "", st))
        if st != "ok":
            todo.append(spec)
    w = max(len(r[0]) for r in rows)
    for dist, v, need, st in rows:
        print(f"  {dist:<{w}}  {v:<10} {need:<9} {st}")
    return todo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="check only, install nothing")
    ap.add_argument("--pytest", action="store_true", help="also check/install pytest")
    ap.add_argument("--run", action="store_true", help="run tests/test_anicond.py afterwards")
    ap.add_argument("--sample", action="store_true", help="with --run: also the sample-subject tests")
    a = ap.parse_args()

    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < PY_MIN:
        print(f"Python {PY_MIN[0]}.{PY_MIN[1]} or later is needed."); return 1
    try:
        import pip  # noqa: F401
    except ImportError:
        if a.check:
            print("pip is not available.")
        else:
            print("pip is not available; installing it with ensurepip", flush=True)
            subprocess.call([sys.executable, "-m", "ensurepip", "--upgrade"])

    reqs = requirements() + ([("pytest", None, "pytest")] if a.pytest else [])
    print("Required packages:")
    todo = check_all(reqs)

    if todo and a.check:
        print("Missing or too old:", " ".join(todo))
        print("Install them with:  python tests/install_requirements.py"); return 1
    if todo:
        print("Installing:", " ".join(todo))
        if not pip_install(todo):
            print("Installation failed: see the pip messages above."); return 1
        importlib.invalidate_caches()
        print("After installation:")
        todo = check_all(reqs)
        if todo:
            print("Still missing or too old:", " ".join(todo),
                  "(if they were just installed, run this script again in a new Python process)"); return 1
    print("All required packages are installed.")

    if a.sample or a.run:
        miss = [p for p in SAMPLE_FILES if not os.path.isdir(os.path.join(ROOT, p))]
        if a.sample and miss:
            print("Sample data missing for --sample:", ", ".join(miss)); return 1
    if not a.run:
        print("Run the tests with:  python tests/test_anicond.py [--sample]")
        return 0
    cmd = [sys.executable, os.path.join(HERE, "test_anicond.py")] + (["--sample"] if a.sample else [])
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
