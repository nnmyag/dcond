# -*- coding: utf-8 -*-
"""
One command to try the package: installs the missing Python packages with pip, then runs the
pipeline on the sample subject (or opens the web app).

  python quickstart.py          install if needed + demo (about 2 minutes)
  python quickstart.py --gui    install if needed + web app in the browser
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEEDED = {"numpy": "numpy>=1.24", "scipy": "scipy>=1.10", "nibabel": "nibabel>=5.0", "dipy": "dipy>=1.7", "skimage": "scikit-image>=0.19"}

missing = [spec for mod, spec in NEEDED.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing:", " ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

os.chdir(HERE)
sys.path.insert(0, HERE)
from anicond.app.cli import main  # noqa: E402

sys.exit(main(["gui"] if "--gui" in sys.argv[1:] else ["demo"]))
