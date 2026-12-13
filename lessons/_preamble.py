import importlib.util
import subprocess
import sys
from pathlib import Path

if importlib.util.find_spec("errprop") is None:
    _local_root = next(
        (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "errprop" / "__init__.py").is_file()),
        None,
    )
    if _local_root is not None:
        sys.path.insert(0, str(_local_root))
    else:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/error-analysis.git"]
        )

import matplotlib.pyplot as plt
import numpy as np

import errprop as ep

ep.use_style()
