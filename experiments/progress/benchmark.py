"""Time local preparation with an old checkout and the working tree in the same interpreter."""

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def load_cli(name, checkout):
    directory = checkout / "zalign"
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return importlib.import_module(name + ".cli")


def benchmark(base, src):
    old = load_cli("reference", base)
    new = load_cli("current", Path(__file__).resolve().parents[2])
    choices = {
        "old_d6": (old, "prepare-d6"),
        "new_d6": (new, "prepare-d6"),
        "new_d4": (new, "prepare-d4"),
    }
    times = {name: [] for name in choices}
    order = list(choices)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        for i in range(3):
            for name in order[i:] + order[:i]:
                command, recipe = choices[name]
                out = path / f"{name}-{i}"
                with contextlib.redirect_stdout(io.StringIO()):
                    t = time.perf_counter()
                    code = command.main([recipe, str(src), str(out)])
                    elapsed = time.perf_counter() - t
                if code:
                    raise RuntimeError(name)
                times[name].append(elapsed)
                print(name, round(elapsed, 3), flush=True)
                for key, _, _ in new.D4_SET if name == "new_d4" else old.D6_SET:
                    rel = key + ".zarr"
                    a = command.open_level(str(out / rel), "0")
                    b = old.open_level(str(path / "old_d6-0" / rel), "0")
                    if not np.array_equal(a[:], b[:]):
                        raise ValueError(f"{name} differs on {key}")
    return dict(
        seconds=times,
        medians={k: statistics.median(v) for k, v in times.items()},
        input_shape=list(new.open_level(str(src), "2").shape),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old_checkout", type=Path)
    p.add_argument("source", type=Path, help="local level-2 Zarr crop")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = benchmark(a.old_checkout, a.source)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
