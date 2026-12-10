# Numerous Engine

[![CI](https://github.com/fossilfree/numerous/actions/workflows/ci.yml/badge.svg)](https://github.com/fossilfree/numerous/actions/workflows/ci.yml)

Numerous is a Python engine for modelling and simulating physical systems. Define equations on reusable components, connect them into a subsystem, and integrate the resulting model. The engine can compile equations with LLVM and records simulation results in a pandas-backed historian.

## Get started with Version 0.5

From a checkout of this branch, install the pinned Python interpreter and dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv python install
uv sync --locked
```

The checkout pins CPython 3.15.2. The lockfile records exact dependency versions for development, CI, and optional tools.

## Run a simulation

Run this script from the repository root with `uv run python demo.py`. The bundled example starts at zero and grows at 0.1 units per second.

```python
from examples.simple_sys_test.simple import SimpleSystem
from numerous.engine.model import Model
from numerous.engine.simulation import Simulation

model = Model(SimpleSystem("system", k=0.1))
simulation = Simulation(model, t_start=0, t_stop=10, num=100)
simulation.solve()
print(model.historian_df["system.simple0.mechanics.x"].iloc[-1])
```

The [bouncing-ball notebook](examples/Bouncing_Ball/Bouncing%20Ball%20Example.ipynb) illustrates events and impacts. The [two-tanks notebook](examples/Two_Tanks_System/TwoTanks_System.ipynb) illustrates coupled components. Plotting dependencies are available with `uv sync --locked --group examples`.

## Development

```sh
uv run --locked pytest
uv run --locked --group docs sphinx-build -b html docs/source docs/build/html
uv build
```

GitHub Actions runs tests on eight Ubuntu workers and uploads a JUnit report for each. Run `uv run --locked pytest --store-durations` to refresh the timings used for sharding. Each push and pull request also checks changed Python lines with Flake8. A successful push to upstream `master` builds and uploads the release distributions using the `PYPI_TOKEN` Actions secret.

The project is distributed under the [BSD 3-Clause license](LICENSE.txt).
