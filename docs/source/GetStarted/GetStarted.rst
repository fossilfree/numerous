Get Started
===================
The Numerous engine is a package for modeling and simulating systems in Python.
It is a Python library that provides a high-level, pythonic interface for defining systems of equations and running
simulations of these systems. The Numerous engine is designed to be flexible and easy to use,
and can handle a wide range of  system models.
It is designed to be highly scalable and can handle large, complex models efficiently.

Install with uv
---------------
From the repository root, install Python and sync the Version 0.5 environment::

    uv python install
    uv sync --locked

Quick start
-----------

Save this example as ``demo.py`` in the repository root and run ``uv run python demo.py``::

    from examples.simple_sys_test.simple import SimpleSystem
    from numerous.engine.model import Model
    from numerous.engine.simulation import Simulation

    model = Model(SimpleSystem("system", k=0.1))
    simulation = Simulation(model, t_start=0, t_stop=10, num=100)
    simulation.solve()
    print(model.historian_df["system.simple0.mechanics.x"].iloc[-1])

Or follow one of our comprehensive tutorials:

*  `Bouncing_Ball <https://github.com/fossilfree/numerous/blob/master/examples/Bouncing_Ball/Bouncing%20Ball%20Example.ipynb>`_ model of a ball dropping from a certain height and bouncing off the ground, until it finally comes to rest.
*  `Two tanks model <https://github.com/fossilfree/numerous/blob/master/examples/Two_Tanks_System/TwoTanks_System.ipynb>`_ that are placed on top of each other and connected by a valve.
