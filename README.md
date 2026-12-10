<img src="https://framerusercontent.com/modules/0NBlkpwGRAx5GVr0Qowa/WoxIE6GzMmPgU6UV3heH/assets/JlHMAnfxSjyEebKRUvDVAubjBdE.jpg" width="400" height="200">

[![CI](https://github.com/fossilfree/numerous/actions/workflows/ci.yml/badge.svg)](https://github.com/fossilfree/numerous/actions/workflows/ci.yml)
---------------------------------------------------------------------------------------------------

Numerous — an object-oriented modelling and simulation engine 
================================================================

Reasons for developing a python-based object-oriented simulation engine 

The arguments for a python simulation engine are numerous: 

* In order to take advantage of cloud based computing power a run-anywhere solution is preferred
* Open-source to eliminate the need of complex licenses for deploying thousands of simulations
* Direct connection with machine-learning and artificial intelligence libraries through the most popular programming language for data science
* Leveraging packages from the vast community seamlessly


Philosophy and Motivation for Object-Oriented Modelling
--------------------------------------------------------

As systems becomes complex the number of equations and variables grow fast and the overview is lost for the model developer. The idea behind this engine is to allow the model developer focus on one familiar object at a time and setup simulations for validation – and then combine these objects together to form complex interacting systems in a simple way where all the general tedious work is handled by the engine. 

Quick start
--------------------------------------------------------
To install using pip use `pip install numerous-engine`


You can get started quickly here with a simple example:

```python
from numerous.engine import model, simulation
from numerous.examples.dampened_oscillator.dampened_oscillator import OscillatorSystem
#Define simulation
s = simulation.Simulation(
     model.Model(OscillatorSystem('system')),
    t_start=0, t_stop=10, num=100, num_inner=100, max_step=0.1
)
#Solve
s.solve()
simulation_result = s.model.historian_df
```


Or follow one of our comprehensive tutorials: 

 * [Bouncing_Ball](https://github.com/fossilfree/numerous/blob/master/examples/Bouncing_Ball/Bouncing%20Ball%20Example.ipynb)
	a model of a ball dropping from a certain height and bouncing off the ground, until it finally comes to rest
 * [Two_Tanks_System](https://github.com/fossilfree/numerous/blob/master/examples/Two_Tanks_System/TwoTanks_System.ipynb)
	two tanks are placed on top of each other and connected by a valve.

Documentation can be found on [readthedocs](https://numerous.readthedocs.io/).

Or you can get familiar with the concepts we have used to abstract away building complex interacting systems right inside python. 

Continuous integration
----------------------

GitHub Actions runs the Python 3.10 suite on Ubuntu across eight jobs and uploads a JUnit report for each. The jobs use the timings in `.test_durations` to balance the work. To refresh them, install the test dependencies and run the entire suite from the repository root.

```sh
python -m pip install -c .github/test-constraints.txt -r requirements.txt pytest-split==0.10.0
python -m pytest --store-durations
```

Pull requests and branch pushes also run Flake8 on changed lines. After tests and lint pass on a push to `master`, the release job builds the source distribution and wheel and uploads new distributions to PyPI using the `PYPI_TOKEN` GitHub Actions secret.
