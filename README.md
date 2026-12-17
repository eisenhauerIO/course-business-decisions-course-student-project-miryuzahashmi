[![Run Notebook](https://github.com/YOUR-USERNAME/YOUR-REPO/actions/workflows/run-notebook.yml/badge.svg)](https://github.com/YOUR-USERNAME/YOUR-REPO/actions/workflows/run-notebook.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Replication of Athey and Wager (2019)

This project replicates the main results of:

* Athey, S., & Wager, S. (2019). [Estimating Treatment Effects with Causal Forests: An Application](https://arxiv.org/abs/1902.07409). *Observational Studies*, 5(2), 37–51. https://doi.org/10.1353/obs.2019.0001

The paper uses causal forests to estimate the effect of a growth-mindset intervention on student achievement, and asks whether that effect differs across students and schools. The notebook `project.ipynb` reproduces the core results, assesses the analysis, and extends it. It is framed by Athey and Imbens (2019), "Machine Learning Methods That Economists Should Know About."

## Data

`data/synthetic_data.csv` comes from the authors' replication files in the [grf repository](https://github.com/grf-labs/grf/tree/master/experiments/acic18). It is simulated from a model fit to the National Study of Learning Mindsets (Yeager et al., 2019) and has 10,391 students in 76 schools.

The workshop organizers ask that the data be used only to evaluate methods for estimating treatment effects, not to study relationships among the covariates.

## How to run

```bash
conda env create -f environment.yml
conda activate athey-wager-replication
jupyter lab project.ipynb
```

To run the tests and the notebook the same way GitHub Actions does (the notebook takes about 8 minutes):

```bash
pytest tests
pytest --nbmake project.ipynb
```

## Use of AI tools

> **DRAFT — edit before submitting.** This section must describe your own process; check each line against what you actually did.

An AI assistant (Claude) was used throughout this project. It:

* wrote most of the code in `auxiliary/` and `tests/`, including `ClusterForest`, a Python version of `grf`'s school-clustered causal forest built on `econml`;
* drafted the notebook text for Sections 2 to 8;
* looked up the paper's results, the true effect function (Carvalho et al., 2019) and the bibliographic details in the references.

What was checked, and how:

* Every number quoted in the notebook text was compared with the notebook's own printed output.
* The forest code was tested on simulated data with a known effect, and 53 unit tests check data loading, sampling, out-of-bag predictions, standard errors and test formulas against hand calculations.
* Each reference was checked against the publisher's or an official listing.
* *[Add what you checked or changed yourself.]*
