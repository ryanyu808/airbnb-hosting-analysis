# Airbnb Amenities, Guest Ratings & Superhost Status

A collaborative analytics case study of Los Angeles-area short-term rentals. We compared amenities associated with a listing’s lifetime guest rating of 4.8 or higher with amenities associated with recorded Superhost status.

> [!TIP]
> **[Open the Jupyter notebook](airbnb-hosting-analysis.ipynb)** to walk through the full analysis and view the saved results directly on GitHub.

[Read the case study](https://ryanyu808.github.io/airbnb-hosting-analysis/) · [View the slide deck](docs/airbnb-hosting-analysis.pdf) · [Read the methods and full results](METHODS.md)

## What we found

- The source snapshot contained **43,781 listing records across 20,912 hosts**. We selected one listing per host and used the same 6,539 hosts in the paired rating and badge models.
- In the paired cohort, travel cribs, coffee equipment, and smart locks were associated with **+4.72, +3.42, and +2.94 percentage points**, respectively, in the model-predicted probability of a 4.8+ rating. These are three examples from seven exploratory comparisons.
- In the full host sample, the smart-lock contrast for Superhost status fell from **+7.80 to +2.17 percentage points** after adding review activity controls. In the active-host cohort, the uncertainty interval included zero.
- We analyzed **186,318 recent review comments** for recurring phrases and proposed a randomized coffee-equipment pilot to measure feasibility, guest response, and cost per completed stay.

The study used an observational snapshot. The results describe adjusted associations and motivate a future field test.

## Repository guide

| File | Contents |
| --- | --- |
| [airbnb-hosting-analysis.ipynb](airbnb-hosting-analysis.ipynb) | Executed walkthrough of the full analysis using repository aggregates |
| [METHODS.md](METHODS.md) | Source provenance, cohort definitions, all seven paired results, limitations, and the pilot design |
| [analyze.py](analyze.py) | Feature construction, regression, bootstrap intervals, and sensitivity checks |
| [results/](results/) | Aggregate analysis outputs, review themes, and source file fingerprints |
| [docs/](docs/) | GitHub Pages case study and presentation |

## Rerun the association models

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. Obtain the matching inputs and place them under `data/` using the filenames in [the source audit](results/audit.json). The second listings input is a byte-identical copy used for the duplicate-file audit. Check the SHA-256 digests if you need an exact rerun. The public [Inside Airbnb download page](https://insideairbnb.com/get-the-data/#los-angeles) is a starting point for locating the dated source exports.

```sh
python analyze.py --data data --out rerun --bootstrap 500
```

The repository contains aggregate outputs. An exact rerun requires separately obtained matching source exports. The review phrase summary and dictionary are available as aggregate files. The command reruns the association and sensitivity analyses.

## Project contributors

Ryan Yu, Yifan Feng, Keyu Zhou, Valerie Wang, Ivy Shen, Peter Lyu, and Nikolaos Xoxakos.
