# Marketing Budget Allocation AI Agent

A Python-based AI agent that analyzes marketing campaign evidence and recommends how to allocate a remaining campaign budget across eligible ads.

The project was developed for the **HackerRank Orchestrate – December 2026** challenge. It combines deterministic data analysis and budget allocation with optional Gemini-assisted creative analysis and decision synthesis.

## What it does

* Loads campaign requests, briefs, ad data, delivery reports, outcome metrics, and A/B test evidence from the challenge dataset.
* Applies campaign goals, metric guardrails, eligibility rules, and budget constraints.
* Calculates decision metrics and creates budget allocations.
* Analyzes completed A/B comparisons and can propose a future test when evidence is insufficient.
* Optionally uses Gemini to inspect creative assets and synthesize recommendations.
* Writes campaign plans to a CSV using the challenge's eight-column output contract.

## Project structure

```text
.
├── code/
│   ├── agent/          # Gemini client and orchestration
│   ├── data/           # Dataset access and evidence queries
│   ├── models/         # Pydantic data models
│   ├── tools/          # Metrics, allocation, A/B and creative tools
│   ├── tests/          # Unit and pipeline tests
│   ├── evaluation/     # Evaluation notes
│   ├── config.py
│   ├── main.py         # CLI entry point
│   └── requirements.txt
├── dataset/            # Local-only challenge inputs (not committed)
├── .env.example
└── README.md
```

## Requirements

* Python 3.10 or newer
* The authorized Orchestrate challenge dataset
* A Gemini API key for Gemini-enabled runs (optional for deterministic mode)

## Setup

1. Clone this repository.
2. Put the challenge-provided dataset into `dataset/`, preserving its original folder and file names. The dataset is not included here.
3. Create and activate a virtual environment.
4. Install dependencies.
5. Copy `.env.example` to `.env` and add your Gemini API key if you want Gemini features.

### Windows PowerShell

```powershell
py -m venv .venv
.\\\\.venv\\\\Scripts\\\\Activate.ps1
pip install -r code/requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI\\\_API\\\_KEY` to your own key. Never commit `.env`.

## Run

Run all scored requests in deterministic mode:

```powershell
python -m code.main --no-gemini --output predictions.csv
```

Run with Gemini enabled:

```powershell
python -m code.main --output predictions.csv
```

Run the sample requests:

```powershell
python -m code.main --sample --output sample\\\_predictions.csv
```

The input dataset must be present in `dataset/`. Output is written to the path supplied with `--output`.

## Tests

From the repository root:

```powershell
python -m unittest discover -s code/tests -v
```

During development, the unit and pipeline test suite completed with **18 tests passing**. Results may vary if dependencies or source files are changed.

## Output columns

The generated CSV follows this column order:

1. `case\\\_id`
2. `allocations\\\_json`
3. `unallocated\\\_budget\\\_usd`
4. `decision\\\_metrics\\\_json`
5. `creative\\\_recommendations\\\_json`
6. `comparisons\\\_json`
7. `evidence\\\_refs\\\_json`
8. `rationale`

## Notes

* Deterministic mode skips Gemini API calls and is useful for reproducible runs.
* Gemini-enabled results may vary by model version and API behavior.
* API keys, challenge datasets, generated predictions, raw traces, and local logs are excluded from this public repository.
* This repository is an independent project implementation and is not an official HackerRank repository or endorsement.



