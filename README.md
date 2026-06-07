# EA-DAGFormer

Environment-aware short-term displacement forecasting and environmental-effectiveness zoning for existing metro tunnels under adjacent excavation.


## Repository URL

The project repository is available at: https://github.com/zyqml/EA-DAGFormer

This repository contains the cleaned implementation used for the manuscript experiments. It keeps only the forecasting models and scripts needed for:

- `iTransformer`
- `C-iTransformer`
- `DAG-iTransformer`
- `EA-DAGFormer`
- environmental coalition analysis and E0/E1/E2/E4 effectiveness zoning

Large local artifacts such as virtual environments, checkpoints, logs, raw results, and private datasets are intentionally excluded.

## Repository structure

```text
EA-DAGFormer-main/
  data/                         # place point-level CSV files here
  data_provider/                # custom and axis-pooled dataset loaders
  exp/                          # forecasting experiment loop
  layers/                       # Transformer/iTransformer layers
  models/                       # iTransformer, baselines, EA-DAGFormer
  scripts/
    train_ea_dagformer.py
    compare_baselines.py
    environment_effectiveness_analysis.py
    ea_dagformer_runtime.py
  utils/
  run.py
  requirements.txt
```

## Data format

Place one CSV file per monitoring point in `data/`. Each file should contain:

```text
date,temp,rain,rh,x,y,z
```

The scripts train direction-wise models. For each monitoring point and direction, the target displacement is selected from `x`, `y`, or `z`; `temp`, `rain`, and `rh` are used as environmental variables.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

## Reproducing the main workflow

Train EA-DAGFormer:

```bash
python scripts/train_ea_dagformer.py --project_root . --data_input_dir data --results_root results
```

Run the three comparison baselines:

```bash
python scripts/compare_baselines.py --project_root . --data_input_dir data --results_root results
```

Run environmental coalition analysis from a trained EA-DAGFormer result folder:

```bash
python scripts/environment_effectiveness_analysis.py ^
  --project_root . ^
  --data_input_dir data ^
  --results_root results ^
  --ea_train_results_dir results/<trained_ea_dagformer_folder>
```

The analysis outputs CSV files for coalition metrics, Shapley-style environmental contribution, environmental-effectiveness zones, and section-level summaries.

## Notes

- The default setting is a 30-day input window and a 3-day prediction horizon.
- No raw monitoring data, trained checkpoints, or generated result files are included.
- The code is intended for research reproducibility and manuscript review.
