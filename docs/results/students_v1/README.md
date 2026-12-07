# Exploratory student sweep

This archive contains the 61 completed model/position/target/seed combinations across 45 configurations from the initial search on the original 0–4 s cohort. The requested sweep of 135 runs stopped partway through seed 1. `seeds.csv` lists the inputs to the aggregate test and validation balanced accuracies in `summary.csv`. The training configs recorded MuWave revision `85653c983164dbf868a4108aab9cdb4415bb2b85` and PyTorch `2.15.0+cu132`. Run `uv run muwave run students-v1` from the project root to train this exact subset on prepared data.
