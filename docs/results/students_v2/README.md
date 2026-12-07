# Selected student sweep

The 14 configurations each have three completed seeds on the original 0–4 s cohort. `seeds.csv` records per-seed balanced accuracy at the validation-selected epoch. `summary.csv` is the recorded training summary. The archived configurations identify their code as `85653c983164dbf868a4108aab9cdb4415bb2b85-dirty` and their PyTorch build as `2.15.0+cu132`. The two reference accuracies use the rounding of the original figures.

From the project root, run `uv run python scripts/plot_main_figure.py docs/results/students_v2 --out build/report/students_v2` to draw both figures. `uv run muwave run students-v2` runs the full training recipe with prepared 0–4 s data.
