# Reproducing the numerical results

Extract the archive into a new directory. Install the packages and run:

```sh
python -m pip install -r requirements.txt
python reproduce_results.py --output reproduced
```

Add `--plots en` to regenerate the English Figure 2. For the Chinese figure use `--plots zh` on a machine with Microsoft YaHei installed or configure a Chinese font in Matplotlib.

`parameters.json` gives period demand, fares' cost inputs, times in hours, and the Table 3 perturbations. The status quo and BPS use the baseline line and circle slopes reported in the paper. Set up the pricing structures in `model_sensitivity.py`. The main entry point is `reproduce_results.py`.

The script creates the output directory and writes Table 1, Table 2, Table 3 and Table 4 as CSV files. Figure 2 uses `figure2_data.csv`; Figure 3 uses `figure3_data.csv`; Figure 4 plots the outcomes in `table1.csv`. The decision diagram in Figure 1 is a schematic. Precomputed CSVs are in `results/`.

`market_boundaries.py` calculates piecewise circle demand. It checks stationary points and one-sided fare limits, including price points at which utility can tie over an arc. A positive fixed-fare entry surplus means a strictly profitable fare exists, even when the supremum is approached from below. The coordinated-deterrence calculation uses bisection for the common fare level and a one-dimensional grid with local refinement over fare differences. Table 4 intersects the arc conditions and the profit constraints at the baseline APS fare vector.

`price_deviations.csv` compares each candidate SAV profit with the supremum at its stated incumbent fares. The diagnostic holds incumbent fares fixed even in the SAV-leader case. The three post-entry columns in the tables are interior pricing benchmarks. The package does not claim to solve the unrestricted sequential games.
