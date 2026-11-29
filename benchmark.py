from pathlib import Path
import pandas as pd
from study import GEOMETRIES, run_sweep

if __name__ == "__main__":
    project_folder = Path(__file__).parent
    results_folder = project_folder / "results"
    results_folder.mkdir(exist_ok=True)

    # 1. Geometry experiment
    geometry_settings = []

    for geometry in GEOMETRIES:
        setting = (geometry, 300, 2, 1.0, False)
        geometry_settings.append(setting)

    geometry_results, example = run_sweep(
        geometry_settings,
        range(1, 6)
    )
    geometry_results.to_csv(results_folder / "geometry.csv",index=False)

    # 2. Dimension and PCA experiment
    dimension_settings = []
    dimensions = [2, 8, 32, 64, 128]
    pca_options = [False, True]

    for dimension in dimensions:
        for use_pca in pca_options:
            setting = ("Blobs", 300, dimension, 1.0, use_pca)
            dimension_settings.append(setting)
    dimension_results, example = run_sweep(
        dimension_settings,
        range(1, 6)
    )
    dimension_results.to_csv(results_folder / "dimension.csv", index=False)

    # 3. Scaling experiment
    scaling_settings = []
    sample_sizes = [100, 200, 400, 800]

    for size in sample_sizes:
        setting = ("Blobs", size, 8, 1.0, False)
        scaling_settings.append(setting)
    scaling_results, example = run_sweep(
        scaling_settings,
        range(1, 6),
        measure_memory=True
    )
    scaling_results.to_csv(results_folder / "scaling.csv",index=False)

    # 4. DBSCAN sensitivity experiment
    sensitivity_results = []
    quantiles = [0.75, 0.85, 0.90, 0.95]

    for quantile in quantiles:
        setting = ("Two moons", 300, 2, 1.0, False)
        settings = [setting]

        data, example = run_sweep(
            settings,
            range(1, 6),
            eps_quantile=quantile
        )

        dbscan_rows = data[data["method"] == "DBSCAN"].copy()
        dbscan_rows["eps_quantile"] = quantile
        sensitivity_results.append(dbscan_rows)

    sensitivity_table = pd.concat(sensitivity_results)

    sensitivity_table.to_csv(results_folder / "dbscan_sensitivity.csv",index=False)