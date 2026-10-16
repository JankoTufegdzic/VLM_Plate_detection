# Experiment results

| Directory | Contents |
|---|---|
| `vlm/` | Baseline, historical subsets, full runs, two-stage inference, and prompt ablation |
| `yolo/` | Detector outputs, OCR comparisons, visualizations, and model caches |
| `repeated/` | Repeated paper-table evaluations; `table2_435` is a separate historical campaign |
| `external/` | Native-dataset validation, model sweeps, and smoke tests |
| `incremental/` | Nested evaluation-subset simulations and smoke tests |
| `annotation/` | Annotation-budget figures and paper statistics |
| `runtime/` | Launcher logs and status files |

These directories contain separate experiment campaigns, not interchangeable copies of one result. Consult each campaign's configuration, manifest, and raw predictions before using its metrics. The published article defines the final protocol.

Historical output contents were preserved during reorganization. Embedded paths in archived manifests, generated configurations, and workbooks may still describe the original layout. Use the updated entry points in `scripts/` for new runs. See [the migration record](../docs/layout-migration.json) for old-to-new paths.

Some local outputs are ignored by Git and will not appear in a fresh clone.
