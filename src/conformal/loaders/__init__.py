"""Dataset-specific loaders.

Each module here owns the conventions, default columns, validation, and
metadata exposure for one real-world dataset family. The functions are
registered into `conformal.datasets.SINGLE_CELL_DATASET_LOADERS` so TOML
configs can request them by name.
"""
