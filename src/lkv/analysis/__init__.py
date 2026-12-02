"""Results analysis (v4 cells 14-16), CPU only: load rows from one or more runs, pick each method's best option per
budget, bootstrap CIs over documents, AUC vs ours, allocation variability, and the summary_*.csv exports."""
from .groups import ABLATIONS, GROUPS, ORACLE, OTHER, OURS, WINDOW  # noqa: F401
from .stats import Results  # noqa: F401
