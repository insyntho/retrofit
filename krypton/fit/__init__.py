"""Krypton Stage II: vectorized VarPro fitter and log-scale BIC+AICc T2L ride judge."""

from krypton.fit.fitter import FitResult, fit_ast
from krypton.fit.judge import JudgeScore, hat_matrix_loo_rmse, score_candidate, select_best

__all__ = [
    "FitResult",
    "JudgeScore",
    "fit_ast",
    "hat_matrix_loo_rmse",
    "score_candidate",
    "select_best",
]
