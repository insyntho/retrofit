"""Stage II (numeric): only here do numbers get values.

  fitting/       fit each candidate's parameters to the DOTS (VarPro: the linear knobs solved exactly,
                 the rest by multistart least squares). fitter.py, periodic.py (repeat law rep_K).
  optimisation/  pick the winner: refit with each dot left out once, predict it, lowest error wins. No weights.
"""
