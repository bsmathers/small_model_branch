# Trajectory Team Model

Fresh baseline trained from causal public trajectory prefixes.

- Training trajectories: 39,113
- Validation trajectories: 4,869
- Best validation loss: 0.044431
- Unrevealed species and moves are censored, not negative labels.
- Species cardinality is regularized toward six and movesets toward four.
- The checkpoint predicts marginals. `TrajectoryTeamInference` turns them into
  weighted, legal completions with constrained beam decoding and a stochastic
  tail; the decoder and completion catalog are deliberately kept outside the
  checkpoint so they can be iterated independently.
