# Architecture decisions

## 1. Preserve the v1 scientific contracts

The initial release already has a plugin protocol, public package facades, on-disk results and optimized native paths. A new service layer or package tree would give callers two entry points and put old data at risk. Keep the facades, put each rule at its current narrowest owner, migrate callers in the same change and verify real data round trips. Keep separate algorithms where the weighting, convergence rule, normalization or data layout differs.

The prior changes for result slicing and FreeModel (b38241e, 1049b34), HDF5 root overwrite (36a6972), Windows rendering (c0315af) and floating-point behavior (28c41b7) are compatibility constraints. The external documentation move (5f14183) supersedes the local Sphinx targets.
