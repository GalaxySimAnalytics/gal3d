# Refactoring log and task pool

## Baseline

Started at ef60da8 on an isolated worktree. Windows x64, CPython 3.12.16, NumPy 2.3.2, SciPy 1.16, MSVC, all optional optimizers installed. All nine native extensions built. Original suite with the tracked TNG50 sample passed 101 tests in 66 s, coverage 81.01%. Two Python escape warnings in test_theoretical.py. Ruff reported an obsolete UP038 exclusion. Mypy passed 87 files.

## Inventory and work queue

- Registry state leaks to workflow dispatch and stub generation. Test registration priority, failed imports and runtime/typing agreement.
- Continuous and discrete warm starts duplicate axis initialization. A mutable structure template crosses independent fits. Verify isolation.
- Generic and HDF5 loaders repeat model reconstruction. Retain selected columns, legacy groups and one-open reads.
- Geometry implementations duplicate axis bounds, estimation, nine derived values and uncertainties. Euler transforms repeat angle conversions. Keep shape-specific corrections separate.
- Four optimizer adapters repeat setup. SPH duplicates the base cached properties and KDTree calls.
- Configuration repeats section names in validation, output and reset. Updating via arbitrary attributes can shadow methods.
- Projection keys omit plugin options and validation can be bypassed on a hit. Image data imports plotting code. Check all projection callers and view matrices.
- Temporary logging handlers leave global settings changed. Test repeated calls, failures and handler cleanup.
- Repeated extension definitions, thread readers and stale documentation targets complicate builds. CI currently runs only on manual dispatch.
- Add executable dependency and ownership checks, review with a fresh full run, and record unresolved decisions below.

## Requires a separate decision

- Changing high-level overrides to copy a caller's Gal3DAnalyzerCfg would alter observable mutation and identity. Retain this behavior pending an API policy.
- Replacing process-wide config or returning immutable arrays from SphVector would affect existing notebooks. Assess concurrency and copying costs before changing these contracts.
- Segment and ellipsoid error estimation are excluded by the existing coverage policy. Scientific validation and graduation from experimental status require reference outputs.
- Changing native CPU targeting, OpenMP flags or floating-point tolerances requires release platform and numerical acceptance criteria.

## Reviewed migrations

- 271ec9e unified iteration setup and removed the unused binning path. The leaking lower-bound regression now passes. Both workflows matched the original numerical output in 32 scenarios across three radii.
- b9ce92e consolidated model reconstruction. Five tests exercise legacy and current storage, nullable text, fallback metadata, selected columns, supplied structures and the single-open HDF5 path.
- Registry snapshots now drive workflow dispatch and stub generation. Five contracts passed. Regenerating all nine managers with the locked tooling reproduced their checked-in stubs.
