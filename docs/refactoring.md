# Refactoring log and task pool

## Baseline

Started at ef60da8 on an isolated worktree. Windows x64, CPython 3.12.16, NumPy 2.3.2, SciPy 1.16, MSVC, all optional optimizers installed. All nine native extensions built. Original suite with the tracked TNG50 sample passed 101 tests in 66 s, coverage 81.01%. Two Python escape warnings in test_theoretical.py. Ruff reported an obsolete UP038 exclusion. Mypy passed 87 files.

## Baseline findings

- Registry state leaks to workflow dispatch and stub generation. Test registration priority, failed imports and runtime/typing agreement.
- Continuous and discrete warm starts duplicate axis initialization. A mutable structure template crosses independent fits. Verify isolation.
- Generic and HDF5 loaders repeat model reconstruction. Retain selected columns, legacy groups and one-open reads.
- Geometry implementations duplicate axis bounds, estimation, nine derived values and uncertainties. Euler transforms repeat angle conversions. Keep shape-specific corrections separate.
- Four optimizer adapters repeat setup. SPH duplicates the base cached properties and KDTree calls.
- Configuration repeats section names in validation, output and reset. Updating via arbitrary attributes can shadow methods.
- Projection keys omit plugin options and validation can be bypassed on a hit. Image data imports plotting code. Check all projection callers and view matrices.
- Temporary logging handlers leave global settings changed. Test repeated calls, failures and handler cleanup.
- Repeated extension definitions, thread readers and stale documentation targets complicate builds. CI ran only on manual dispatch.
- No automated protection covered imports, ownership or checked-in stub drift.

## Open decisions and follow-up work

- Changing high-level overrides to copy a caller's Gal3DAnalyzerCfg would alter observable mutation and identity. Retain this behavior pending an API policy.
- Replacing process-wide config or returning immutable arrays from SphVector would affect existing notebooks. Assess concurrency and copying costs before changing these contracts.
- Segment and ellipsoid error estimation are excluded by the existing coverage policy. Scientific validation and graduation from experimental status require reference outputs.
- Changing native CPU targeting, OpenMP flags or floating-point tolerances requires release platform and numerical acceptance criteria.
- `OptimizerCfg.algo_options` currently expands as constructor keywords. Built-in plugins accept solver settings under a nested `algo_options` key. Choose a public spelling and deprecation plan before flattening it for all plugins.
- Direct callers of the low-level Cython functions must still supply valid native buffers and index arrays. A new public native API or platform-specific build baseline needs explicit support criteria.

## Reviewed migrations

- 271ec9e unified iteration setup and removed the unused binning path. The leaking lower-bound regression now passes. Both workflows matched the original numerical output in 32 scenarios across three radii.
- b9ce92e consolidated model reconstruction. Five tests exercise legacy and current storage, nullable text, fallback metadata, selected columns, supplied structures and the single-open HDF5 path.
- Registry snapshots now drive workflow dispatch and stub generation. Five contracts passed. Regenerating all nine managers with the locked tooling reproduced their checked-in stubs.
- 90238d8 scopes logger level, propagation and handler cleanup to the display operation, including errors. 0b860c7 binds solver arguments once in OptimizerBase. All four installed backends passed 13 cases.
- d42468b shares nine derived functions, estimates, labels and bounds. Ordinary and shaped ellipticity corrections remain separate. c3ae241 consolidated Euler operations and matched 78,840 values across four coordinate plugins.
- c705f70 uses the configuration schema for corrections, enumeration and updates. A reproduced method-shadowing failure now gives an unknown-field warning. JSON/YAML and both plugin list formats passed.
- 109cf29 aligns row selection for FreeModel and ModelResult. 80444eb shares visible-row selection for text and HTML. On 1,000 rows, collapsed output reads 10 costs instead of 1,000,000. All 32 sampled representations matched.
- 3bfb3f1 moved shell bounds and seed application into one local policy. Forty two-radius SciPy fits matched exactly. Existing free ellipticities retain the original seed in the second phase.
- 2aad7e7 and e5e1a2a share the SPH query and cached properties. Normal test inputs preserved 192 outputs. Fortran-order gradients now match contiguous inputs. Missing neighbors, including those beyond a distance cutoff, and malformed mass arrays raise ValueError before kernel access.
- 82f4353 separates numerical image data from plotting and retains the old import and pickle path. 715fb0e prevents cache hits across incompatible arguments. 70678e8 normalizes rectangular histograms in image order.
- 00649c6 assembles both analyzer paths in one place. 2e2088b collects a sequence in linear time. For 100 built-in results this replaces 4,950 prefix-row copies with one copy of the first result. Custom addition remains supported.
- 2884906, 64bdfae and e14bc91 unify extension declarations, live thread settings and dependency-aware rebuilds. 653c5ac removes the dependency on particle fields from the shape sampler. Ten sampled coordinate arrays matched at five sizes. Importing `gal3d.shape` loaded 19 Gal3D modules, down from 34.
- 01844c8 verifies generated stubs in an isolated directory. 3bcc872 shares persistence defaults and checks sparse rows. 1bc1d50 scopes test RNG, figures and missing-data diagnostics to their consumers.
- 37df4e2 moves objective preparation and constraint transfer into structure and parameter APIs. 5bfe5e4 and 839573f fix copied constraint maps and the objective receiver. A log residual on a copied or indexed model now follows the copy's flag.
- a34a702 and 6a50f57 address fixed axes and evaluation of selected rows. Review checked 400 representations, 16 mixed constraint cases and 40 two-radius SciPy fits. 3e1fab4 retains custom cost properties while keeping bounded reads for built-in tables.
- b597875 and e65f242 protect imports, checked-in stubs and coverage in pull requests. Negative probes detected a new cycle, eager imports on an exempt edge, a plotting import in shape and a lazy facade bypass. All eight exemptions were separately tested for necessity.
- 6b7dee8 ships the type marker and native build inputs. c688f55 performs one real 30-radius fit per test module and copies the result per consumer. Independent fits matched all 30 rows with both LMFit and SciPy. de5a1eb replaces attribute-only probes with value and shape checks.

## Scientific questions from review

- Derived errors for arbitrary constrained ellipticities lack an agreed uncertainty model. The value formulas now recognize constrained axes. Avoid assigning zero variance to a parameter that depends on another fitted quantity.
- Explicit center seeds lose rejected axes across shells. The fit currently mutates the supplied dictionary. Decide whether an isolated copy should retain this filtering across the sequence.
- A projected line grid computes model sight lines relative to the center while reporting the supplied world bounds. Retain this convention for asymmetric viewports pending a coordinate-frame decision.

## ShiftEuler and Jacobian follow-up

The world-center decision is recorded in [decision 8](decisions.md#8-use-world-centers-for-shifteuler). Independent forward, inverse, derivative, synthetic fit and 30-shell checks now cover both ordinary and fast evaluation. Derivative tests include all 24 three-axis sequences, singular poses, non-principal angles and the shaped ellipsoid's coordinate planes.

Historical fits require an [explicit choice of center frame](shift-euler.md). Migration tests cover source immutability, missing columns, constraints, conflicting templates, repeated selection, mixed conventions and a second conversion attempt. Remaining scientific questions above are independent of this correction.

## Integration checkpoint

Local verification used the same Windows x64 and CPython 3.12.16 environment as the baseline. The following results include the final test and tooling cleanups.

| Check | Result |
| --- | --- |
| Full checkout with optional optimizers and YAML | 251 passed, 87.69% coverage, 26.86 s in the recorded run. The 80% threshold and coverage exclusions were unchanged. |
| Wheel in a separate environment with the tests extra and SciPy only | 241 passed, 10 skipped in 13.76 s. The skipped tests require PyYAML or one of LMFit, NLopt and optimagic. |
| Packaging | Built an sdist and compiled its wheel. All 109 Python, stub, Cython and type marker files matched the package source. The wheel loaded all nine extensions. A downstream mypy probe inferred the exact Ellipsoid plugin type. |
| Static checks | a9a6e7d extends Ruff lint and format to all 129 tracked Python and stub files. Mypy passed 89 files plus the nine shadowed implementations. All nine generated manager stubs were current. |
| Import and state checks | 90 modules, 219 explicit internal edges including 26 deferred imports. No cycle outside the documented local calls. Registry and solver state ownership checks passed. |
| Delivery | 803427c adds the wheel check to the PR workflow. All 19 native and registry tests passed on the locally installed wheel. Hosted CI and the manual OS and version matrix were not run here. |

The production package changed by 1,179 added and 1,706 removed lines across 56 files relative to ef60da8. Test and documentation changes are counted separately. Timings describe individual local runs and depend on machine load.

The reviewed migrations are complete. Remaining scientific choices and compatibility policies are listed above. New work should start from the owning module and focused tests in the [architecture map](architecture.md).

## PR review and cross-platform validation

The full matrix now runs pytest on all 20 supported combinations across Ubuntu and Windows. The first run identified Python 3.10 eviction through an order-changing lookup and a Linux equator residual of 1.91e-17. Eviction now deletes the oldest key directly. The sampling test uses an absolute limit of two double-precision machine epsilons with zero relative tolerance. The sampling algorithm is unchanged.

Independent review exercised 2,304 shell configurations and 48 iteration cases against the original workflows. The review fixes cover overlapping summaries, subclass callback binding, missing or scalar costs, the unrotated histogram, finite smoothing lengths and the public ImageData type export. The LOS test now selects the intended integration path.

Legacy HDF5 optimizer groups with numeric suffixes follow integer order. Stored parameter snapshots include each constrained value with equal bounds. Files contain data only. To reuse callable constraints for fitting, supply the original structure when loading. Its rules can also recover columns omitted by older writers. Missing historical values cannot be inferred without these rules. Conflicting info names are checked before an overwrite.
