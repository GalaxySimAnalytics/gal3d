# Architecture decisions

## 1. Preserve the v1 scientific contracts

The initial release already has a plugin protocol, public package facades, on-disk results and optimized native paths. A new service layer or package tree would give callers two entry points and put old data at risk. Keep the facades, put each rule at its current narrowest owner, migrate callers in the same change and verify real data round trips. Keep separate algorithms where the weighting, convergence rule, normalization or data layout differs.

The prior changes for result slicing and FreeModel (b38241e, 1049b34), HDF5 root overwrite (36a6972), Windows rendering (c0315af) and floating-point behavior (28c41b7) are compatibility constraints. The external documentation move (5f14183) supersedes the local Sphinx targets.

## 2. Keep policy at the lifecycle boundary

Use a detached registration-ordered plugin snapshot for iteration. Sorting belongs to display and stub generation. Avoid sorting during dispatch or exposing a mutable registry. Iteration retains plugin types and constructs independent mutable results. Weighting and convergence stay local to each workflow.

ModelIOBase assembles a model from raw rows. The default read hook preserves independent third-party readers. HDF5 batches them inside a group context to keep one open per load. ModelResult owns row installation. The legacy positional group argument and nullable string/repr encoding remain supported.

## 3. Share data definitions without coupling the plugins

Ellipsoid and Ellipsoid_S depend on the same private axis calculations. Making one inherit the other would also inherit incompatible native signatures. Keep public module callback names for existing imports and deserialization. Bounds are copied per plugin. Euler transforms share angle conversion, with operation order in each concrete class.

Dataclass fields define the configuration schema. Keep the v1 enum numbers and flat module list on disk, and accept the nested module form on input. The list is sorted for reproducibility. Only declared fields can be updated.

## 4. Separate numerical images from presentation

ImageData owns grid labels in (y, x) array order. The old show.ImageData import remains a re-export. Loading a numerical renderer should not initialize pyplot. The package loads the high-level plot function on demand. Console and HTML result tables share a bounded row selection before formatting, while retaining their own escaping and markup.

## 5. Make each selected model safe to fit again

`Structure3D.prepare_fit` returns a bound objective with a fresh working parameter set. A preliminary geometry inherits rules and bounds for common names. Copying the full target would also transfer shape-specific settings and starting values. Shell-specific seeds and radial limits still belong to the fitting workflow.

Equality rules own constrained values. Selecting a result row preserves the rules and excludes their evaluated values from the free parameter vector. A constraint counts as an input when deriving other axes. A derived callback does not count, since choosing a formula via another derived value can introduce recursion. Error callbacks bound to the source are rebound to its copy using the same function. User callbacks bound to another receiver keep that receiver.

Shallow parameter copies duplicate bounds, keys, order and rule mappings. Existing payloads and callbacks remain shared. Deep copying every particle array while formatting or evaluating a model is unnecessary. `Parameters.new()` continues to create independent solver state.

## 6. Guard imports and the release surface

The import graph permits eight local calls that would otherwise close a cycle. Its test rejects both an eager replacement and a stale exemption.

| Caller | Deferred target | Reason |
| --- | --- | --- |
| configuration | log and util.thread_optimizer | Explicit logger reset and thread benchmark depend on the configured library. |
| optimization | optimization.model_io and optimization.result | Notebook exports resolve on first access. |
| visualization | visualization.data_model_residual | Plotting remains optional at import time. |
| shape | optimization.result | Direct structure fitting returns a model whose runtime behavior depends on the shape types. |
| optimization.result | optimization.model_io and model_workflow.error_workflow | Explicit save, load and error estimation operations select adapters. |

Inside the library, import named objects from their defining modules when the facade uses lazy attribute resolution. A broad package exemption would conceal unrelated cycles. Keep external package imports available. Static checks also protect registry and solver state, storage, plotting, optional optimizer adapters and the analyzer entry point.

Mypy gives a sibling stub precedence over a Python implementation. Run the implementation files separately and verify all generated lookups against the registry with the complete solver set installed. The package ships the PEP 561 marker. Pull requests run on one locked Python 3.12 environment and exercise the built wheel after the source suite. The development version matches the available binary dependencies in the lock file. Runtime metadata continues to support Python 3.10 and later. Maintainers can dispatch the wider compatibility matrix.

## 7. Validate at the numerical boundary

Keep the different SPH, histogram and line-integration algorithms. The shared image contract fixes the relationship between array axes, grid edges and normalization. Cache entries can be reused only for standard calls with identical complete ranges, binning and rotation layout. Plugin-specific options can contain mutable objects, so bypass the cache for those calls.

Reject missing KDTree neighbors and malformed particle layouts before passing indices to native kernels. A smoothing-length lookup retains SciPy's infinity for absent neighbors. Treating those neighbors as zero mass would impose a new scientific convention. Share the thread-count reader in Cython and leave platform flags and native precision choices intact.

## 8. Use world centers for ShiftEuler

The public equation, inverse and world-space center bounds determine the convention. Subtract the center before rotation, even in the fast path, so large absolute coordinates retain small local offsets. Both paths share the same frame decision and use the original input angles for derivatives. Keep `EulerShift` available for translation in the rotated frame.

The old quick formula described a different surface for the same numbers. A file can contain manually authored centers or output from the old solver. No automatic conversion is justified. New results carry a versioned convention. An explicit [migration](shift-euler.md) can preserve either historical interpretation and never edits the source. Refit when the original component bounds or uncertainties matter.
