# ShiftEuler coordinates and legacy results

For the built-in `ShiftEuler`, `x, y, z` are the **world center**. A point at
the center always maps to zero. For row arrays, with angles in radians,

```python
from scipy.spatial.transform import Rotation

R = Rotation.from_euler("zyx", [ang1, ang2, ang3]).as_matrix()
local = (points - center) @ R.T
world = local @ R + center
```

This applies to evaluation, inverse transforms, fitting objectives, surface
generation and line intersections. `EulerShift` remains a different coordinate
plugin with local translation `t` and formula `points @ R.T - t`.
Its initial translation estimate is the rotated world median.

## Interpreting a file without a convention

The old `ShiftEuler` instance methods already used world centers. The old
fast methods, including the built-in fit objectives, used local translations.
The file's coordinate name alone cannot identify which behavior the author
wanted. No loader can reconstruct both surfaces from one choice of center.

The new loader warns on unmarked `ShiftEuler` results. It does not convert
values or edit the file. Until resolved, ordinary and fast evaluations both
interpret the stored numbers as world centers. A copy or slice stays unmarked.
Saving an unresolved result leaves the convention absent. Do not use a
recomputed residual to judge the quality of an old fit before resolving it.

Choose exactly one interpretation for each set of rows with the same origin.

| Origin of the stored values | Explicit choice | Effect |
| --- | --- | --- |
| Old fit using the built-in quick objective, or a manually supplied local translation | `"rotated"` | Preserves the old quick surface by computing `center = t @ R` separately for each row |
| Manually assigned world center, or a result intended to reproduce old ordinary evaluation | `"world"` | Keeps the numbers and confirms their meaning |
| Unknown, mixed, or produced by a custom plugin | Investigate first | Check the original fit code, angles and reference points. Do not guess from the magnitude or file date |

## Make a separate copy

```python
from gal3d.optimization.result import ModelResult

old = ModelResult.load_from_file("original.h5", group_path="fit")
if old.shift_euler_convention is None and old.structure.coordinate_name == "ShiftEuler":
    # Use this choice only after confirming the origin of every row.
    resolved = old.resolve_shift_euler(source_frame="rotated")
    resolved.save_to_file("resolved.h5", group_path="fit", overwrite=False)
```

For a known world-center model use `old.resolve_shift_euler(source_frame="world")`
instead. Both calls return a separate result in memory and perform **no file
writes**. Use a new filename and the actual group path (default `"/"`).
A tagged model cannot be resolved again. New built-in results store
`meta.shift_euler_convention` as `world-zyx-rad-v1` for the default sequence.
An unsupported convention is rejected. The selective column reader returns
the stored data verbatim and does not run the migration.

Keep the original archive. Saving a result exports a selection of fields.
It does not duplicate sibling groups, custom file metadata or every optional
dataset. Pass `info_keys`, `result_keys` and `metadata` explicitly when needed.
The original fitted sample is not part of the default export. If old files
omit constrained columns, pass the original structure to `load_from_file`
to supply the missing rules. A row missing an unrecoverable parameter cannot
be migrated.

The rotated option produces **evaluation snapshots**. The old component
bounds form an angle-dependent rotated box. Correct uncertainty propagation
requires joint center and angle covariance. The conversion therefore sets
equal center bounds, reports center errors as `NaN`, materializes old constraints
as values and keeps only available cost, success and evaluation/iteration counts
from the original solver. It does not attach old Jacobians or covariance to
the new coordinates. Load these snapshots without an old constrained template.
For new inference, refit the original observations with a fresh structure,
world-frame seeds, physically appropriate bounds and constraints. A fit that
hit a bound can change shape, even when the stored surface converts exactly.

## Derivatives and sequences

For the default extrinsic sequence `zyx`, the active rotation on a column
vector is $R=R_x(\gamma)R_y(\beta)R_z(\alpha)$. Let $D_i$ differentiate the
corresponding factor in this product. The `ShiftEuler` translation block is
$-R$ and angle column $i$ is $D_i(p-c)$. For `EulerShift` the block is $-I$
and the angle column is $D_i p$. Each parameter contributes an `(N, 3)`
array in `PN` order. Use float64 positions of that shape for the fast APIs.

Standalone coordinate instances accept `seq`. Pass the same `seq=` explicitly
to class-level `quick_*` methods for non-default sequences. Structures use the
plugin class's sequence. Do not mutate the class sequence while models are in
use. Custom coordinate plugins must define the meaning of their own legacy
parameters. The migration helper only handles the built-in `ShiftEuler`.

Derivatives use the supplied angles even outside the principal range or at
gimbal lock. At singular poses the three angle directions can be linearly
dependent. A rotation created from a matrix has no original tuple, so the
derivative helper uses principal angles in radians.

Geometry Jacobians are in the physical semiaxis basis `a, b, c`. Apply the
chain rule for the fitted ellipticities. For `Ellipsoid_S` at a zero coordinate,
the derivatives of that axis length and exponent are zero. Its spatial
derivative is zero above exponent 0.5 and undefined (`NaN`) at or below 0.5.
A coordinate or geometry Jacobian alone is insufficient for a weighted,
normalized residual.
