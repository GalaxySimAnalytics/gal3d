import platform
import subprocess

import numpy
from Cython.Build import build_ext
from setuptools import Extension, setup


def is_macos():
    return platform.system() == "Darwin"

def is_windows():
    return platform.system() == "Windows"

def get_xcode_version():
    result = subprocess.run(["pkgutil", "--pkg-info=com.apple.pkg.CLTools_Executables"], check=False, capture_output=True, text=True)
    try:
        version_line = result.stdout.split("\n")[1]
        version = version_line.split(" ")[1]
    except IndexError:
        return 0 # looks like xcode-cltools not installed? try to proceed anyway
    return version

def xcode_fix_needed():
    if is_macos() and int(get_xcode_version().split(".")[0]) >= 15:
        return True
    else:
        return False


# Platform-specific compiler settings
if is_windows():
    # MSVC compiler flags
    openmp_args = ["/openmp"]
    optimization_flags = ["/O2", "/fp:fast"]
    extra_compile_args = ["/std:c++14"] + openmp_args + optimization_flags
    extra_link_args = [] # MSVC handles OpenMP linking automatically
else:
    # GCC/Clang compiler flags
    openmp_args = ["-fopenmp"]
    # -ffast-math enables -ffinite-math-only which makes NaN/Inf propagation
    # undefined behaviour (e.g. NaN-x can become 0).  -fno-finite-math-only
    # restores correct IEEE 754 NaN semantics while keeping the other
    # optimizations: -fno-math-errno (vectorized math), FMA, reciprocal approx.
    optimization_flags = ['-O3', '-march=native', '-ffast-math', '-fno-finite-math-only']
    extra_compile_args = openmp_args + optimization_flags
    extra_link_args = openmp_args + optimization_flags + ["-std=c++14"]
    # -ffast-math causes GCC to generate vectorized math calls (_ZGVdN4v_sin etc.)
    # which live in glibc's libmvec (Linux only, not available on macOS).
    if not is_macos():
        extra_link_args.append("-lmvec")

# https://mac.r-project.org/openmp/
if xcode_fix_needed():
    # workaround for XCode bug FB13097713
    # https://developer.apple.com/documentation/xcode-release-notes/xcode-15-release-notes#Linking
    extra_link_args += ["-Wl,-ld_classic"]

#optimization_flags = ['-O3','-march=native', '-ffast-math'] # '-march=native'
#define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
#extra_link_args = extra_link_args + optimization_flags

incdir = [numpy.get_include()]


ellipsoid_s = Extension(
    name="gal3d.shape.geometry_plugins.ellipsoid_s_cy",
    sources=["src/gal3d/shape/geometry_plugins/ellipsoid_s_cy.pyx", "src/gal3d/shape/geometry_plugins/ellipsoid_s.c"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)


ellipsoid = Extension(
    name="gal3d.shape.geometry_plugins.ellipsoid_cy",
    sources=["src/gal3d/shape/geometry_plugins/ellipsoid_cy.pyx"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)


fns_error = Extension(
    name="gal3d.shape.fns_cy",
    sources=["src/gal3d/shape/fns_cy.pyx"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

array_operate = Extension(
    name="gal3d.util.array_operate_cy",
    sources=["src/gal3d/util/array_operate_cy.pyx"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)


spherical_field_util = Extension(
    "gal3d.field.spherical_field.util_cy",
    ["src/gal3d/field/spherical_field/util_cy.pyx"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)


point_util = Extension(
    "gal3d.point.util_cy",
    ["src/gal3d/point/util_cy.pyx"],
    include_dirs=incdir,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

density_estimate = Extension(
    name="gal3d.point.density_estimator_plugins.compute_pa_cy",
    sources=["src/gal3d/point/density_estimator_plugins/compute_pa_cy.pyx"],
    include_dirs=incdir + ["src/gal3d/point/density_estimator_plugins"],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)


monotonic_interpolate = Extension(
    name="gal3d.field.spherical_field.ray.lu_mono_cy",
    sources=[
        "src/gal3d/field/spherical_field/ray/lu_mono_cy.pyx",
        "src/gal3d/field/spherical_field/ray/pchip.cpp"
    ],
    include_dirs=incdir + ["src/gal3d/field/spherical_field/ray"],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
    language="c++",
)


sph_render = Extension(
    name="gal3d.visualization.render_wrapper",
    sources=[
        "src/gal3d/visualization/render_wrapper.pyx",
        "src/gal3d/visualization/render.cpp"
    ],
    include_dirs=incdir + ["src/gal3d/visualization"],
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
   # language="c++",
)

extensions =[
    ellipsoid_s,
    ellipsoid,
    fns_error,
    array_operate,
    spherical_field_util,
    point_util,
    density_estimate,
    monotonic_interpolate,
    sph_render,
]

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": build_ext},
)
