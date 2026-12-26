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
    result = subprocess.run(
        ["pkgutil", "--pkg-info=com.apple.pkg.CLTools_Executables"], check=False, capture_output=True, text=True
    )
    try:
        version_line = result.stdout.split("\n")[1]
        version = version_line.split(" ")[1]
        return int(version.split(".")[0])
    except (IndexError, ValueError):
        return 0


def xcode_fix_needed():
    return is_macos() and get_xcode_version() >= 15


# Platform-specific compiler settings
if is_windows():
    # MSVC compiler flags
    openmp_args = ["/openmp"]
    optimization_flags = ["/O2", "/fp:fast"]
    extra_compile_args = ["/std:c++14"] + openmp_args + optimization_flags
    extra_link_args = []  # MSVC handles OpenMP linking automatically
else:
    # GCC/Clang compiler flags
    openmp_args = ["-fopenmp"]
    # -ffast-math enables -ffinite-math-only which makes NaN/Inf propagation
    # undefined behaviour (e.g. NaN-x can become 0).  -fno-finite-math-only
    # restores correct IEEE 754 NaN semantics while keeping the other
    # optimizations: -fno-math-errno (vectorized math), FMA, reciprocal approx.
    optimization_flags = ["-O3", "-march=native", "-ffast-math", "-fno-finite-math-only"]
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


def native(module, *sources, language=None, local_headers=False, precise=False):
    """Build one Cython module and any neighboring handwritten sources."""
    path = "src/" + module.replace(".", "/")
    directory = path.rsplit("/", 1)[0]
    compile_args = extra_compile_args
    link_args = extra_link_args
    if precise:
        # The interval bounds and safeguarded root solver rely on IEEE arithmetic.
        compile_args = ["/std:c++14", "/O2", "/fp:precise"] if is_windows() else ["-std=c++14", "-O3", "-fno-fast-math"]
        link_args = []
    return Extension(
        module,
        sources=[path + ".pyx", *(f"{directory}/{name}" for name in sources)],
        include_dirs=[numpy.get_include(), directory] if local_headers else [numpy.get_include()],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        language=language,
    )


setup(
    ext_modules=[
        native(
            "gal3d.decomposition._kernels_cy", "density_kernels.cpp", language="c++", local_headers=True, precise=True
        ),
        native("gal3d.shape.geometry_plugins.ellipsoid_s_cy", "ellipsoid_s.c"),
        native("gal3d.shape.geometry_plugins.ellipsoid_cy"),
        native("gal3d.shape.fns_cy"),
        native("gal3d.util.array_operate_cy"),
        native("gal3d.field.spherical_field.util_cy"),
        native("gal3d.point.util_cy"),
        native("gal3d.point.density_estimator_plugins.compute_pa_cy", local_headers=True),
        native("gal3d.field.spherical_field.ray.lu_mono_cy", "pchip.cpp", language="c++", local_headers=True),
        native("gal3d.visualization.render_wrapper", "render.cpp", local_headers=True),
    ],
    cmdclass={"build_ext": build_ext},
)
