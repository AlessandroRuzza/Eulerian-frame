"""Build the compiled core in place:  python setup_core.py build_ext --inplace
(needs Cython and a C++ compiler; eulsim works without it, see eulsim/core.py)."""
import platform

from Cython.Build import cythonize
from setuptools import Extension, setup

ARGS = ["-O3", "-std=c++17"]
if platform.machine().lower() in ("x86_64", "amd64"):
    ARGS.append("-mpopcnt")          # hardware popcount for the bitset rows (any x86-64-v2)

setup(
    name="eulsim-core",
    ext_modules=cythonize(
        [Extension("eulsim._core", ["eulsim/_core.pyx"], language="c++",
                   include_dirs=["eulsim"], depends=["eulsim/_eulcore.hpp"],
                   extra_compile_args=ARGS)],
        compiler_directives={"language_level": "3"},
    ),
)
