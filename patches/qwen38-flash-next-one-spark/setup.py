from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name="exllamav3_ext_ngram_gather_shim",
    version="0.1.0",
    ext_modules=[CppExtension("exllamav3_ext", ["ngram_gather.cpp"],
                              extra_compile_args=["-O3", "-std=c++17"])],
    cmdclass={"build_ext": BuildExtension},
)
