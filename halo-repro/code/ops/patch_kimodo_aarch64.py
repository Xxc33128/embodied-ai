"""Guard kimodo's x86 SIMD flags for aarch64 builds (MotionCorrection/CMakeLists.txt)."""
import sys

path = "/data/halo/src/kimodo/MotionCorrection/CMakeLists.txt"
s = open(path).read()
old = "    target_compile_options(motion_correction_cpp_base PRIVATE -Wall -Wextra -msse4.1 -mavx)"
new = (
    '    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)")\n'
    "        target_compile_options(motion_correction_cpp_base PRIVATE -Wall -Wextra -msse4.1 -mavx)\n"
    "    else()\n"
    "        target_compile_options(motion_correction_cpp_base PRIVATE -Wall -Wextra)\n"
    "    endif()"
)
if "x86_64" in s:
    print("already patched")
    sys.exit(0)
assert old in s, "pattern not found"
open(path, "w").write(s.replace(old, new, 1))
print("patched ok")
