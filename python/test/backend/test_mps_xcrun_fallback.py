"""End-to-end test for the Apple MPS backend xcrun metal-as + metallib path.

Disables the MetalASM in-process bridge and forces the xcrun fallback so the
test exercises the AIR-metadata stitching done by
``_ensure_air_module_metadata`` in ``triton/backends/apple/compiler.py``. A
real ``@triton.jit`` kernel must compile to a valid metallib (``MTLB`` magic
header) without ``Module is missing AIR version number`` from ``metallib``.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile

import pytest


_pytestmark_skip_unless_apple = pytest.mark.skipif(
    platform.system() != "Darwin" or not shutil.which("xcrun"),
    reason="requires macOS with xcrun (Apple MPS backend)",
)


@_pytestmark_skip_unless_apple
def test_xcrun_metal_as_fallback_compiles_real_kernel(tmp_path):
    # Triton requires @triton.jit kernels in a real Python file (not a string).
    src_path = tmp_path / "kern.py"
    src_path.write_text(
        "import triton\n"
        "import triton.language as tl\n"
        "@triton.jit\n"
        "def vec_add(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):\n"
        "    pid = tl.program_id(0)\n"
        "    off = pid * BLOCK + tl.arange(0, BLOCK)\n"
        "    mask = off < n\n"
        "    a = tl.load(a_ptr + off, mask=mask)\n"
        "    b = tl.load(b_ptr + off, mask=mask)\n"
        "    tl.store(c_ptr + off, a + b, mask=mask)\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import triton.backends.apple.compiler as ac
        # Force xcrun fallback by disabling MetalASM in-process bridge.
        saved = ac._metalasm_compile
        ac._metalasm_compile = None
        try:
            from kern import vec_add
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource, compile as triton_compile

            target = GPUTarget("mps", "apple_m1", 32)
            signature = {
                "a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
                "n": "i32", "BLOCK": "constexpr",
            }
            src = ASTSource(fn=vec_add, signature=signature, constexprs={"BLOCK": 64})
            compiled = triton_compile(src, target=target)
        finally:
            ac._metalasm_compile = saved
    finally:
        sys.path.remove(str(tmp_path))

    assert compiled.metadata.name == "vec_add"
    metallib = compiled.kernel
    assert isinstance(metallib, (bytes, bytearray))
    assert len(metallib) > 0
    # Apple Metal library magic: "MTLB" in little-endian.
    assert metallib[:4] == b"MTLB", (
        f"expected MTLB magic header, got {metallib[:4]!r}"
    )
