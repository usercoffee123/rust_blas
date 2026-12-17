/***************************************************************************
Copyright (c) 2026, The OpenBLAS Project
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in
the documentation and/or other materials provided with the
distribution.
3. Neither the name of the OpenBLAS project nor the names of
its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE OPENBLAS PROJECT OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/

// The strided register-list load and ZA accumulation are adapted from
// OpenBLAS kernel/arm64/gemv_t_sme2.c. The callers handle reduction and
// the BLAS alpha/beta epilogue for their scalar types.

// A group of four ZA vectors holds four independent output rows.
// The SME2 strided register-list loads feed each depth vector's FMLA
// directly, avoiding shuffles between loading the rows and accumulating.
static inline __attribute__((always_inline))
void short_dot_panel(const DOT_SCALAR *a, size_t row_bytes, const DOT_SCALAR *x,
                     size_t remaining) __arm_streaming __arm_inout("za") {
    __asm__ volatile(
        "whilelt pn8." DOT_LANE ", xzr, %[remaining], vlx4\n"
        DOT_LOAD " {z0." DOT_LANE "-z3." DOT_LANE "}, pn8/z, [%[x]]\n"
        "mov x9, %[a]\n"
        "mov w8, #0\n"
        "1:\n"
        "add x10, x9, %[stride]\n"
        "add x11, x10, %[stride]\n"
        "add x12, x11, %[stride]\n"
        DOT_LOAD " {z16." DOT_LANE ", z20." DOT_LANE ", z24." DOT_LANE ", z28." DOT_LANE "}, pn8/z, [x9]\n"
        DOT_LOAD " {z17." DOT_LANE ", z21." DOT_LANE ", z25." DOT_LANE ", z29." DOT_LANE "}, pn8/z, [x10]\n"
        DOT_LOAD " {z18." DOT_LANE ", z22." DOT_LANE ", z26." DOT_LANE ", z30." DOT_LANE "}, pn8/z, [x11]\n"
        DOT_LOAD " {z19." DOT_LANE ", z23." DOT_LANE ", z27." DOT_LANE ", z31." DOT_LANE "}, pn8/z, [x12]\n"
        "fmla za." DOT_LANE "[w8, 0, vgx4], {z16." DOT_LANE "-z19." DOT_LANE "}, z0." DOT_LANE "\n"
        "fmla za." DOT_LANE "[w8, 0, vgx4], {z20." DOT_LANE "-z23." DOT_LANE "}, z1." DOT_LANE "\n"
        "fmla za." DOT_LANE "[w8, 0, vgx4], {z24." DOT_LANE "-z27." DOT_LANE "}, z2." DOT_LANE "\n"
        "fmla za." DOT_LANE "[w8, 0, vgx4], {z28." DOT_LANE "-z31." DOT_LANE "}, z3." DOT_LANE "\n"
        "add x9, x12, %[stride]\n"
        "add w8, w8, #1\n"
        "cmp w8, #4\n"
        "b.lo 1b"
        :
        : [a] "r"(a), [stride] "r"(row_bytes), [x] "r"(x),
          [remaining] "r"(remaining)
        : "x8", "x9", "x10", "x11", "x12", "p8", "z0", "z1", "z2", "z3",
          "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23",
          "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31",
          "za", "cc", "memory");
}
