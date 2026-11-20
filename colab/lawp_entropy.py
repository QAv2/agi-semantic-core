#!/usr/bin/env python3
"""Law P suite — the two entropy sources the receiver samples its tokens from.

Every token the receiver writes is chosen by inverse-CDF sampling on ONE
uniform number (lawp_logic.nucleus_pick). The replay audit shows the output is
a function of those uniforms alone, so the uniforms are the only physical door
a shared field could act through. Two arms, randomized per trial:

  physical  Intel RDSEED, read live at each token: the CPU's on-die entropy
            source (thermal noise in a metastable circuit, conditioned), the
            seed-grade output (NIST SP 800-90B entropy source), not the
            RDRAND DRBG.
  os        os.urandom: the kernel CSPRNG (ChaCha20), a deterministic stream
            expanded from a seed the kernel planted earlier.

No fallback between sources, ever: if the physical source is missing or
fails, the trial errors and the block stops. A silent substitution would be a
change of instrument mid-block.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

U_BITS = 53                         # uniform = (64-bit draw >> 11) / 2**53, exact in float64
U_SCALE = float(1 << U_BITS)

_C_SRC = r"""
#include <immintrin.h>
#include <stdint.h>
int lawp_rdseed64(uint64_t *out, int retries) {
    for (int i = 0; i < retries; i++) {
        unsigned long long v;
        if (_rdseed64_step(&v)) { *out = (uint64_t)v; return 1; }
        _mm_pause();
    }
    return 0;
}
"""


def u_from_int(x):
    return (x >> (64 - U_BITS)) & ((1 << U_BITS) - 1)


def to_unit(u53):
    return u53 / U_SCALE


class OsSource:
    name = "os_urandom"
    arm = "os"

    def u53(self):
        return u_from_int(int.from_bytes(os.urandom(8), "big"))


class RdseedSource:
    name = "intel_rdseed"
    arm = "physical"
    RETRIES = 1000

    def __init__(self, cache_dir=None):
        if "rdseed" not in cpu_flags():
            raise RuntimeError("this CPU does not expose RDSEED; the physical arm cannot run "
                               "here (no fallback by design)")
        cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "lawp_rdseed")
        os.makedirs(cache_dir, exist_ok=True)
        tag = hashlib.sha256(_C_SRC.encode()).hexdigest()[:12]
        so = os.path.join(cache_dir, f"lawp_rdseed_{tag}.so")
        if not os.path.exists(so):
            src = os.path.join(cache_dir, f"lawp_rdseed_{tag}.c")
            with open(src, "w") as f:
                f.write(_C_SRC)
            tmp = f"{so}.{os.getpid()}.tmp"            # two workers may compile at once
            subprocess.run(["gcc", "-O2", "-mrdseed", "-shared", "-fPIC", "-o", tmp, src],
                           check=True, capture_output=True)
            os.replace(tmp, so)
        self._lib = ctypes.CDLL(so)
        self._lib.lawp_rdseed64.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        self._lib.lawp_rdseed64.restype = ctypes.c_int
        self._buf = ctypes.c_uint64()
        self.n_draws = 0

    def raw64(self):
        if not self._lib.lawp_rdseed64(ctypes.byref(self._buf), self.RETRIES):
            raise RuntimeError(f"RDSEED failed {self.RETRIES} times in a row (entropy source "
                               "depleted or blocked); no fallback by design")
        self.n_draws += 1
        return int(self._buf.value)

    def u53(self):
        return u_from_int(self.raw64())


def cpu_flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def make_source(arm, cache_dir=None):
    if arm == "physical":
        return RdseedSource(cache_dir)
    if arm == "os":
        return OsSource()
    raise ValueError(f"unknown arm {arm!r}")


def health(source, n=4096):
    """Sanity, not certification: per-bit frequency and byte chi-square on n
    draws, plus a stuck-value check (a trapped or virtualised instruction can
    return constants)."""
    vals = [source.u53() for _ in range(n)]
    bits = [sum((v >> b) & 1 for v in vals) / n for b in range(U_BITS)]
    counts = [0] * 256
    for v in vals:
        for k in range(6):                      # the 6 full bytes of a 53-bit value
            counts[(v >> (8 * k)) & 0xFF] += 1
    exp = 6 * n / 256
    chi2 = sum((c - exp) ** 2 / exp for c in counts)
    distinct = len(set(vals))
    ok = distinct == n and all(0.45 < b < 0.55 for b in bits) and chi2 < 340   # df 255, p ~ .0003
    return {"source": source.name, "n": n, "distinct": distinct,
            "bit_freq_min": round(min(bits), 4), "bit_freq_max": round(max(bits), 4),
            "byte_chi2_df255": round(chi2, 1), "pass": ok}
