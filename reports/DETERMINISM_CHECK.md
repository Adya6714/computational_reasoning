# BIND/SHUF determinism check

Single-thread, torch.use_deterministic_algorithms(True), OMP/MKL=1, fresh processes, fixed seed 1.

## BIND repeat pair (1 thread): 70m_s1_BIND_r1 vs 70m_s1_BIND_r2
- env threads: IDENTICAL
- initial weights hash: IDENTICAL
- corpus hash: IDENTICAL
- batch-order hash: IDENTICAL
- loss log (48 entries, every 10 steps): IDENTICAL (bitwise float equality)
- state hash after step 1: IDENTICAL
- state hash after step 10: IDENTICAL
- state hash after step 48: IDENTICAL
- state hash after step 158: IDENTICAL
- state hash after step 316: IDENTICAL
- final tensors: 76/76 bitwise equal; max |diff| 0.000e+00; final hash IDENTICAL
- final eval: 0.9792 vs 0.9792; S 20.1024 vs 20.1024
- train seconds: 6858.7 vs 4873.5
- **first mismatch: NONE (bit-for-bit reproducible)**

## SHUF repeat pair (1 thread): 70m_s1_SHUF_r1 vs 70m_s1_SHUF_r2
- env threads: IDENTICAL
- initial weights hash: IDENTICAL
- corpus hash: IDENTICAL
- batch-order hash: IDENTICAL
- loss log (48 entries, every 10 steps): IDENTICAL (bitwise float equality)
- state hash after step 1: IDENTICAL
- state hash after step 10: IDENTICAL
- state hash after step 48: IDENTICAL
- state hash after step 158: IDENTICAL
- state hash after step 316: IDENTICAL
- final tensors: 76/76 bitwise equal; max |diff| 0.000e+00; final hash IDENTICAL
- final eval: 0.5000 vs 0.5000; S 0.0023 vs 0.0023
- train seconds: 7561.7 vs 7561.7
- **first mismatch: NONE (bit-for-bit reproducible)**
