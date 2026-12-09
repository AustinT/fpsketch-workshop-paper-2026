"""Shared code for the fpsketch paper experiments (section 5 and appendix D).

Every script in `experiments/` imports from here, so that all experiments use
the same data split, fingerprints, method implementations, metrics, timing
protocol and plotting style.

    config   constants and paths
    data     ZINC split, RDKit fingerprints -> COO arrays, on-disk cache, exact T
    hashing  splitmix64 / subkey helpers (the same hashing scheme as fpsketch)
    methods  every compression method: encoder (numpy, CPU) + similarity (torch)
    metrics  per-seed accuracy metrics of an estimated similarity matrix
    timing   timing protocol and hardware/software info
    plotting figure style, one fixed colour per method
"""
