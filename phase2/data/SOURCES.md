# Phase II Scientific Data & Solver Provenance (`phase2/data/SOURCES.md`)

All external scientific datasets and verified solvers used in Phase II are recorded below with exact upstream source, commit/version, retrieval date, and any local patches applied.

1. **IST-Lisbon Electron-Neutral Collision Cross-Section Database (LXCat)**
   - **Original Database Citation:** IST-Lisbon database, `www.lxcat.net` (Alves, L. L., *J. Phys.: Conf. Ser.* 565, 012007, 2014).
   - **Retrieved via:** Official LoKI-Suite repository `https://github.com/LoKI-Suite/LoKI-B-cpp`
   - **Git Commit SHA:** `add55181430adec223efcf56233c7139ed40b8d2`
   - **Download Date:** 2026-12-11
   - **Raw Files Used:**
     - `phase2/data/loki/input/Argon/Ar_LXCat.txt` (39 processes: effective momentum transfer, 37 excitations, 1 ionization)
     - `phase2/data/loki/input/Nitrogen/N2_LXCat.txt` + `N2_vib_LXCat.txt` (26 processes: effective momentum transfer, vibrational & electronic excitations, ionization)
     - `phase2/data/loki/input/Helium/He_LXCat.txt` (44 processes: effective momentum transfer, excitations, ionization)

2. **BOLOS Open-Source Two-Term Electron Boltzmann Solver**
   - **Reference Method:** Hagelaar, G. J. M., & Pitchford, L. C. (2005), *Solving the Boltzmann equation to obtain electron transport coefficients and rate coefficients for fluid models*, Plasma Sources Sci. Technol. 14, 722.
   - **Repository:** `https://github.com/aluque/bolos`
   - **Git Commit SHA:** `9a56b002682c8ce764233ce7ff65763c784ac8d0`
   - **Download Date:** 2026-12-11
   - **Minimal Python 3.13 / SciPy 1.18 Compatibility Patches Applied (zero math changes):**
     - `bolos/parser.py`: `fp.next()` → `next(fp)` (lines 76, 78)
     - `bolos/solver.py`: `.iteritems()` → `.items()`, `xrange(` → `range(`, `integrate.simps(` → `integrate.simpson(`, `(str, unicode)` → `str`.

3. **Official CIE Colorimetry, CIE 13.3-1995 CRI, ANSI/IES TM-30-18, and CIE 15:2004 Measured Discharge Spectra**
   - **Library:** `colour-science` v`0.4.7` (installed via PyPI on 2026-12-11 into `/mnt/sda/ubuntu/lkx/papers/paper_con11/env`)
   - **Standard Measured Lamp Spectra Used:** CIE 15:2004 High-Pressure Discharge Illuminants `HP1` (Standard High-Pressure Sodium), `HP2` (Color-Enhanced HPS), `HP3` (High-Pressure Metal Halide / White Discharge).
   - **Metrics Used:** CIE 1931 2° CMFs, Ohno (2013) CCT & CIE 1960 $u,v$ Duv, Official CIE 13.3-1995 CRI $R_a$ (tabulated TCS01–TCS08 + von Kries adaptation), ANSI/IES TM-30-18 Color Fidelity Index $R_f$ and Gamut Index $R_g$.

4. **Published Experimental Positive Column & Cathode Fall Literature Curves (Digitized Reference Points)**
   - **Source:** Raizer, Y. P. (1991), *Gas Discharge Physics*, Springer-Verlag: Table 8.1 (Normal Cathode Fall $V_n$, $p d_n$) and Fig. 8.19 (Schottky positive column $E/p$ vs $pR$ compiled from Francis 1956, *Handbuch der Physik* Vol. 22, and von Engel 1965).
   - **Note:** Digitized reference points are clearly separated from model calibration data (the Boltzmann solver receives ONLY LXCat collision cross-sections $\sigma(\varepsilon)$, ZERO fitting to Raizer Fig. 8.19!).
