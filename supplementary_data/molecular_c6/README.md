# Molecular C6 coefficients

Raw isotropic molecular C6 coefficients of water, methanol and benzene, before damping and before C8 and C10 are
folded into the effective LJ parameters, compared with dipole oscillator strength reference values (SI Table S5).

`molecular_c6.py` writes `molecular_c6.csv` from B3LYP/cc-pVTZ wavefunctions at the same geometry:

- postg: conventional XDM (Hirshfeld moments and volume-scaled polarizabilities).
- MBIS volume-scaled: MBIS moments and free-atom polarizabilities scaled by MBIS volumes.
- EMLE screened: MBIS moments and EMLE screened polarizabilities.

`cc-pVTZ/` contains the ORCA inputs and outputs, postg outputs and PyXDM (v0.1.1) MBIS results for each molecule;
`free-atom-cc-pVTZ/` contains the free-atom MBIS volumes used for the volume scaling.
