# Condensed-phase benchmark

Densities and enthalpies of vaporization of propane, butane, isobutane and hexane with OpenFF-2.0.0 and EMLE/XDM LJ
parameters (SI Table S2).

- `predict_properties_alkanes.py`: simulation and analysis script (propane 231 K, butane 273 K, hexane 298 K,
  isobutane 261 K).
- `predict_properties_alkanes.output`: propane and butane results. The hexane and isobutane entries in this file were run
  with the two temperatures exchanged and are superseded.
- `predict_properties_alkanes_hexane_isobutane_rerun.output`: hexane (298 K) and isobutane (261 K) at the corrected
  temperatures, three repeats per model.
- `openff-2.0.0-emle-xdm*.offxml`: force fields with the EMLE/XDM LJ parameters for each molecule.
