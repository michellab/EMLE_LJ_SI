# Fine-tuning of the EMLE/XDM LJ parameters

- `ligand_patched_species_iter2_c6_updated_sigma_scale.mat`: the EMLE/XDM-EXP model used for all EMLE/XDM-EXP free energies reported in the paper and for the aqueous trajectories behind the donor RDFs.
- `ligand_patched_static_only_xdm_sigma_ones.mat`: the EMLE/XDM starting model with all σ scaling factors set to one.
- `rvdw_fine_tuning.ipynb`: defines the fine-tuning objective.
  - By default (`TRAIN = False`) it loads the EMLE/XDM-EXP model above and evaluates it on the fine-tuning data.
  - The figures it saves (`lj_*.pdf`) show this evaluation.
  - With `TRAIN = True` it refits the parameters with the objective and writes them to `ligand_patched_species_iter2_c6_updated_sigma_scale_refit.mat`. A refit may not reproduce the reported parameters exactly.

The notebook reads `process_trajs/processed_traj_data_{WAT,CHX}.pkl`, which are processed from the EMLE/XDM trajectories. These files are not included in this repository because of their size.
