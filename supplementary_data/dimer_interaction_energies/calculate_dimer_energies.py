"""Generate the S66×8 dimer interaction-energy curves in kcal/mol."""

import argparse
from pathlib import Path

from emle.models import EMLE
import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
CHECKPOINT = (
    HERE.parents[1] / "training/02_fit_xdm_moments_reference"
    / "ligand_patched_static_only_xdm.mat"
)
ANGSTROM_TO_BOHR = 1.8897261258369282
HARTREE_TO_KCAL_MOL = 627.509474
COULOMB_KCAL_ANGSTROM = HARTREE_TO_KCAL_MOL / ANGSTROM_TO_BOHR
OH_RETAINED = 0.05  # Fraction of sqrt(C6) retained on H in the PHR fit.
COMPONENTS = ["electrostatics", "induction", "repulsion", "dispersion", "total"]
SCALES = np.r_[np.arange(86, 130), np.arange(130, 201, 5)] / 100

# The name refers to the monomer assigned to ML in the hybrid calculation.
SYSTEMS = (
    ("water, ML donor", "1_WaterWater", 0),
    ("water, ML acceptor", "1_WaterWater", 1),
    ("methanol, ML donor", "8_MeOHWater", 0),
    ("methanol, ML acceptor", "2_WaterMeOH", 0),
)


def mm_parameters(parameters, elements, xyz):
    """Match the topology parameters to the S66 atom order."""
    if len(elements) == 3 and sorted(elements) == ["H", "H", "O"]:
        rows = parameters.loc[[("water", element) for element in elements]]
    else:
        if sorted(elements) != ["C", "H", "H", "H", "H", "O"]:
            raise ValueError(f"Expected water or methanol, got {elements}")
        heavy = np.flatnonzero(elements != "H")
        distance = np.linalg.norm(xyz[:, None] - xyz[heavy], axis=-1)
        parent = elements[heavy[distance.argmin(axis=1)]]
        sites = np.where(elements == "H", np.char.add("H", parent), elements)
        if sorted(sites) != ["C", "HC", "HC", "HC", "HO", "O"]:
            raise ValueError(f"Unexpected methanol atom assignment {sites}")
        rows = parameters.loc[[("methanol", site) for site in sites]]
    polar_h = rows.index.get_level_values("site").isin(["H", "HO"])
    return rows.to_numpy().T, polar_h


def lj_terms(distances, sigma, epsilon, sigma_mm, epsilon_mm):
    pair_sigma = (sigma[:, None] + sigma_mm) / 2
    pair_epsilon = np.sqrt(epsilon[:, None] * epsilon_mm)
    return pair_lj_terms(distances, pair_sigma, pair_epsilon)


def pair_lj_terms(distances, pair_sigma, pair_epsilon):
    ratio6 = (pair_sigma / distances) ** 6
    repulsion = (4 * pair_epsilon * ratio6**2).sum(axis=(1, 2))
    attraction = (-4 * pair_epsilon * ratio6).sum(axis=(1, 2))
    return repulsion, attraction


@torch.no_grad()
def xdm_parameters(model, elements, equilibrium):
    numbers = torch.tensor([{"H": 1, "C": 6, "O": 8}[e] for e in elements])
    base = model._emle_base
    _, _, _, thole, moments, _, sigma_scale = base(
        numbers[None], torch.tensor(equilibrium[None], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64), calc_A_thole=True, calc_c6=True,
    )
    alpha = base.get_isotropic_polarizabilities_thole(thole).numpy()[0]
    c6 = 0.5 * alpha * moments.numpy()[0]
    r_min = 2 * 2.54 * alpha ** (1 / 7) * sigma_scale.numpy()[0]
    sigma = r_min / (2 ** (1 / 6) * ANGSTROM_TO_BOHR)
    epsilon_factor = HARTREE_TO_KCAL_MOL / (2 * r_min**6)
    return alpha, c6, sigma, epsilon_factor


@torch.no_grad()
def emle_terms(model, elements, solute, solvent, water_charges, equilibrium, polar_h):
    numbers = torch.tensor([{"H": 1, "C": 6, "O": 8}[e] for e in elements])
    xyz = torch.tensor(solute, dtype=torch.float64)
    xyz_mm = torch.tensor(solvent, dtype=torch.float64)
    charges = torch.tensor(water_charges, dtype=torch.float64).expand(len(xyz), -1)
    static, induction, *_ = model(numbers.expand(len(xyz), -1), charges, xyz, xyz_mm)
    _, c6, sigma, epsilon_factor = xdm_parameters(model, elements, equilibrium)
    sqrt_c6_phr = np.sqrt(c6)
    sqrt_c6_phr[elements == "O"] += (1 - OH_RETAINED) * sqrt_c6_phr[polar_h].sum()
    sqrt_c6_phr[polar_h] *= OH_RETAINED
    return (static.numpy() * HARTREE_TO_KCAL_MOL, induction.numpy() * HARTREE_TO_KCAL_MOL,
            sigma, c6 * epsilon_factor, sqrt_c6_phr**2 * epsilon_factor)


def scan_geometry(reference):
    scales = (100 + reference["k_index"].to_numpy()) / 100
    elements = np.array(reference.iloc[0]["elements"].split())
    split = int(reference.iloc[0]["natoms0"])
    xyz = np.stack([np.fromstring(frame, sep=" ").reshape(-1, 3) for frame in reference["xyz"]])
    equilibrium = xyz[scales == 1][0]

    # Fit the rigid translation to the archived geometries.
    offset = scales - 1
    direction = np.einsum("i,ijk->jk", offset, xyz - equilibrium) / (offset @ offset)
    # The archived coordinates are rounded to four decimal places.
    if not np.allclose(equilibrium + offset[:, None, None] * direction, xyz, atol=2e-4, rtol=0):
        raise ValueError("S66×8 geometries do not match the rigid translation")
    dense = equilibrium + (SCALES - 1)[:, None, None] * direction
    # Use the archived coordinates at the reference separations for the error statistics.
    dense[np.searchsorted(SCALES, scales)] = xyz
    return scales, elements, split, equilibrium, dense


def calculation(model, reference, parameters, ml):
    scales, elements, split, equilibrium, dense = scan_geometry(reference)
    axes = (slice(0, split), slice(split, None))
    solute, water = axes[ml], axes[1 - ml]
    (q_mm, s_mm, e_mm), _ = mm_parameters(parameters, elements[water], equilibrium[water])
    (q, s, e), polar_h = mm_parameters(parameters, elements[solute], equilibrium[solute])
    distances = np.linalg.norm(dense[:, solute, None] - dense[:, None, water], axis=-1)

    static, induction, sigma, epsilon, epsilon_phr = emle_terms(
        model, elements[solute], dense[:, solute], dense[:, water], q_mm, equilibrium[solute], polar_h,
    )
    hybrid = []
    for name, depth in (("EMLE/XDM + TIP3P", epsilon), ("EMLE/XDM-PHR + TIP3P", epsilon_phr)):
        repulsion, dispersion = lj_terms(distances, sigma, depth, s_mm, e_mm)
        energies = np.column_stack([static, induction, repulsion, dispersion,
                                    static + induction + repulsion + dispersion])
        hybrid.append((name, SCALES, energies))

    coulomb = COULOMB_KCAL_ANGSTROM * (q[:, None] * q_mm / distances).sum(axis=(1, 2))
    repulsion, dispersion = lj_terms(distances, s, e, s_mm, e_mm)
    mm = np.column_stack([coulomb, np.full(len(SCALES), np.nan), repulsion, dispersion,
                          coulomb + repulsion + dispersion])

    sapt = np.column_stack([
        reference.sapt_es,
        reference.sapt_ind + reference.sapt_exind + reference.sapt_delta_HF,
        reference.sapt_ex,
        reference.sapt_disp + reference.sapt_exdisp_os + reference.sapt_exdisp_ss,
        reference.sapt_all,
    ])
    ccsdt = np.full(sapt.shape, np.nan)
    ccsdt[:, -1] = reference["cbs_CCSD(T)_all"]
    return (
        *hybrid,
        ("OpenFF-2.0.0/TIP3P", SCALES, mm),
        ("SAPT0", scales, sapt),
        ("CCSD(T)/CBS", scales, ccsdt),
    )


def water_xdm_curves(model, reference):
    """Compare direct and mixed effective C6 at the same pair radii."""
    _, elements, split, equilibrium, dense = scan_geometry(reference)
    donor_alpha, donor_c6, donor_sigma, donor_factor = xdm_parameters(
        model, elements[:split], equilibrium[:split],
    )
    acceptor_alpha, acceptor_c6, acceptor_sigma, acceptor_factor = xdm_parameters(
        model, elements[split:], equilibrium[split:],
    )
    distances = np.linalg.norm(dense[:, :split, None] - dense[:, None, split:], axis=-1)
    pair_sigma = (donor_sigma[:, None] + acceptor_sigma) / 2
    alpha_ratio = acceptor_alpha / donor_alpha[:, None]
    direct_c6 = 2 * donor_c6[:, None] * acceptor_c6 / (
        donor_c6[:, None] * alpha_ratio + acceptor_c6 / alpha_ratio
    )
    direct_epsilon = direct_c6 * HARTREE_TO_KCAL_MOL / (
        4 * (pair_sigma * ANGSTROM_TO_BOHR)**6
    )
    mixed_terms = lj_terms(
        distances, donor_sigma, donor_c6 * donor_factor,
        acceptor_sigma, acceptor_c6 * acceptor_factor,
    )

    curves = []
    for name, terms in (
        ("Direct XDM C6", pair_lj_terms(distances, pair_sigma, direct_epsilon)),
        ("EMLE/XDM on both waters", mixed_terms),
    ):
        curves.append(pd.DataFrame({
            "model": name, "r_over_r_eq": SCALES, "repulsion": terms[0], "dispersion": terms[1],
        }))
    return pd.concat(curves, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE.parent / "sapt_analysis/DESS66x8.csv")
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=HERE / "data/dimer_energies.csv")
    parser.add_argument("--water-xdm-output", type=Path, help="Write the two-water XDM comparison CSV")
    args = parser.parse_args()
    reference = pd.read_csv(args.dataset)
    parameters = pd.read_csv(HERE / "data/mm_parameters.csv", index_col=["molecule", "site"])
    model = EMLE(model=str(args.model), method="electrostatic", alpha_mode="reference",
                 device=torch.device("cpu"), dtype=torch.float64)
    curves = []
    for system, dimer, ml in SYSTEMS:
        dimer_data = reference[reference["system_name"] == dimer].sort_values("k_index")
        for name, scales, energies in calculation(model, dimer_data, parameters, ml):
            curve = pd.DataFrame(energies, columns=COMPONENTS)
            curve.insert(0, "r_over_r_eq", scales)
            curve.insert(0, "model", name)
            curve.insert(0, "system", system)
            curves.append(curve)
    pd.concat(curves, ignore_index=True).to_csv(args.output, index=False)
    if args.water_xdm_output:
        water = reference[reference["system_name"] == "1_WaterWater"].sort_values("k_index")
        water_xdm_curves(model, water).to_csv(args.water_xdm_output, index=False)


if __name__ == "__main__":
    main()
