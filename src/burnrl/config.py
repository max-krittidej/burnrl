"""Simulator and cohort settings (protocol V5 §3.2, §3.5, §3.6).

Every number the simulator uses lives here. Values that differ from protocol V5
are marked DEVIATION and listed in `DEVIATIONS`, which the calibration report
copies into its README sheet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from pathlib import Path

MASTER_SEED = 20261121

# Run 3 ("combined" model), the primary run. The protocol V5 simulator (run 2 code), used only for the
# structural check of the bedside rule, is in src/protocol_v5_sim/.
RUN = "run3_combined"
OUTPUTS = Path(__file__).resolve().parents[2] / "runs" / RUN

# Protocol §3.5 seed ranges. Each name gets an independent stream derived from
# the master seed, so adding or resizing one cohort never changes another.
SEED_RANGES = {
    "train": 1,
    "calibration": 2,
    "test": 3,
    "validation": 4,
    "face_validation": 5,
}


@dataclass(frozen=True)
class SimConfig:
    """Fixed structural settings of the 2-compartment model (Table 2 + §3.2)."""

    # Time frame. Hours are counted from injury. Fluid starts at t_start and the
    # episode has n_hours hourly decisions, i.e. it covers [t_start, t_start+48).
    t_start: float = 1.0
    n_hours: int = 48
    dt: float = 0.1  # RK4 step (h)

    # Compartments (mL/kg)
    v1_0: float = 45.0  # baseline intravascular volume
    v1_init_frac: float = 0.85  # V1 at t_start, as a fraction of v1_0 (leak during hour 0-1)
    v2_init: float = 0.0

    # Exchange (/h)
    k_base: float = 0.002
    k_lymph: float = 0.010
    tbsa_ref: float = 40.0
    inh_factor: float = 0.3

    # Kidney (burnsim V5 P1; replaces the protocol's logistic UO_max 1.6, width 0.025):
    #   u* = uo_slope*uo_width*ln(1 + exp((V1/v1_0 - theta)/uo_width))         [mL/kg/h]
    #   UO_target = K_renal * u*/(1 + u*/uo_soft);  dUO/dt = (UO_target - UO)/tau_renal
    uo_slope: float = 15.0  # mL/kg/h per unit V1/V1_0 well above theta; 0.2 -> 1.0 over ~10 % of V1
    uo_width: float = 0.05
    uo_soft: float = 6.0  # gradual limit, mL/kg/h (no hard ceiling)
    tau_renal: float = 0.5  # h

    # Losses (burnsim V5 P3). Evaporative E = (25 + %TBSA) * BSA mL/h; V2's share
    # g = evap_v2_max * V2/(V2 + evap_v2_half) fades as V2 empties, the rest is from V1.
    evap_v2_max: float = 0.5
    evap_v2_half: float = 5.0  # mL/kg
    insensible: float = 0.4  # mL/kg/h, from V1

    # Measured UO (burnsim V5 P4): true x (1 + AR(1) eps), read to the nearest 5 mL per hour.
    # Used for every arm and in training; outcomes and the reward use true UO.
    obs_sigma: float = 0.12
    obs_phi: float = 0.5
    obs_round_ml: float = 5.0

    # Infusion (mL/kg/h)
    rate_min: float = 0.25
    rate_max: float = 10.0

    # UO target band (mL/kg/h)
    uo_lo: float = 0.5
    uo_hi: float = 1.0

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PopulationConfig:
    """Distributions for sampling virtual patients (Table 2 + Table 4)."""

    # Demographics, matched to burnsim.py V5 (23 Nov 2026) so both codes generate
    # identical patients from the same seed range. Truncation is by rejection.
    p_male: float = 0.65
    age_mean: float = 38.843  # truncated to 18-69 -> mean about 40
    age_sd: float = 13.0
    age_lo: float = 18.0
    age_hi: float = 69.0
    weight_male: tuple[float, float] = (63.7, 12.3)  # (mean, SD) kg
    weight_female: tuple[float, float] = (56.2, 10.6)
    weight_lo: float = 40.0
    weight_hi: float = 110.0
    height_male_cm: float = 170.0  # fixed, for DuBois BSA only (assumption)
    height_female_cm: float = 158.0
    tbsa_lo: float = 20.0
    tbsa_hi: float = 70.0
    p_inhalation: float = 0.15

    # Physiology (the two marked "calibrate" are fitted in calibrate.py)
    k0_median: float = 0.30  # calibrate
    k0_logsd: float = 0.25  # fixed (Table 2)
    z_k0_clip: float = 2.0  # z for k_leak,0 clipped to +/-2 SD (burnsim V5 P2)
    theta: float = 0.93  # calibrate
    tau_lo: float = 6.0
    tau_hi: float = 12.0
    k_renal_mean: float = 1.0
    k_renal_sd: float = 0.10
    k_renal_lo: float = 0.7  # clipped (not truncated) to 0.7-1.3 (burnsim V5 P2)
    k_renal_hi: float = 1.3

    def with_(self, **kw) -> "PopulationConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ArmConfig:
    """Resuscitation arm settings (Table 5)."""

    parkland_ml_kg_pct: float = 4.0
    brooke_ml_kg_pct: float = 2.0
    first_half_until: float = 8.0  # h after injury
    day1_until: float = 24.0  # h after injury
    maintenance_rate: float = 1.5  # mL/kg/h after 24 h, open-loop arms
    titration_step: float = 0.20


@dataclass(frozen=True)
class RLConfig:
    """PPO environment and training settings (protocol §3.7).

    Scales marked "assumption" are not specified by the protocol; they only map
    the state to roughly 0-1 and do not change what the agent can observe.
    """

    action_pcts: tuple[float, ...] = (-0.20, -0.10, 0.0, 0.10, 0.20)
    noop_action: int = 2

    # Reward
    r_in_band: float = 1.0
    r_oliguria: float = -1.0
    r_over: float = -0.5
    vol_lambda: float = 0.1  # x rate/vol_scale
    vol_scale: float = 10.0  # protocol's "rate / 10"
    r_change: float = -0.1

    # Starting formula for training episodes (protocol: Parkland only; A5 is the
    # same policy started at the Brooke rate). Several names = drawn per episode.
    train_starts: tuple[str, ...] = ("parkland",)

    # State normalisation (assumption): value / scale, clipped to [0, 1]
    obs_uo_scale: float = 4.0  # no UO ceiling any more; keeps overload up to 4 mL/kg/h distinguishable
    obs_rate_scale: float = 10.0  # = rate cap
    obs_cumvol_scale: float = 12.0  # mL/kg/%TBSA; Parkland 48 h is ~5-6

    # Training (SB3 defaults otherwise)
    total_timesteps: int = 1_000_000
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    def as_dict(self) -> dict:
        return asdict(self)


# Run 2 (strict protocol V5). Only items the protocol leaves open or that could
# not be followed are listed. The first run, with 13 deviations, is archived in
# runs/run1_with_deviations/ (code + outputs).
DEVIATIONS = [
    ("Solver", "solve_ivp RK45", "fixed-step RK4, dt 0.1 h",
     "Vectorised over patients (needed for grid search and RL speed). Agreement with RK45 is checked in tests/test_model.py."),
    ("Calibration loss", "not specified ('approximates the targets in Table 3')",
     "grid points ranked by the number of Table 3 calibration criteria met (C1, C2), then by squared relative error of the median vs 3.2",
     "Operationalises 'approximates the targets' with the pre-specified pass criteria; k_leak,0 log-SD fixed at 0.25 as in Table 2."),
    ("theta grid", "free (initial 0.93)", "grid 0.80-1.10",
     "The protocol gives no range; the grid is wide enough that the fit is checked for lying on its edge."),
    ("BSA", "not specified", "DuBois with a fixed sex-specific height (male 170 cm, female 158 cm)",
     "Matched to burnsim.py V5 (23 Nov 2026); the cohort has no height. Run 2 used Livingston-Lee 0.1173*W^0.6466."),
    ("Virtual patients", "Table 4: weight, %TBSA, inhalation, k_leak,0, tau, K_renal",
     "generated as burnsim.py V5: sex (65% male), age TruncNormal(38.8, 13) 18-69, sex-specific weight TruncNormal "
     "(M 63.7/12.3, F 56.2/10.6) 40-110 by rejection, inhalation 15%, z for k_leak,0 clipped +/-2, K_renal clipped 0.7-1.3",
     "So the burnrl and burnsim codes produce identical patients from the same seed range. Run 2 (single weight N(62, 11), "
     "inhalation 20%, no clipping) was generated with the earlier cohort code, archived in runs/run2_strict_v5/burnrl/."),
    ("Time convention", "not specified", "hours from injury; fluid and the leak clock both on that axis; episode = hours 1-49",
     "Parkland's first half is given by hour 8 after injury (ABA practice), so over 7 h when fluid starts at hour 1. 24-h volume = fluid given in hours 1-24."),
    ("Titrated arms (A2, A3)", "initial rate 'same as A1' / 'same schedule as A1', +/-20 % on UO for 48 h",
     "start at the A1 (A3: Brooke) rate, then free +/-20 % titration; the hour-8 and hour-24 schedule steps are not applied",
     "So A4 vs A2 differs only in the titration policy (protocol 3.6), as in burnsim.py. Run 2 also applied the schedule steps; "
     "that reading is reported as a sensitivity analysis."),
    ("Kidney (run 3)", "UO = K_renal x 1.6 x expit((V1/V1_0 - theta)/0.025), instantaneous",
     "burnsim V5 softplus: u* = 15 x 0.05 x ln(1+exp((V1/V1_0 - theta)/0.05)), UO_target = K_renal u*/(1+u*/6), "
     "first-order lag tau_renal 0.5 h",
     "Targets two suspected simulator artifacts: the 0.5-1.0 band spanned ~3 % of V1 (a knife edge on which +/-20 % "
     "titration oscillates) and UO hit a hard ceiling so overload was invisible; with no lag one reading pinned V1."),
    ("Losses (run 3)", "E split 30 % from V1, 70 % from V2; no other loss",
     "V2's share of E = 0.5 x V2/(V2 + 5 mL/kg), rest from V1; insensible loss 0.4 mL/kg/h from V1; mass balance tracked",
     "With a fixed 70 % from V2, V2 went negative once leak faded (non-physical state); burnsim V5 P3."),
    ("UO measurement (run 3)", "true UO + N(0, 0.05) mL/kg/h, floored at 0 (training)",
     "true UO x (1 + AR(1) eps, SD 0.12, phi 0.5), read to the nearest 5 mL per hour; all arms and training; "
     "R2 uses SD 0.24 and 0.48 (x2, x4 as in run 2)", "burnsim V5 P4. Correlated error cannot be averaged out from two readings, and rounding "
     "removes sub-mL precision. The reward still uses true UO."),
    ("State scale (run 3)", "UO / 1.6 (= UO_max)", "UO / 4.0", "There is no UO ceiling any more."),
    ("Third test-cohort evaluation", "used once after the policy is locked",
     "run 3 is evaluated on seed range 3, after runs 1 and 2 were. The cohort generator changed, so the 500 patients "
     "differ from those of runs 1-2, but they come from the same random stream",
     "Investigators' decision of 23 Nov 2026. Run 3 was designed after the run 1 and 2 test results were known, so its test "
     "result is not a blind confirmation. Runs 1 and 2 are archived and must be reported."),
    ("Run 3 development", "not applicable",
     "a first run 3 (schedule-step titration) was calibrated, trained and validated, then discarded for the free-titration reading",
     "Decided on validation data before any run 3 test evaluation; outputs in runs/run3_schedule_titration_superseded/."),
]
