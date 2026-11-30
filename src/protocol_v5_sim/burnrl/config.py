"""Simulator and cohort settings (protocol V5 §3.2, §3.5, §3.6).

Every number the simulator uses lives here. Values that differ from protocol V5
are marked DEVIATION and listed in `DEVIATIONS`, which the calibration report
copies into its README sheet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

MASTER_SEED = 20261121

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

    # Kidney: UO = K_renal * uo_max * expit((V1/v1_0 - theta) / uo_width)   [mL/kg/h]
    uo_max: float = 1.6
    uo_width: float = 0.025

    # Evaporative loss E = (25 + %TBSA) * BSA mL/h, split 30 % from V1, 70 % from V2
    evap_frac_v1: float = 0.3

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

    # Demographics
    weight_mean: float = 62.0
    weight_sd: float = 11.0
    weight_lo: float = 40.0
    weight_hi: float = 110.0
    tbsa_lo: float = 20.0
    tbsa_hi: float = 70.0
    p_inhalation: float = 0.20

    # Physiology (the two marked "calibrate" are fitted in calibrate.py)
    k0_median: float = 0.30  # calibrate
    k0_logsd: float = 0.25  # fixed (Table 2)
    theta: float = 0.93  # calibrate
    tau_lo: float = 6.0
    tau_hi: float = 12.0
    k_renal_mean: float = 1.0
    k_renal_sd: float = 0.10
    k_renal_lo: float = 0.6  # truncation, > 4 SD, only guards against nonsense draws
    k_renal_hi: float = 1.4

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

    # Observation noise in training (mL/kg/h)
    uo_noise_sd: float = 0.05

    # State normalisation (assumption): value / scale, clipped to [0, 1]
    obs_uo_scale: float = 1.6  # = UO_max
    obs_rate_scale: float = 10.0  # = rate cap
    obs_cumvol_scale: float = 12.0  # mL/kg/%TBSA; Parkland 48 h is ~5-6

    # Training (SB3 defaults otherwise)
    total_timesteps: int = 1_000_000
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    def as_dict(self) -> dict:
        return asdict(self)


# Run 2 (strict protocol V5). Only items the protocol leaves open or that could
# not be followed are listed. The first run, with 13 deviations, is archived in
# archive/run1_with_deviations/ (code + outputs).
DEVIATIONS = [
    ("Solver", "solve_ivp RK45", "fixed-step RK4, dt 0.1 h",
     "Vectorised over patients (needed for grid search and RL speed). Agreement with RK45 is checked in tests/test_model.py."),
    ("Calibration loss", "not specified ('approximates the targets in Table 3')",
     "grid points ranked by the number of Table 3 calibration criteria met (C1, C2), then by squared relative error of the median vs 3.2",
     "Operationalises 'approximates the targets' with the pre-specified pass criteria; k_leak,0 log-SD fixed at 0.25 as in Table 2."),
    ("theta grid", "free (initial 0.93)", "grid 0.80-1.10",
     "The protocol gives no range; the grid is wide enough that the fit is checked for lying on its edge."),
    ("BSA", "not specified", "Livingston-Lee weight-only formula 0.1173*W^0.6466",
     "No height in the cohort; avoids inventing one."),
    ("Time convention", "not specified", "hours from injury; fluid and the leak clock both on that axis; episode = hours 1-49",
     "Parkland's first half is given by hour 8 after injury (ABA practice), so over 7 h when fluid starts at hour 1. 24-h volume = fluid given in hours 1-24."),
    ("Titrated arms (A2, A3)", "initial rate 'same as A1' / 'same schedule as A1', +/-20 % on UO for 48 h",
     "follow the A1 schedule (step changes at hour 8 and 24) and apply the +/-20 % titration on top: "
     "next rate = current rate x titration factor x A1(t+1)/A1(t), A1 = cap-clipped open-loop schedule",
     "Reading of Table 5: the schedule's step changes are kept and the titration acts multiplicatively, so earlier titration carries over."),
    ("Test cohort opened twice", "used once after the policy is locked",
     "evaluated a second time (run 2) after re-locking a policy trained under strict V5",
     "Run 1 departed from the protocol in 13 ways; the investigators chose to re-run everything as written and make run 2 primary. "
     "Run 1 outputs are archived unchanged and must be reported."),
]
