"""Burn resuscitation simulator — V5 (23 Nov 2026), vectorised over patients.

V5 changes (Simulator_Revision_Spec ฉบับที่ 1, 23 Nov 2026; AI pre-review of FV-01..20; old code burnsim_V4_archive.py):
  P1/P2  renal output: the logistic curve with ceiling 1.6 mL/kg/h (width 0.025) is replaced by a softplus curve
         (width 0.05, slope 15 mL/kg/h per unit V1/V10): ~0 when plasma volume is low, 0.2 -> 1.0 mL/kg/h over a
         ~10% change in V1/V10 (spec), with a gradual asymptotic limit u_soft = 6 mL/kg/h (U/(1+U/6)) so that urine
         output keeps responding under overload but does not reach implausible values (>9 mL/kg/h seen without it). A logistic with Umax 3.5 (spec start value) was
         tried first and still saturated at k_renal x Umax under Parkland in large burns (T1/T2 failed).
         First-order renal lag tau_renal = 0.5 h (spec start value 1 h gave slower response and lower TTR under
         Parkland + titration during development).
  P2     z_k0 clipped to +/-2 SD and k_renal to 0.7-1.3 (clipping, not resampling, keeps every patient's draws identical to V4).
  P3     evaporative loss E taken mainly from plasma; interstitial share falls smoothly as V2 empties (no mass lost
         by clipping V2); baseline insensible loss 0.4 mL/kg/h added; mass balance tracked every step.
         BSA uses a fixed sex-specific height (male 170 cm, female 158 cm; assumption).
  P4     observed urine output = true x (1 + AR(1) noise, SD 0.12, phi 0.5), read to the nearest 5 mL per hour.
         Titration rules and the RL agent see only the observed value.
  P5     time zero = burn; fluid starts at 1 h; first half of the formula volume is given by 8 h post-burn (7 h),
         second half over the next 16 h (to 24 h post-burn); horizon = 48 h post-burn (47 hourly decisions).
  P6     titration floor during the first 24 h post-burn: rate >= maintenance (Holliday-Segar) + E.
  T4     open-loop day-2 rate (A1, B0) = maintenance + E instead of a fixed 1.5 mL/kg/h, which was below the
         modelled losses in large burns and produced day-2 anuria in 10% of patients (T4 failed).

Lumped 2-compartment model (mL, h):
  dV1/dt = U - kleak(t)*V1 + klymph*V2 - Ur - (1-g)*E - INS
  dV2/dt = kleak(t)*V1 - klymph*V2 - g*E,          g = fE_V2 * V2/(V2 + v2_half*BW)
  dUr/dt = (Ur_target - Ur)/tau_renal,            Ur_target = k_renal*BW*u/(1 + u/u_soft), u = S*w*ln(1 + exp((V1/V10 - theta)/w))
  kleak(t) = k0*(TBSA/40)*(1+0.3*INH)*exp(-t/tau) + kbase
Integration: fixed-step RK4, dt = 0.1 h, infusion rate constant within each hour.
"""
import numpy as np

VERSION = "V5"
T_START = 1.0          # h after burn when fluid starts
T_END = 48.0           # h after burn, end of horizon
H = int(T_END - T_START)   # 47 hourly decisions
H_DAY1 = int(24 - T_START) # 23 infusion hours fall in the first 24 h post-burn
H_FIRST = int(8 - T_START) # 7 infusion hours fall in the first 8 h post-burn
DT = 0.1
V10_PER_KG = 45.0      # mL/kg baseline plasma volume
INIT_FRAC = 0.85       # initial V1 / V10
FIXED = dict(kbase=0.002, klymph=0.010,
             slope=15.0, sig_w=0.05, tau_renal=0.5, u_soft=6.0,   # P1 [assumptions; theta calibrated]
             insens=0.4, fE_V2=0.5, v2_half=5.0)           # P3 [assumptions]           # P3 [assumptions]
OBS = dict(sigma=0.12, phi=0.5, round_ml=5.0)              # P4 [assumption, spec 0.10-0.15]
HEIGHT_CM = {1: 170.0, 0: 158.0}                           # P3 [assumption]
CLIP = (0.25, 20.0)    # mL/kg/h
Z_CLIP = 2.0; KRENAL_LIM = (0.7, 1.3)
MASTER = 20261121
SEED_OBS = 7           # seed range 7 = observation noise (seed ranges: 1 train, 2 calibration, 3 test, 4 validation, 5 FV sampling, 6 verification T1-T6)

# ---------------------------------------------------------------- cohort (V4 demographics, unchanged)
P_INH = 0.15
P_MALE = 0.65
AGE_LIM = (18, 69); AGE_MU, AGE_SD = 38.843, 13.0
BW_LIM = (40, 110); BW_MALE = (63.7, 12.3); BW_FEMALE = (56.2, 10.6)

def _trunc_normal(rng, mu, sd, lo, hi, n):
    mu = np.broadcast_to(mu, (n,)).astype(float); sd = np.broadcast_to(sd, (n,)).astype(float)
    x = rng.normal(mu, sd); bad = (x < lo) | (x > hi)
    while bad.any():
        x[bad] = rng.normal(mu[bad], sd[bad]); bad = (x < lo) | (x > hi)
    return x

def sample_patients(rng, n, k0_med, k0_sd):
    """Same random draws, in the same order, as V4; V5 only clips z_k0 and k_renal afterwards."""
    male = (rng.random(n) < P_MALE).astype(int)
    age = _trunc_normal(rng, AGE_MU, AGE_SD, *AGE_LIM, n)
    bw = _trunc_normal(rng, np.where(male == 1, BW_MALE[0], BW_FEMALE[0]),
                       np.where(male == 1, BW_MALE[1], BW_FEMALE[1]), *BW_LIM, n)
    c = dict(male=male, age=age, bw=bw,
             tbsa=rng.uniform(20, 70, n),
             inh=(rng.random(n) < P_INH).astype(int),
             z_k0=rng.standard_normal(n),
             tau=rng.uniform(6, 12, n),
             krenal=rng.normal(1.0, 0.10, n))
    c["z_k0"] = np.clip(c["z_k0"], -Z_CLIP, Z_CLIP)
    c["krenal"] = np.clip(c["krenal"], *KRENAL_LIM)
    c["k0"] = k0_med * np.exp(k0_sd * c["z_k0"])
    return c

def make_cohort(n, seed_range, k0_med=0.30, k0_sd=0.25, master=MASTER, prefix="CAL"):
    assert seed_range != 3, "test cohort must not be generated before policy lock"
    rng = np.random.default_rng(np.random.SeedSequence(master, spawn_key=(seed_range,)))
    c = sample_patients(rng, n, k0_med, k0_sd)
    c["id"] = np.array([f"{prefix}-{i+1:03d}" for i in range(n)])
    return c

def bsa(bw, male):
    """DuBois BSA, fixed sex-specific height (assumption)."""
    h = np.where(np.asarray(male) == 1, HEIGHT_CM[1], HEIGHT_CM[0])
    return 0.007184 * bw**0.425 * h**0.725

def maintenance(bw):
    """Holliday-Segar maintenance, mL/h (BW > 20 kg)."""
    return (1500 + 20 * (bw - 20)) / 24

def obs_eps(n, h=H, key=0, rng=None):
    """AR(1) multiplicative noise for observed urine output, shape (n, h). Common random numbers across arms
    (fixed stream per key); the RL training env passes its own rng so every episode gets fresh noise."""
    if rng is None:
        rng = np.random.default_rng(np.random.SeedSequence(MASTER, spawn_key=(SEED_OBS, key)))
    s, phi = OBS["sigma"], OBS["phi"]; e = np.zeros((n, h)); e[:, 0] = rng.normal(0, s, n)
    for t in range(1, h):
        e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi**2) * rng.normal(0, s, n)
    return e

def observe(uo_ml, eps):
    """True hourly urine output (mL) -> observed (mL), read to the nearest 5 mL."""
    x = np.maximum(0.0, uo_ml * (1 + eps))
    return np.round(x / OBS["round_ml"]) * OBS["round_ml"]

# ---------------------------------------------------------------- dynamics
def _params(c, theta):
    p = dict(c); p["theta"] = theta
    p["V10"] = V10_PER_KG * c["bw"]; p["E"] = (25 + c["tbsa"]) * bsa(c["bw"], c["male"])
    p["INS"] = FIXED["insens"] * c["bw"]
    return p

def _ur_target(V1, p):
    """Softplus renal response: ~0 when plasma volume is well below theta, rises smoothly, and keeps rising
    (slope FIXED['slope'] mL/kg/h per unit V1/V10) under overload -> no ceiling (V5 P1)."""
    x = (V1 / p["V10"] - p["theta"]) / FIXED["sig_w"]
    sp = FIXED["slope"] * FIXED["sig_w"] * np.logaddexp(0.0, x)          # mL/kg/h
    return p["krenal"] * p["bw"] * sp / (1.0 + sp / FIXED["u_soft"])     # gradual (asymptotic) limit, no plateau

def leak_shape(t, tau):
    """Capillary-leak time course (unchanged from V4). A sustained-leak variant (plateau to 18-24 h) was tried during
    V5 development and not adopted: it gave no better titration behaviour and high urine output in hours 1-8."""
    return np.exp(-t / tau)

def _deriv(y, t, U, p):
    V1, V2, Ur = y[0], y[1], y[2]
    kl = p["k0"] * (p["tbsa"] / 40) * (1 + 0.3 * p["inh"]) * leak_shape(t, p["tau"]) + FIXED["kbase"]
    V2p = np.maximum(V2, 0.0)
    g = FIXED["fE_V2"] * V2p / (V2p + FIXED["v2_half"] * p["bw"])
    leak = kl * V1; ly = FIXED["klymph"] * V2p
    d1 = U - leak + ly - Ur - (1 - g) * p["E"] - p["INS"]
    d2 = leak - ly - g * p["E"]
    dU = (_ur_target(V1, p) - Ur) / FIXED["tau_renal"]
    # accumulators: input, urine, evaporative, insensible
    return np.stack([d1, d2, dU, np.broadcast_to(U, V1.shape), Ur, np.broadcast_to(p["E"], V1.shape), np.broadcast_to(p["INS"], V1.shape)])

def _init_y(p):
    V1 = INIT_FRAC * p["V10"]; n = V1.size
    return np.stack([V1, np.zeros(n), _ur_target(V1, p), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)])

def _advance(y, rate, h, p):
    """Advance one hour (RK4). Returns new y and mL urine produced in the hour."""
    t0 = T_START + h; uo0 = y[4].copy()
    for s in range(int(round(1 / DT))):
        t = t0 + s * DT
        k1 = _deriv(y, t, rate, p); k2 = _deriv(y + DT/2*k1, t + DT/2, rate, p)
        k3 = _deriv(y + DT/2*k2, t + DT/2, rate, p); k4 = _deriv(y + DT*k3, t + DT, rate, p)
        y = y + DT/6*(k1 + 2*k2 + 2*k3 + k4)
    return y, y[4] - uo0

def formula_rates(c, f, h):
    """Open-loop formula schedule (mL/h) at infusion hour h; time zero = burn (P5)."""
    tot24 = f * c["bw"] * c["tbsa"]
    if h < H_FIRST: return tot24 / 2 / H_FIRST
    if h < H_DAY1: return tot24 / 2 / 16
    return maintenance(c["bw"]) + (25 + c["tbsa"]) * bsa(c["bw"], c["male"])   # day 2: maintenance + evaporative loss (V5; V4 used 1.5 mL/kg/h)

def titration_floor(c, h):
    """P6: during the first 24 h post-burn the titration rule does not go below maintenance + evaporative loss."""
    lo = CLIP[0] * c["bw"]
    if h < H_DAY1:
        return np.maximum(lo, maintenance(c["bw"]) + (25 + c["tbsa"]) * bsa(c["bw"], c["male"]))
    return lo

def simulate(c, arm, theta, start_ml_kg_tbsa=None, noise_key=0, rate_override=None):
    """arm: 'A1' Parkland open-loop, 'A2' Parkland+titration, 'A3' Brooke+titration, 'B0' Brooke open-loop (S3 only).
    rate_override(h, rate) -> rate (mL/h) lets verification tests perturb the schedule.
    Returns dict of hourly arrays shape (n, H): rate, uo (true), uo_obs, V1, V2; plus mass-balance error."""
    n = c["bw"].size; p = _params(c, theta)
    f = {"A1": 4, "A2": 4, "A3": 2, "B0": 2}[arm] if start_ml_kg_tbsa is None else start_ml_kg_tbsa
    lo, hi = CLIP[0] * c["bw"], CLIP[1] * c["bw"]
    rate = np.clip(formula_rates(c, f, 0), lo, hi)
    eps = obs_eps(n, H, noise_key)
    y = _init_y(p); y0 = y.copy()
    out = {k: np.zeros((n, H)) for k in ["rate", "uo", "uo_obs", "V1", "V2"]}
    for h in range(H):
        if arm in ("A1", "B0"):
            rate = np.clip(formula_rates(c, f, h), lo, hi)
        if rate_override is not None:
            rate = rate_override(h, rate)
        y, uo = _advance(y, rate, h, p)
        uo_obs = observe(uo, eps[:, h])
        out["rate"][:, h] = rate; out["uo"][:, h] = uo; out["uo_obs"][:, h] = uo_obs
        out["V1"][:, h] = y[0]; out["V2"][:, h] = y[1]
        if arm in ("A2", "A3"):                            # hourly titration on OBSERVED urine output (protocol 3.6)
            uokg = uo_obs / c["bw"]
            rate = np.where(uokg < 0.5, rate * 1.2, np.where(uokg > 1.0, rate * 0.8, rate))
            rate = np.clip(np.maximum(rate, titration_floor(c, h + 1)), lo, hi)
    tot_in = y[3]
    out["mass_err"] = (y[3] - y[4] - y[5] - y[6] - (y[0] - y0[0]) - (y[1] - y0[1])) / tot_in
    out["E"] = p["E"]; out["INS"] = p["INS"]
    return out

def outcomes(c, o):
    """Volumes by hours post-burn: 24 h = first 23 infusion hours, 48 h = all 47. Urine output outcomes on TRUE values;
    *_obs on observed values."""
    bw, tb = c["bw"][:, None], c["tbsa"]
    uokg = o["uo"] / bw; uob = o["uo_obs"] / bw
    v24 = o["rate"][:, :H_DAY1].sum(1); v48 = o["rate"].sum(1)
    return dict(
        ttr=100 * ((uokg >= 0.5) & (uokg <= 1.0)).mean(1),
        ttr_obs=100 * ((uob >= 0.5) & (uob <= 1.0)).mean(1),
        vol24=v24 / c["bw"] / tb, vol48=v48 / c["bw"] / tb,
        vol24_mlkg=v24 / c["bw"],
        excess6=(v24 / c["bw"] / tb > 6).astype(int),
        ivy=(v24 / c["bw"] > 250).astype(int),
        olig_h=(uokg < 0.5).sum(1), over_h=(uokg > 1.0).sum(1),
        peakV2=o["V2"].max(1) / c["bw"],
        n_changes=(np.abs(np.diff(o["rate"], axis=1)) > 1e-9).sum(1),
        uo_first8=uokg[:, :H_FIRST].mean(1),
    )

def check_integrator(c, theta):
    global DT
    sub = {k: v[:20] for k, v in c.items()}
    a = outcomes(sub, simulate(sub, "A2", theta))["vol24"]
    DT, old = 0.01, DT
    b_ = outcomes(sub, simulate(sub, "A2", theta))["vol24"]
    DT = old
    return float(np.max(np.abs(a - b_) / b_))

# ---------------------------------------------------------------- stepping API for the RL environment
def init_state(c, theta, eps=None):
    """eps: (n, H) measurement noise; default = the same stream simulate() uses (noise_key 0)."""
    p = _params(c, theta)
    return dict(p=p, y=_init_y(p), eps=obs_eps(c["bw"].size, H, 0) if eps is None else eps)

def step_hour(st, rate, h):
    """Advance one hour at constant infusion rate (mL/h). Returns (true mL, observed mL) urine over the hour (n = 1)."""
    st["y"], uo = _advance(st["y"], rate, h, st["p"])
    return float(uo.sum()), float(observe(uo, st["eps"][:, h]).sum())
