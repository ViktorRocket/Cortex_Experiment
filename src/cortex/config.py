"""All constants of the reference system (spec section 9), in one place.

Defaults reproduce the reference. A run's plan (configs/*.yaml) may override
any field; the resolved config is written next to the run. A changed default
is a design change (INTENTIONS: record it in docs/NOTES.md with its reason).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import yaml


@dataclass
class Config:
    # ------------------------------------------------------------------ run
    name: str = "run"
    modules: int = 4                 # always build 4 (N45)
    genome_seed: int = 300
    env_seed: int = 300
    screen: str = "bars"             # "bars" (precooked) or "pixels" (raw)
    steps: int = 500_000
    checkpoint_every: int = 50_000
    trace_chunk: int = 10_000
    device: str = "cuda"
    threads: int = 2

    # ------------------------------------------------------- environment (3)
    pause_frames: int = 20
    show_junk: bool = True

    # ------------------------------------------------------------ sizes (M2-3)
    hidden: int = 100
    axon: int = 16
    f_groups: int = 16
    f_group_size: int = 5
    f_drivers: int = 64
    v_cells: int = 16
    a_cells: int = 32
    fan_in: int = 128
    bleed: float = 0.02
    n_buttons: int = 3
    n_chemicals: int = 8

    # ------------------------------------------------------------ gates (M7)
    gate_floor: float = 0.05
    gate_init: float = 2.0
    gate_cost: float = 1e-3
    gate_lr_mult: float = 0.1

    # ------------------------------------------------------------ Adam (4.12)
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8

    # -------------------------------------------------------- P sheets (4.5)
    p_lr: float = 1e-4
    p_hidden: int = 100
    p_head_hidden: int = 256
    p_fifo: int = 4096               # transitions (4,097 frames)
    vicreg_pairs: int = 64
    vicreg_eps: float = 1e-4
    term_ema: float = 0.999
    term_floor: float = 1e-4
    shadow_tau: float = 0.9998
    ach_fast: float = 0.99
    ach_slow: float = 0.998
    cp_jump: float = 0.2
    cp_open: float = 1.01
    cp_close: float = 0.9995
    cp_min: float = 0.05
    cp_mature_frac: float = 0.9
    cp_force_after: int = 50_000     # pilot amendment (A2)
    cp_improve: float = 0.01
    cp_parent_max: float = 0.5

    # ------------------------------------------------------ outlook term (4.6)
    outlook: bool = True
    outlook_ring: int = 4096
    outlook_batch: int = 32
    outlook_target_ema: float = 0.999
    outlook_std_floor: float = 1e-3
    outlook_clip: float = 5.0

    # -------------------------------------------------------- F groups (4.7)
    f_lr: float = 1e-4
    f_bootstrap_p: float = 0.8
    f_variance_warmup: int = 5_000
    f_logvar_min: float = -6.0
    f_logvar_max: float = 2.0
    f_gain: bool = True              # pilot amendment (A1)
    f_gain_tau: float = 5_000.0
    f_gain_floor_rel: float = 0.1
    f_gain_floor_abs: float = 1e-4
    f_gain_clip: float = 5.0

    # ------------------------------------------------------- V and A (4.11)
    va_lr: float = 2.5e-4
    rollout: int = 128
    ppo_epochs: int = 4
    ppo_minibatch: int = 32
    ppo_clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_cell_norm: float = 0.5

    # ------------------------------------------------------------ core (4.8)
    norm_alpha: float = 0.99
    reward_clip: float = 5.0
    norm_eps: float = 1e-8
    bore_fast: float = 0.99
    bore_slow: float = 0.998
    bore_sensitivity: float = 5.0
    bore_warmup: int = 5_500
    temp_warmup: int = 150
    temp_heat: float = 1.005
    temp_cool: float = 0.998
    temp_max: float = 1.5
    boredom_coef: float = 0.3
    balance_lambda: float = 0.5
    balance_kappa: float = 0.3
    strain_rise: float = 1.0 / 20.0
    strain_decay: float = 1.0 / 500.0
    slow_p_alpha: float = 0.9999
    regime_alpha: float = 0.99
    chi_target: float = 0.05
    inhibition_rate: float = 1e-3

    # ----------------------------------------------------- homeostasis (4.9)
    homeostasis: bool = True
    homeo_rate: float = 1e-3
    homeo_ema: float = 0.999
    homeo_gain_min: float = 0.1
    homeo_gain_max: float = 10.0

    # ---------------------------------------------------------------- derived
    @property
    def f_cells(self) -> int:
        return self.f_groups * self.f_group_size

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        """Hash of the result-relevant fields (not name, device, paths, cadence)."""
        skip = {"name", "device", "threads", "checkpoint_every", "trace_chunk", "steps"}
        d = {k: v for k, v in self.to_dict().items() if k not in skip}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | None = None, **overrides) -> Config:
    data = {}
    if path:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data.update(overrides)
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return Config(**data)
