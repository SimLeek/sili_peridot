"""EnergyDynamics pinned to the behavior peridot's results were measured with.

sili__new's defaults changed (docs/research/energy.rst: soft_kl, unit_kl, fire_wake_gradient,
reactivity_times_tokens). Explicit kwargs win; keys an older sili lacks are skipped.
"""

from __future__ import annotations

import inspect

from sili.energy import EnergyDynamics

LEGACY_ENERGY_KWARGS = {"kl_mode": "count", "unit_precision": 0.0, "fire_wake_gradient": None, "reactivity_limit": None}
_ACCEPTED = set(inspect.signature(EnergyDynamics.__init__).parameters)


def legacy_energy_dynamics(**kwargs) -> EnergyDynamics:
    pins = {k: v for k, v in LEGACY_ENERGY_KWARGS.items() if k in _ACCEPTED}
    return EnergyDynamics(**(pins | kwargs))
