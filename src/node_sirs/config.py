"""
Configuration objects controlling the behaviour of the node-level SIRS model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass
class NodeSIRSConfig:
    """
    High-level switches for building SIRS variants and ablations.

    Parameters
    ----------
    hidden:
        Width of the shared coordinate encoder.
    message_mode:
        How infection pressure is aggregated.
        - "graph": sum neighbour infections (default).
        - "global_mean": everyone sees the global mean infection level.
        - "none": no infection pressure input (acts as prior risk based on coords).
    beta_mode:
        How beta is parameterised.
        - "node": learnable per-node/per-step head driven by coords + pressure.
        - "global_fixed": fixed scalar supplied via fixed_beta.
        - "global_learnable": single learnable scalar shared across nodes.
        - "per_year": fixed schedule (beta_schedule) indexed by timestep.
    fixed_beta:
        Constant beta used when beta_mode == "global_fixed".
    beta_schedule:
        Sequence of beta values with length == simulation steps (per_year mode).
    use_event_head:
        Whether to decouple observed events from latent infections.
    allow_return:
        If False, disables the R->S transition (reduces to classical SIR).
    learnable_gamma / learnable_omega:
        Toggles between learnable recovery / immunity-loss rates and fixed ones.
    fixed_gamma / fixed_omega:
        Scalars used when the corresponding learnable flag is False.
    """

    hidden: int = 64
    message_mode: str = "graph"
    beta_mode: str = "node"
    fixed_beta: float = 0.1
    beta_schedule: Optional[Sequence[float]] = None
    use_event_head: bool = True
    allow_return: bool = True
    learnable_gamma: bool = True
    learnable_omega: bool = True
    fixed_gamma: float = 0.2
    fixed_omega: float = 0.05

    def clone_with(
        self,
        **overrides,
    ) -> "NodeSIRSConfig":
        data = self.__dict__.copy()
        data.update(overrides)
        return NodeSIRSConfig(**data)

    def validate(self) -> None:
        if self.message_mode not in {"graph", "global_mean", "none"}:
            raise ValueError(f"Unsupported message_mode: {self.message_mode}")
        if self.beta_mode not in {"node", "global_fixed", "global_learnable", "per_year"}:
            raise ValueError(f"Unsupported beta_mode: {self.beta_mode}")
        if self.beta_mode == "per_year" and self.beta_schedule is None:
            raise ValueError("beta_schedule required when beta_mode == 'per_year'.")
