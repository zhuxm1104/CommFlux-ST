"""CommFlux-ST: a minimal spatial communication-conditioned flow prototype."""

from commflux.ablation import AblationResult, run_ablation_suite
from commflux.communication import LRScorer, TargetModuleScorer, TFActivityEstimator
from commflux.counterfactual import amplify_lr, remove_lr, shuffle_lr, shuffle_spatial
from commflux.flow import ConditionalVectorField, FlowMatchingTrainer, sample_future_state
from commflux.pipeline import CommFluxST
from commflux.pseudotime import PseudotimeEstimator
from commflux.spatial import SpatialGraph
from commflux.state import PCAStateEncoder, TransitionDataset, build_condition_matrix

__all__ = [
    "AblationResult",
    "CommFluxST",
    "ConditionalVectorField",
    "FlowMatchingTrainer",
    "LRScorer",
    "PCAStateEncoder",
    "PseudotimeEstimator",
    "SpatialGraph",
    "TargetModuleScorer",
    "TFActivityEstimator",
    "TransitionDataset",
    "amplify_lr",
    "build_condition_matrix",
    "remove_lr",
    "run_ablation_suite",
    "sample_future_state",
    "shuffle_lr",
    "shuffle_spatial",
]

__version__ = "0.1.0"
