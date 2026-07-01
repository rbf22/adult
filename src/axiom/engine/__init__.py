"""Campaign engine: lifecycle, recommend loop, measurement management."""

from axiom.engine.campaign import Campaign
from axiom.engine.recommender import (
    RecommenderProtocol,
    RandomRecommender,
    FPSRecommender,
    BayesianRecommender,
    KMeansClusteringRecommender,
    PAMClusteringRecommender,
    GMMClusteringRecommender,
    ActiveLearningRecommender,
    BanditRecommender,
    NaiveHybridSpaceRecommender,
    ContinuousBayesianRecommender,
    TwoPhaseMetaRecommender,
    SequentialMetaRecommender,
    create_recommender,
    create_recommender_for_space,
)
from axiom.engine.surrogate import (
    SurrogateProtocol,
    GPSurrogate,
    RFSurrogate,
    CustomSurrogate,
    MultiTargetSurrogate,
    create_surrogate,
)
from axiom.engine.acquisition import (
    expected_improvement,
    upper_confidence_bound,
    probability_of_improvement,
    thompson_sampling,
    expected_hypervolume_improvement,
    score_candidates,
    acquisition_values,
)
from axiom.engine.pareto import (
    non_dominated_set,
    pareto_front,
    hypervolume_2d,
)
from axiom.engine.continuous import (
    latin_hypercube,
    sobol_samples,
    sample_continuous,
    optimize_continuous,
)
from axiom.engine.transfer import (
    TransferLearningConfig,
    compute_campaign_similarity,
    collect_transfer_data,
    augment_training_data,
)
from axiom.engine.bandit import (
    UCB1Bandit,
    ThompsonSamplingBandit,
    GaussianThompsonBandit,
)
from axiom.engine.active_learning import (
    uncertainty_sampling,
    query_by_committee,
    expected_information_gain,
    stratified_uncertainty,
)
from axiom.engine.convergence import (
    ConvergenceDetector,
    check_convergence,
)
from axiom.engine.insights import (
    compute_feature_importance,
    feature_importance_summary,
)
from axiom.engine.onnx_export import (
    export_surrogate_to_onnx,
    load_onnx_surrogate,
    OnnxSurrogate,
)
from axiom.engine.visualization import (
    plot_convergence,
    plot_convergence_from_campaign,
    plot_pareto_front,
    plot_acquisition_landscape,
    plot_feature_importance,
    plot_measurements,
)
from axiom.engine.benchmark import (
    BenchmarkFunction,
    Branin,
    Hartmann3,
    Hartmann6,
    Ackley,
    Rosenbrock,
    Sphere,
    Rastrigin,
    SixHumpCamel,
    GoldsteinPrice,
    Beale,
    list_benchmarks,
    get_benchmark,
    benchmark_campaign,
)
from axiom.engine.multi_fidelity import (
    FidelityLevel,
    MultiFidelitySurrogate,
    CostAwareAcquisition,
    MultiFidelityRecommender,
    run_multi_fidelity_campaign,
)
from axiom.engine.async_batch import (
    ExperimentResult,
    AsyncBatchRunner,
    run_campaign_async,
)
from axiom.engine.tracking import (
    Tracker,
    CallbackTracker,
    MLflowTracker,
    WandBTracker,
    TrackingMixin,
)

__all__ = [
    # Core
    "Campaign",
    # Recommenders
    "RecommenderProtocol",
    "RandomRecommender",
    "FPSRecommender",
    "BayesianRecommender",
    "KMeansClusteringRecommender",
    "PAMClusteringRecommender",
    "GMMClusteringRecommender",
    "ActiveLearningRecommender",
    "BanditRecommender",
    "NaiveHybridSpaceRecommender",
    "ContinuousBayesianRecommender",
    "TwoPhaseMetaRecommender",
    "SequentialMetaRecommender",
    "create_recommender",
    "create_recommender_for_space",
    # Surrogates
    "SurrogateProtocol",
    "GPSurrogate",
    "RFSurrogate",
    "CustomSurrogate",
    "MultiTargetSurrogate",
    "create_surrogate",
    # Acquisition
    "expected_improvement",
    "upper_confidence_bound",
    "probability_of_improvement",
    "thompson_sampling",
    "expected_hypervolume_improvement",
    "score_candidates",
    "acquisition_values",
    # Pareto
    "non_dominated_set",
    "pareto_front",
    "hypervolume_2d",
    # Continuous
    "latin_hypercube",
    "sobol_samples",
    "sample_continuous",
    "optimize_continuous",
    # Transfer learning
    "TransferLearningConfig",
    "compute_campaign_similarity",
    "collect_transfer_data",
    "augment_training_data",
    # Bandits
    "UCB1Bandit",
    "ThompsonSamplingBandit",
    "GaussianThompsonBandit",
    # Active learning
    "uncertainty_sampling",
    "query_by_committee",
    "expected_information_gain",
    "stratified_uncertainty",
    # Convergence
    "ConvergenceDetector",
    "check_convergence",
    # Insights
    "compute_feature_importance",
    "feature_importance_summary",
    # ONNX export
    "export_surrogate_to_onnx",
    "load_onnx_surrogate",
    "OnnxSurrogate",
    # Visualization
    "plot_convergence",
    "plot_convergence_from_campaign",
    "plot_pareto_front",
    "plot_acquisition_landscape",
    "plot_feature_importance",
    "plot_measurements",
    # Benchmarking
    "BenchmarkFunction",
    "Branin",
    "Hartmann3",
    "Hartmann6",
    "Ackley",
    "Rosenbrock",
    "Sphere",
    "Rastrigin",
    "SixHumpCamel",
    "GoldsteinPrice",
    "Beale",
    "list_benchmarks",
    "get_benchmark",
    "benchmark_campaign",
    # Multi-fidelity
    "FidelityLevel",
    "MultiFidelitySurrogate",
    "CostAwareAcquisition",
    "MultiFidelityRecommender",
    "run_multi_fidelity_campaign",
    # Async batch
    "ExperimentResult",
    "AsyncBatchRunner",
    "run_campaign_async",
    # Tracking
    "Tracker",
    "CallbackTracker",
    "MLflowTracker",
    "WandBTracker",
    "TrackingMixin",
]
