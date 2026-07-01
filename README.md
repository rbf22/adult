# axiom

A modular **Bayesian Design of Experiments** engine with Rust acceleration, MCP server, and REST API.

Inspired by [BayBE](https://github.com/emdgroup/baybe) — clean room implementation with a Python + Rust hybrid architecture.

## Features

### Core Optimization
- **Campaign management** — full BO lifecycle: configure, recommend, measure, repeat
- **12 recommender strategies** — Random, FPS, Bayesian (EI/UCB/PoI), TwoPhase, Sequential, KMeans/PAM/GMM clustering, ActiveLearning, Bandit, NaiveHybrid, ContinuousBayesian
- **Surrogate models** — Gaussian Process (Rust-accelerated), Random Forest, Custom callable, Multi-target
- **6 acquisition functions** — Expected Improvement, UCB, Probability of Improvement, Thompson Sampling, Expected Hypervolume Improvement, score-based dispatch
- **Search spaces** — discrete, continuous, encoded, task parameters with Rust-accelerated enumeration
- **Constraints** — exclude, include, sum, product, no_duplicates, cardinality (discrete + continuous)

### Advanced
- **Multi-objective optimization** — Pareto fronts, non-dominated sorting, hypervolume, EHVI
- **Transfer learning** — source campaign similarity, weighted data augmentation
- **Active learning** — uncertainty sampling, query-by-committee, expected information gain
- **Bandit optimization** — UCB1, Thompson sampling, Gaussian Thompson
- **Encoders** — One-hot, label, k-mer, Mordred (SMILES), ESM (protein), plugin registry

### Deployment & Integration
- **ONNX export** — export trained surrogates to ONNX format for deployment outside Python
- **SHAP insights** — feature importance via SHAP, tree-based, or permutation methods
- **Convergence detection** — plateau, improvement ratio, uncertainty-based early stopping
- **Visualization** — convergence plots, Pareto fronts, acquisition landscapes, importance charts
- **Benchmarking suite** — 10 standard test functions (Branin, Hartmann, Ackley, Rosenbrock, etc.)
- **Multi-fidelity optimization** — cost-aware BO with fidelity-weighted surrogates
- **Async batch evaluation** — parallel experiment execution with timeouts and retries
- **Experiment tracking** — MLflow, Weights & Biases, and callback-based logging
- **REST API** — FastAPI with full CRUD, CORS, disk-backed persistence
- **MCP server** — 12 tools over stdio and SSE transports
- **CLI** — `axiom serve`, `axiom mcp`, `axiom campaign`

## Installation

```bash
# Install with uv
uv sync

# Or with pip (requires Rust toolchain for the extension)
pip install maturin && maturin develop --release

# With optional features
pip install -e ".[api,mcp,onnx,insights,visualization,tracking]"
```

### Optional Dependencies

| Extra | Packages | Purpose |
|-------|----------|---------|
| `api` | fastapi, uvicorn | REST API server |
| `mcp` | mcp | Model Context Protocol server |
| `onnx` | onnx, onnxruntime, skl2onnx | ONNX export/inference |
| `insights` | shap | SHAP feature importance |
| `visualization` | matplotlib | Plotting |
| `tracking` | mlflow | MLflow experiment tracking |
| `tracking-wandb` | wandb | W&B experiment tracking |
| `torch` | torch, botorch | BoTorch-based surrogates |
| `clustering` | scikit-learn-extra | PAM/KMedoids clustering |
| `encoders-chem` | scikit-fingerprints, rdkit | Molecular fingerprints |
| `encoders-bio` | transformers, tokenizers | Protein sequence encoding |

## Quickstart

### Basic Campaign

```python
from axiom import Campaign, CampaignConfig, ParameterSpec, ParamKind, SearchSpaceConfig
from axiom import NumericalTarget, ObjectiveConfig, ObjectiveKind, TargetMode
from axiom import RecommenderConfig, RecommenderKind, SurrogateConfig, SurrogateKind

config = CampaignConfig(
    name="my_experiment",
    search_space=SearchSpaceConfig(parameters=[
        ParameterSpec(name="temperature", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[50.0, 150.0]),
        ParameterSpec(name="pressure", kind=ParamKind.NUMERICAL_CONTINUOUS, bounds=[1.0, 10.0]),
    ]),
    objective=ObjectiveConfig(
        kind=ObjectiveKind.SINGLE,
        target=NumericalTarget(name="yield", mode=TargetMode.MAX),
    ),
    recommender=RecommenderConfig(kind=RecommenderKind.TWO_PHASE, batch_size=3, seed=42),
    surrogate=SurrogateConfig(kind=SurrogateKind.GP),
)

campaign = Campaign(config)

# Get recommendations
recs = campaign.recommend(batch_size=3)
print(f"Try: {recs}")

# Add measurements
campaign.add_measurements([
    {"temperature": 100.0, "pressure": 5.0, "yield": 72.3},
    {"temperature": 120.0, "pressure": 3.0, "yield": 85.1},
    {"temperature": 80.0, "pressure": 7.0, "yield": 61.5},
])

# Get next recommendations (now informed by data)
recs = campaign.recommend(batch_size=3)
print(f"Next: {recs}")
print(f"Best so far: {campaign.best_value}")
```

### Convergence Detection

```python
campaign.configure_convergence(method="plateau", patience=5, tol=1e-4)

for i in range(50):
    recs = campaign.recommend(batch_size=1)
    # ... run experiments ...
    campaign.add_measurements(measurements)
    if campaign.check_convergence():
        print(f"Converged after {i+1} iterations!")
        break
```

### Feature Importance

```python
from axiom import compute_feature_importance, feature_importance_summary

importance = compute_feature_importance(campaign._surrogate, x_train, method="auto")
print(feature_importance_summary(importance))
```

### ONNX Export

```python
from axiom import export_surrogate_to_onnx

export_surrogate_to_onnx(campaign._surrogate, "model.onnx")
```

### Visualization

```python
from axiom import plot_convergence_from_campaign, plot_pareto_front

fig = plot_convergence_from_campaign(campaign)
fig.savefig("convergence.png")
```

### Benchmarking

```python
from axiom import benchmark_campaign

result = benchmark_campaign("branin", n_iterations=30, batch_size=1, seed=42)
print(f"Best: {result['best_value']:.4f}, Gap: {result['gap']:.4f}")
```

### Async Batch Evaluation

```python
import asyncio
from axiom import run_campaign_async

async def experiment(params):
    # Simulate expensive experiment
    await asyncio.sleep(0.1)
    return {"yield": params["temperature"] * 0.5 + params["pressure"] * 2}

result = await run_campaign_async(
    campaign, experiment,
    n_iterations=10, batch_size=3,
    max_concurrency=4,
)
```

### REST API

```bash
axiom serve --host 0.0.0.0 --port 8000
```

### MCP Server

```bash
axiom mcp --transport stdio
```

## Architecture

```
src/axiom/
├── engine/          # BO engine: campaign, recommenders, surrogates, acquisition
├── models/          # Pydantic models: parameters, targets, objectives, constraints
├── encoders/        # Feature encoders: OHE, label, k-mer, Mordred, ESM
├── api/             # FastAPI REST API
├── mcp/             # MCP server (stdio + SSE)
├── store/           # Campaign persistence (memory + disk)
├── serialization/   # JSON serialization
├── simulation/      # Backtesting utilities
├── rust/            # Rust source for native acceleration
└── cli.py           # CLI entry points
```

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## License

Apache-2.0
