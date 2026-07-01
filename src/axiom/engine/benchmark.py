"""Benchmarking suite for Bayesian optimization.

Standard synthetic test functions for evaluating BO performance:
- Branin (2D)
- Hartmann 3D / 6D
- Ackley (nD)
- Rosenbrock (nD)
- Sphere (nD)
- Rastrigin (nD)
- Six-hump camel (2D)
- Goldstein-Price (2D)

Each function provides:
- bounds: list of (lower, upper) per dimension
- global_min: known global minimum value
- global_min_x: known minimizer(s)
- __call__: evaluate the function at a point

All functions are implemented in pure numpy with no external dependencies.
"""

from __future__ import annotations

import numpy as np


class BenchmarkFunction:
    """Base class for benchmark test functions."""

    name: str = "base"
    n_dims: int = 0
    bounds: list[tuple[float, float]] = []
    global_min: float = 0.0
    global_min_x: list[list[float]] = []
    minimize: bool = True  # True = minimization problem

    def __call__(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def evaluate(self, x: np.ndarray | dict[str, float]) -> float:
        """Evaluate the function at a point.

        Args:
            x: Either an np.ndarray or a dict of parameter values.

        Returns:
            Function value.
        """
        if isinstance(x, dict):
            arr = np.array([x[f"x{i+1}"] for i in range(self.n_dims)])
        else:
            arr = np.asarray(x, dtype=float)
        return float(self(arr))

    def as_dict(self) -> dict:
        """Return function metadata as a dict."""
        return {
            "name": self.name,
            "n_dims": self.n_dims,
            "bounds": self.bounds,
            "global_min": self.global_min,
            "global_min_x": self.global_min_x,
            "minimize": self.minimize,
        }


class Branin(BenchmarkFunction):
    """Branin function (2D).

    Global minimum: 0.397887 at three points.
    """

    name = "branin"
    n_dims = 2
    bounds = [(-5.0, 10.0), (0.0, 15.0)]
    global_min = 0.397887
    global_min_x = [
        [-np.pi, 12.275],
        [np.pi, 2.275],
        [9.42478, 2.475],
    ]

    def __call__(self, x: np.ndarray) -> float:
        x1, x2 = x[0], x[1]
        return (
            (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2
            + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
            + 10
        )


class Hartmann3(BenchmarkFunction):
    """Hartmann 3D function.

    Global minimum: -3.86278 at (0.114614, 0.555649, 0.852547).
    """

    name = "hartmann3"
    n_dims = 3
    bounds = [(0.0, 1.0)] * 3
    global_min = -3.27637
    global_min_x = [[0.069296, 0.581882, 0.875993]]

    _alpha = [1.0, 1.2, 3.0, 3.2]
    _A = [
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
        [3.0, 10.0, 30.0],
        [0.1, 10.0, 35.0],
    ]
    _P = [
        [0.3689, 0.1170, 0.2673],
        [0.4699, 0.4387, 0.4047],
        [0.1091, 0.8732, 0.5743],
        [0.0381, 0.5743, 0.8828],
    ]

    def __call__(self, x: np.ndarray) -> float:
        outer = 0.0
        for i in range(4):
            inner = 0.0
            for j in range(3):
                inner += self._A[i][j] * (x[j] - self._P[i][j]) ** 2
            outer -= self._alpha[i] * np.exp(-inner)
        return outer


class Hartmann6(BenchmarkFunction):
    """Hartmann 6D function.

    Global minimum: -3.32237 at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573).
    """

    name = "hartmann6"
    n_dims = 6
    bounds = [(0.0, 1.0)] * 6
    global_min = -3.32237
    global_min_x = [[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]]

    _alpha = [1.0, 1.2, 3.0, 3.2]
    _A = [
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14],
    ]
    _P = [
        [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
        [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
        [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
        [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381],
    ]

    def __call__(self, x: np.ndarray) -> float:
        outer = 0.0
        for i in range(4):
            inner = 0.0
            for j in range(6):
                inner += self._A[i][j] * (x[j] - self._P[i][j]) ** 2
            outer -= self._alpha[i] * np.exp(-inner)
        return outer


class Ackley(BenchmarkFunction):
    """Ackley function (nD).

    Global minimum: 0 at origin.
    """

    name = "ackley"

    def __init__(self, n_dims: int = 5, a: float = 20.0, b: float = 0.2, c: float = 2 * np.pi):
        self.n_dims = n_dims
        self.bounds = [(-32.768, 32.768)] * n_dims
        self.global_min = 0.0
        self.global_min_x = [[0.0] * n_dims]
        self._a = a
        self._b = b
        self._c = c

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        s1 = np.sum(x**2)
        s2 = np.sum(np.cos(self._c * x))
        return (
            -self._a * np.exp(-self._b * np.sqrt(s1 / n))
            - np.exp(s2 / n)
            + self._a
            + np.e
        )


class Rosenbrock(BenchmarkFunction):
    """Rosenbrock function (nD).

    Global minimum: 0 at (1, 1, ..., 1).
    """

    name = "rosenbrock"

    def __init__(self, n_dims: int = 5):
        self.n_dims = n_dims
        self.bounds = [(-5.0, 10.0)] * n_dims
        self.global_min = 0.0
        self.global_min_x = [[1.0] * n_dims]

    def __call__(self, x: np.ndarray) -> float:
        return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


class Sphere(BenchmarkFunction):
    """Sphere function (nD).

    Global minimum: 0 at origin.
    """

    name = "sphere"

    def __init__(self, n_dims: int = 5):
        self.n_dims = n_dims
        self.bounds = [(-5.12, 5.12)] * n_dims
        self.global_min = 0.0
        self.global_min_x = [[0.0] * n_dims]

    def __call__(self, x: np.ndarray) -> float:
        return np.sum(x ** 2)


class Rastrigin(BenchmarkFunction):
    """Rastrigin function (nD).

    Global minimum: 0 at origin.
    """

    name = "rastrigin"

    def __init__(self, n_dims: int = 5):
        self.n_dims = n_dims
        self.bounds = [(-5.12, 5.12)] * n_dims
        self.global_min = 0.0
        self.global_min_x = [[0.0] * n_dims]

    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        return 10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


class SixHumpCamel(BenchmarkFunction):
    """Six-hump camel function (2D).

    Global minimum: -1.0316 at two points.
    """

    name = "six_hump_camel"
    n_dims = 2
    bounds = [(-3.0, 3.0), (-2.0, 2.0)]
    global_min = -1.031628
    global_min_x = [[0.0898, -0.7126], [-0.0898, 0.7126]]

    def __call__(self, x: np.ndarray) -> float:
        x1, x2 = x[0], x[1]
        return (
            4 * x1**2
            - 2.1 * x1**4
            + x1**6 / 3
            + x1 * x2
            - 4 * x2**2
            + 4 * x2**4
        )


class GoldsteinPrice(BenchmarkFunction):
    """Goldstein-Price function (2D).

    Global minimum: 3 at (0, -1).
    """

    name = "goldstein_price"
    n_dims = 2
    bounds = [(-2.0, 2.0)] * 2
    global_min = 3.0
    global_min_x = [[0.0, -1.0]]

    def __call__(self, x: np.ndarray) -> float:
        x1, x2 = x[0], x[1]
        return (
            (1 + (x1 + x2 + 1) ** 2
             * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2))
            * (30 + (2 * x1 - 3 * x2) ** 2
               * (18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2))
        )


class Beale(BenchmarkFunction):
    """Beale function (2D).

    Global minimum: 0 at (3, 0.5).
    """

    name = "beale"
    n_dims = 2
    bounds = [(-4.5, 4.5)] * 2
    global_min = 0.0
    global_min_x = [[3.0, 0.5]]

    def __call__(self, x: np.ndarray) -> float:
        x1, x2 = x[0], x[1]
        return (
            (1.5 - x1 + x1 * x2) ** 2
            + (2.25 - x1 + x1 * x2**2) ** 2
            + (2.625 - x1 + x1 * x2**3) ** 2
        )


# ── Registry ───────────────────────────────────────────────────────

_BENCHMARKS: dict[str, type[BenchmarkFunction]] = {
    "branin": Branin,
    "hartmann3": Hartmann3,
    "hartmann6": Hartmann6,
    "ackley": Ackley,
    "rosenbrock": Rosenbrock,
    "sphere": Sphere,
    "rastrigin": Rastrigin,
    "six_hump_camel": SixHumpCamel,
    "goldstein_price": GoldsteinPrice,
    "beale": Beale,
}


def list_benchmarks() -> list[str]:
    """List available benchmark function names."""
    return list(_BENCHMARKS.keys())


def get_benchmark(name: str, **kwargs) -> BenchmarkFunction:
    """Get a benchmark function by name.

    Args:
        name: Benchmark name (e.g., 'branin', 'hartmann3').
        **kwargs: Additional arguments for parameterized functions
            (e.g., n_dims for Ackley/Rosenbrock/Sphere/Rastrigin).

    Returns:
        BenchmarkFunction instance.

    Raises:
        KeyError: If benchmark name is not found.
    """
    if name not in _BENCHMARKS:
        raise KeyError(
            f"Unknown benchmark '{name}'. Available: {list(_BENCHMARKS.keys())}"
        )
    return _BENCHMARKS[name](**kwargs)


def benchmark_campaign(
    benchmark_name: str,
    n_iterations: int = 20,
    batch_size: int = 1,
    recommender_kind: str = "two_phase",
    surrogate_kind: str = "gp",
    seed: int | None = 42,
    **benchmark_kwargs,
) -> dict:
    """Run a benchmark function through a full BO campaign.

    Args:
        benchmark_name: Name of the benchmark function.
        n_iterations: Number of BO iterations.
        batch_size: Recommendations per iteration.
        recommender_kind: Recommender type ('random', 'fps', 'bayesian', 'two_phase').
        surrogate_kind: Surrogate type ('gp', 'rf').
        seed: Random seed.
        **benchmark_kwargs: Extra args for parameterized benchmarks.

    Returns:
        Dict with:
        - best_value: Best value found.
        - best_params: Best parameters found.
        - history: List of best values per iteration.
        - gap: Optimality gap (best_value - global_min).
        - benchmark: Benchmark metadata.
    """
    from axiom.models.parameters import ParameterSpec, ParamKind
    from axiom.models.searchspace import SearchSpaceConfig
    from axiom.models.targets import NumericalTarget, TargetMode
    from axiom.models.objectives import ObjectiveConfig, ObjectiveKind
    from axiom.models.recommenders import RecommenderConfig, RecommenderKind
    from axiom.models.surrogates import SurrogateConfig, SurrogateKind
    from axiom.models.campaign import CampaignConfig
    from axiom.engine.campaign import Campaign

    bench = get_benchmark(benchmark_name, **benchmark_kwargs)
    target_mode = TargetMode.MIN if bench.minimize else TargetMode.MAX

    # Build campaign config
    params = [
        ParameterSpec(
            name=f"x{i+1}",
            kind=ParamKind.NUMERICAL_CONTINUOUS,
            bounds=list(bound),
        )
        for i, bound in enumerate(bench.bounds)
    ]

    config = CampaignConfig(
        name=f"benchmark_{bench.name}",
        search_space=SearchSpaceConfig(parameters=params),
        objective=ObjectiveConfig(
            kind=ObjectiveKind.SINGLE,
            target=NumericalTarget(name="y", mode=target_mode),
        ),
        recommender=RecommenderConfig(
            kind=RecommenderKind(recommender_kind),
            batch_size=batch_size,
            seed=seed,
        ),
        surrogate=SurrogateConfig(kind=SurrogateKind(surrogate_kind)),
    )

    campaign = Campaign(config)

    history = []
    best_val = None

    for iteration in range(n_iterations):
        recs = campaign.recommend(batch_size=batch_size)
        measurements = []
        for rec in recs:
            x = np.array([rec[f"x{i+1}"] for i in range(bench.n_dims)])
            y = bench(x)
            measurements.append({**rec, "y": y})

            if best_val is None:
                best_val = y
            elif bench.minimize:
                best_val = min(best_val, y)
            else:
                best_val = max(best_val, y)

        campaign.add_measurements(measurements)
        history.append(best_val)

    return {
        "best_value": best_val,
        "best_params": campaign.state.best_params,
        "history": history,
        "gap": abs(best_val - bench.global_min) if best_val is not None else float("inf"),
        "n_iterations": n_iterations,
        "benchmark": bench.as_dict(),
    }
