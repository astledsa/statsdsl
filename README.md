# Assumption-Driven Statistical & Probabilistic Modeling DSL
**Comprehensive Architecture, Formal Specification, and Implementation Plan**

---

## 1. Vision & Core Intention

In quantitative finance and asset pricing, textbook statistical models rarely survive contact with live market data. Practitioners almost always need tailored variants—such as *"a Kalman filter, but with fat-tailed Student-$t$ noise,"* or *"a linear factor model, but with regime-switching volatility and a turnover penalty."*

Standard modeling libraries create an **Inference Cliff**:
* **Canned statistical libraries** (`statsmodels`, `scikit-learn`) lock you into rigid, hardcoded algorithms. Changing a single assumption (e.g., swapping Gaussian noise for Student-$t$) breaks the library and forces a manual rewrite from scratch.
* **General-purpose Probabilistic Programming Languages (PPLs)** (`Stan`, `NumPyro`) allow arbitrary assumptions, but default to heavy, slow inference (MCMC/HMC or SVI) even when the model is mathematically simple enough to run in microseconds as a closed-form Kalman filter.

### The Intended Workflow
This project solves that gap by creating a declarative, assumption-driven Domain-Specific Language (DSL) built around four principles:
1. **Observe & Characterize:** Inspect raw market datasets to identify empirical properties (drift, fat tails, autocorrelation, volatility clustering, regime shifts).
2. **Declare Assumptions:** Express those assumptions directly in the DSL without naming textbook algorithms or writing matrix algebra.
3. **Formal Verification & Automatic Lowering:** A Lean 4 verification engine formally type-checks dimensions, enforces safety boundaries, and automatically **lowers** the model to the fastest valid inference algorithm.
4. **Dual Emission (Execution + Visualization):** A single Certified Intermediate Representation (**C-IR**) drives both high-performance execution backends (**RxInfer.jl**, **JAX/NumPyro**) and a deterministic visual graph representation (**Transpiler-2**).

Like SQL—where you declare *what* data you want and the query planner decides *how* to execute it—the user declares **assumptions and objectives**, while the compiler owns **inference methods and execution**.

---

## 2. Mathematical Foundation

Rather than exposing raw measure theory, the DSL is grounded in a pragmatic **Markov Category**:

* **Core Objects:** **Typed Spaces** ($X, Y, S, \Theta$) — domains carrying a valid support and base measure (e.g., $\mathbb{R}^d$, $\mathbb{R}_+$, $\Delta^k$, finite discrete sets).
* **Core Morphisms:** **Markov Kernels** (stochastic channels), written $f : X \leadsto Y$, representing a conditional distribution $p(y \mid x)$.
  * A **prior** is a kernel from the unit type: $p : 1 \leadsto \Theta$.
  * A **likelihood** is a kernel: $L : \Theta \leadsto X$.
  * A **deterministic function** (feature transform, neural layer) is a degenerate (Dirac-delta) kernel: $g : X \to Y$.
  * A **state transition** is an endomorphism: $T : S \leadsto S$.

### Mapping the Five Mathematical Layers of Statistics
Every statistical algorithm is a composition of five underlying mathematical layers, which map cleanly onto this categorical structure:

1. **Measures & Distributions:** Base measures, exponential families (sufficient statistics, natural parameters), conjugacy, and pushforward bijectors ($p_Y(y) = p_X(g^{-1}(y)) |\det J_{g^{-1}}(y)|$).
2. **Dependency & Dynamics:** Conditional independence factorizations (DAGs/Factor Graphs), exchangeability, and Markov transition kernels $K(x_t, dx_{t+1})$.
3. **Divergence, Loss & Decision:** Proper scoring rules, Bregman divergences, KL divergence, and Bayes risk / expected utility maximization:
   $$a^* = \arg\max_a \mathbb{E}_{y \sim \mathcal{P}(Y)}[U(y, a)]$$
4. **Inference & Conditioning (The Dagger $\dagger$):** Inverting a forward kernel $f : \Theta \leadsto X$ given a prior $p$ and observed data $x$ into a backward posterior kernel $f^\dagger_p : X \leadsto \Theta$ via Bayes' rule:
   $$p(\theta \mid x) = \frac{p(x \mid \theta)p(\theta)}{\int p(x \mid \theta)p(\theta)\,d\theta}$$
5. **Differential & Geometric Primitives:** Score functions ($\nabla_\theta \log p$), Fisher Information metrics, and pathwise reparameterization gradients.

---

## 3. The Six Core Primitives & Keyword Reference

The DSL reduces statistical modeling to **six orthogonal primitive categories** (~55–60 total keywords).

### 3.1 Spaces (Domain Types)
Define valid supports and allow the compiler to attach bijectors/constraints automatically.

| Keyword | Mathematical Support / Meaning |
| :--- | :--- |
| `Real` | Unconstrained scalar $\mathbb{R}$ |
| `PosReal` | Strictly positive $\mathbb{R}_+$ (variance, volatility, scale) |
| `Bounded(lo, hi)` | Clamped interval $[a, b]$ (e.g., AR persistence $\phi \in (-1, 1)$) |
| `Vector(n)` | $n$-dimensional real vector $\mathbb{R}^n$ |
| `Matrix(m, n)` | $m \times n$ real matrix |
| `Simplex(k)` | $k$-vector summing to $1$ (regime probabilities, portfolio weights) |
| `Discrete(k)` | Finite integer set $\{0, \dots, k-1\}$ (regimes, clusters) |
| `PSDMatrix(n)` | $n \times n$ positive semi-definite matrix (covariances) |
| `CorrMatrix(n)` | $n \times n$ correlation matrix |

### 3.2 Structural Maps (Deterministic Transforms)
Pure functions $X \to Y$ that preserve or break linearity for the lowering analyzer.

| Keyword | Role |
| :--- | :--- |
| `Linear` / `Affine` | $Wx$ or $Wx + b$ *(preserves Rung 1 conjugacy)* |
| `RandomWalk` | Identity transition $S_t = S_{t-1}$ *(preserves Rung 1)* |
| `MeanRevert` | AR(1) / Ornstein-Uhlenbeck pull $\mu + \phi(S_{t-1} - \mu)$ |
| `Drift` | Deterministic linear transition $F S_{t-1}$ |
| `Log` / `Exp` | Log-returns and log-volatility transforms |
| `Sigmoid` / `Softmax` | Maps reals to $(0, 1)$ or `Simplex(k)` |
| `Clamp` | Hard bounds on values or positions |
| `Nonlinear` | Escape hatch for arbitrary smooth tensor expressions *(drops to Rung 2/3 if applied to latents)* |

### 3.3 Noise Kernels (Stochastic Primitives)
Atomic distributions $X \leadsto Y$ encoding uncertainty and priors.
* **Continuous (Symmetric & Fat-Tailed):** `Gaussian`, `MVNormal`, `StudentT`, `Laplace`, `Cauchy`
* **Positive / Scale Priors:** `LogNormal`, `Gamma`, `InvGamma`, `HalfNormal`, `HalfCauchy`
* **Bounded / Simplex Priors:** `Beta`, `Dirichlet`
* **Discrete / Count:** `Bernoulli`, `Categorical`, `Poisson`
* **Covariance Priors:** `Wishart`, `LKJ`
* **Escape Hatch:** `Factor` (injects an unnormalized log-potential)

### 3.4 Wiring Combinators (Graph & Time Topology)
General-purpose imperative `if` statements and `while` loops are **banned** because they destroy static graph analysis, break JAX JIT compilation, and prevent conjugate lowering. They are replaced by structured combinators:

| Keyword | Role |
| :--- | :--- |
| `seq` (or `>>>`) | Sequential composition ($f$ feeds $g$) |
| `par` (or `*`) | Parallel independent composition |
| `scan` | Sequential temporal recursion ($S_{t-1} \leadsto S_t$) |
| `plate` | Conditionally independent replication across $N$ assets/samples |
| `switch` | Finite regime branching over a `Discrete(k)` latent |
| `mask` | Ignores missing ticks/bars without breaking static tensor shapes |
| `latent` / `param` / `obs` | Variable role declarations (unobserved random variable, learnable point parameter, observed data stream) |

**Nesting Rules:**
* **Wiring is arbitrarily nestable:** `scan` containing `switch` yields regime-switching state-space models; `plate` containing `scan` yields parallel multi-asset filters; `plate` inside `plate` yields hierarchical sector/stock models.
* **Inference is never nested:** You cannot place `filter` or `smooth` inside a `Kernel`.

### 3.5 Inference Operators (Conditioning & Ensembling)
Inverts the forward generative model given observed data, or combines multiple models' beliefs.

| Keyword | Role |
| :--- | :--- |
| `observe` | Binds a forward model output to an `obs` stream |
| `filter` | Online recursive posterior update $p(S_t \mid x_{1:t})$ |
| `smooth` | Offline full-series posterior $p(S_t \mid x_{1:T})$ |
| `predict` | Pushes current posterior forward to $p(Y_{t+1} \mid x_{1:t})$ |
| `blend` | Online regret-minimizing ensemble (Multiplicative Weights / Hedge or BMA) |
| `via` | Optional compiler hint (`Exact`, `Local`, `SMC`, `VI`, `HMC`) |

### 3.6 Decision Operators (Summaries, Gating & Actions)
Collapses a calibrated predictive distribution $\mathcal{P}(Y)$ into a concrete trade or risk metric.

| Keyword | Role |
| :--- | :--- |
| `mean` / `var` / `std` / `cov` | Moments of the predictive distribution |
| `quantile` / `cvar` | Tail risk metrics (VaR, Expected Shortfall) |
| `prob` | Event probability (e.g., $\text{prob}(y > \text{cost})$) |
| `decide` | Solves $\arg\max_a \mathbb{E}[U(y, a)]$ over an action space |
| `utility` / `loss` | Declares the objective function inside `decide` or `blend` |
| `gate` | Hard uncertainty cutoff (returns zero action if threshold fails) |

---

## 4. Composition Rules & The 6x6 Interaction Matrix

### The Four Core Composition Rules
1. **Deterministic Lifting:** Every `Structural Map` ($X \to Y$) lifts into a degenerate `Noise Kernel` ($X \leadsto Y$).
2. **Closure Under Wiring:** `Wiring Combinators` take kernels and always return another kernel.
3. **The Inference Boundary:** Forward models ($S \leadsto X$) cannot be read directly; they must pass through `Inference` (`filter`/`smooth`) with observed data to yield a `Belief` $\mathcal{P}(Y)$.
4. **The Decision Boundary:** `Decision Operators` *only* accept a `Belief` $\mathcal{P}(Y)$, never raw forward models or uncalibrated point estimates.

### The 6x6 Interaction Matrix (Row $\to$ Column)

| Row $\to$ Col | **1. Spaces** | **2. Structural Maps** | **3. Noise Kernels** | **4. Wiring** | **5. Inference** | **6. Decision** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Spaces** | Product ($X \times Y$), sum ($X + Y$), subtyping (`PosReal <: Real`). | Defines domain & codomain ($X \to Y$); attaches bijectors. | Defines valid support & base measure (`Simplex` $\to$ `Dirichlet`). | Type-checks port matching (`seq` requires $Y_1 = X_2$). | Constrains posterior support; triggers unconstrained transforms. | Defines valid action space $A$ (position limits, simplex). |
| **2. Structural Maps** | Transforms values; invertible maps act as bijectors. | Function composition ($g \circ f$); preserves linearity. | Parameterizes a kernel (e.g., `Linear(x)` sets `Gaussian` mean). | Lifts into degenerate (Dirac) kernels for wiring. | Dictates lowering rung (`Linear` $\to$ Rung 1; `Nonlinear` $\to$ Rung 2/3). | Encodes utility/loss $U(y, a)$ and hard risk clamps. |
| **3. Noise Kernels** | Induces a probability measure $\mathcal{P}(X)$. | Feeds random draws into a map (pushforward $Y = f(X)$). | Hierarchical / compound priors (scale-mixture $\to$ `StudentT`). | Atomic stochastic nodes inside `seq`, `par`, `scan`, `switch`. | Dictates conjugacy (Exp. family $\to$ Rung 1; `StudentT` $\to$ Rung 2). | **Blocked.** Must pass through Inference first. |
| **4. Wiring** | Builds composite spaces (`par` product, `scan` stream). | Wires deterministic feature pipelines. | Assembles forward generative models (DAGs, HMMs, SSMs). | Closed under nesting (`plate` of `scan`, `switch` in `scan`). | Exposes topology (`scan` $\to$ `filter`; `plate` $\to$ `vmap`). | **Blocked.** Cannot act on an unconditioned forward model. |
| **5. Inference** | Outputs belief distribution $\mathcal{P}(S)$ over target space. | Differentiates through maps (Jacobians / autodiff). | Inverts forward kernels via Bayes' rule ($f^\dagger$). | Compiles update schedule (Kalman recursion, BP, SMC). | Chains stages (`filter` $\to$ `blend`; `smooth` $\to$ `filter`). | Hands off calibrated predictive distribution $\mathcal{P}(Y)$. |
| **6. Decision** | Collapses distribution to a concrete point $a \in A$. | Optimizes $\arg\max_a \mathbb{E}[U(y, a)]$ over utility map. | **No direct link.** Operates on posteriors only. | Feeds state back into `scan` (`prev_pos` for turnover). | Feeds realized PnL/loss back to `blend` weights. | Chains execution overlays (target $\to$ portfolio risk cap). |

---

## 5. Model Expressiveness (Worked Examples)

All classical econometric, state-space, and deep learning models emerge from composing the same six primitives:

### Kalman Filter (Rung 1)
```text
param Q : PSDMatrix(p); param R : PosReal
obs x : Vector(p);      obs y : Real
latent beta : Vector(p)

step      = (RandomWalk() >>> MVNormal(0, Q)) >>> (Linear(x) >>> Gaussian(0, R))
posterior = filter(scan(step), observe(y))
```

### Polynomial Regression (Rung 1)
```text
param sigma : PosReal; obs x : Real; obs y : Real
latent w : Vector(d + 1) ~ MVNormal(0, prior_cov)

poly_features = Nonlinear(val -> [1, val, val^2, ..., val^d])
model         = plate(N, poly_features(x) >>> Linear(w) >>> Gaussian(0, sigma))
posterior     = smooth(model, observe(y))
```
*(Remains Rung 1 because `Nonlinear` only transforms observed `x`, keeping the model linear in latent `w`.)*

### ARIMA(1, 1, 1) (Rung 1)
```text
param phi : Bounded(-1, 1); param theta : Bounded(-1, 1); param sigma : PosReal
obs price : Real

y_diff    = Nonlinear(p -> p[t] - p[t-1])
F         = Matrix([[phi, theta], [0, 0]])
H         = Vector([1, 0])
step      = (Drift(F) >>> MVNormal(0, [[sigma^2, sigma^2], [sigma^2, sigma^2]])) >>> (Linear(H) >>> Gaussian(0, 1e-6))
posterior = filter(scan(step), observe(y_diff(price)))
```

### GARCH(1, 1) (Rung 2/3)
```text
param omega : PosReal; param alpha : Bounded(0, 1); param beta : Bounded(0, 1)
obs ret : Real

var_update = Nonlinear((var_prev, r_prev) -> omega + alpha * r_prev^2 + beta * var_prev)
step       = var_update >>> Gaussian(0, sqrt(var_t))
posterior  = smooth(scan(step), observe(ret))
```

### MLP, RNN & Self-Attention (Rung 3)
* **MLP:** `Affine(W1, b1) >>> relu >>> Affine(W2, b2)` inside `plate(N, ... >>> Gaussian(0, sigma))`.
* **RNN:** `Nonlinear((h_prev, x_t) -> tanh(W_h @ h_prev + W_x @ x_t + b_h)) >>> Affine(W_y, b_y) >>> Gaussian(0, sigma)` inside `scan`.
* **Self-Attention:** `Nonlinear(M -> Softmax((Q @ transpose(K)) / sqrt(k)) @ V)` over a context window `Matrix(T, d)` inside `plate`.

**Expression Sub-Grammar Requirement:** Expressions inside `Nonlinear`, `utility`, and `gate` must be parsed into a pure, side-effect-free tensor algebra (literals, variable refs with roles, arithmetic/tensor ops, time-lag indexing `x[t-1]`, lambdas, and `let` bindings) to enable both multi-target codegen (Python/JAX vs. Julia) and static latent-tainting analysis.

---

## 6. The Algebraic Lowering Ladder

Because Bayes' rule involves an integral that ranges from trivially closed-form to intractable, the compiler classifies every `Inference` node onto a 3-level lattice ($\text{Rung 1} \sqsubseteq \text{Rung 2} \sqsubseteq \text{Rung 3}$):

| Rung | Triggered When | Compiled Inference | Latency |
| :--- | :--- | :--- | :--- |
| **Rung 1 (Exact)** | Linear-Gaussian, Discrete Markov, Conjugate Exponential Families | Closed-form Kalman, Forward-Backward (HMM), Bayesian Linear Regression | Microseconds |
| **Rung 2 (Local Analytic)** | Smooth nonlinearities in latents, unimodal non-conjugate noise (`StudentT`, `Laplace`), `switch` inside `scan` | Laplace Approximation, EKF/UKF, Variational Message Passing (RxInfer) | Sub-millisecond |
| **Rung 3 (Iterative / Sampling)** | Deep neural nets (MLP/RNN/Attention), GARCH, `Factor`, heavy discrete-continuous hybrids | Online SMC (Particle Filtering), SVI, HMC/NUTS | Milliseconds to seconds |

### The Four Static Analysis Rules
The analyzer runs a bottom-up pass over the AST using four rules:
1. **Latent vs. Observed Tainting:** Tags expressions as `Det(Obs)` vs. `Dep(Latent)`. Nonlinearities on `Obs` only do not break Rung 1.
2. **Parameter-Slot Checking:** Distinguishes location slots (`loc`) from scale slots (`scale`). Linear latents in `loc` preserve Rung 1; latents or nonlinear recurrences in `scale` drop to Rung 2/3.
3. **Conjugate Pair Table:** Checks parent-child kernel pairs (`Gaussian` $\to$ `Gaussian` = Rung 1; `Gaussian` $\to$ `StudentT` = Rung 2; `Factor` = Rung 3).
4. **Topology Rules:** `plate` preserves rung; `scan` preserves Rung 1 only if purely Linear-Gaussian or purely Discrete; `switch` nested inside `scan` over continuous latents drops to Rung 2 (to handle exponential $k^T$ mode blowup).

---

## 7. End-to-End System Architecture

The system uses **Certified IR (C-IR)** as the single source of truth feeding both execution backends and visual graph generation:

```text
[ DSL Source ]
      |
      |  (Transpiler-1: Parser + Zod Structural Validation)
      v
[ Raw JSON IR ]
      |
      |  (Lean 4 Verifier: Elaboration + Type/Shape Check + Rung Analysis)
      v
[ Certified JSON IR (C-IR) ]  <--- (On failure: structured errors by node_id)
      |
      +---------------------------+---------------------------+
      |                           |                           |
      v                           v                           v
[ RxInfer.jl ]            [ JAX / NumPyro / GenJAX ]   [ Transpiler-2 ]
 (Rung 1 & 2)                    (Rung 3)             (High-Level Graph)
      |                           |
      +-------------+-------------+
                    |
                    v
      [ Shared Host Runtime (JAX) ]
       (blend / gate / decide)
```

### Stage 1: Transpiler-1 & Raw Zod IR
* Parses DSL source into a JSON AST validated by **Zod** across 7 schemas: `Space`, `Expr`, `Map`, `Kernel` (atomic + wiring), `Inference`, `Decision`, and `Program` (symbol table + 3 separated graph blocks).
* Zod enforces structural validity, named parameter slots (`loc`, `scale`), local domain invariants (`lo < hi`, `df > 0`), and hard schema boundaries (`Decision` only accepts `BeliefId`).
* Every node carries a unique `node_id` and source span for precise error reporting.

**Phase 1 implementation:** Run `npm ci` and `npm test` from `statdsl`. Import `transpile(source)` from `transpiler/index.js` to obtain a JSON-serializable, Zod-validated `Program`. The raw IR has a `symbols` table and separate `forward`, `inference`, and `decision` blocks. `TranspileError.diagnostics` reports half-open UTF-16 source offsets and, for validation errors, the offending IR node ID.

The Kalman example above works as written. You can add `action = decide(posterior, action=Vector(p), utility=quadratic)` to exercise the decision layer; the parser records the utility name without executing it. `seq(a, b)` is equivalent to `a >>> b`. Distributions accept positional arguments as in the example or named slots (`Gaussian(loc=0, scale=R)`, `MVNormal(loc=0, covariance=Q)`).

`ir/schema.js` also defines the Phase 1 `CertifiedProgram` envelope. Transpiler-1 does not certify a model, resolve symbolic dimensions, or verify wiring shapes. To emit Raw IR from a file, run `node transpiler/cli.js model.statdsl > raw.json` from `statdsl`. Omit the file or pass `-` to read from stdin.

### Stage 2: Lean 4 Verification Engine (Two-AST Pattern)
Inside Lean 4, verification uses a layered hierarchy of **indexed `inductive` types** (`Space`, `Map inS outS`, `Kernel inS outS`, `Belief outS`, `Decision actS`) so Lean's type checker enforces ~75% of the 6x6 matrix automatically:
1. **Raw Ingestion (`FromJson`):** Deserializes the untrusted Zod JSON IR into plain, unindexed Lean types mirroring Zod 1:1.
2. **Elaboration (`check`):** Walks the Raw AST, resolves dimensions (preferring concrete `Nat`s resolved from dataset config), verifies port matching, checks safety boundaries, and runs the 4-rule Rung Analyzer to construct the intrinsically typed Lean term.
3. **C-IR Emission (`ToJson`):** Serializes the enriched **Certified IR**, which is strictly:
   $$\text{C-IR} = \text{Raw IR} + \{ \text{resolvedSpaces}, \text{bijectors}, \text{rung}, \text{target}, \text{topoOrder}, \text{warnings} \}$$

**Phase 1 implementation:** `lean/Model.lean` defines the raw DSL syntax and the shape-indexed model types. `lean/Main.lean` defines `StatDSL.certify`, which converts Raw JSON IR to C-IR, and provides a CLI that reads stdin and writes stdout. From `statdsl`, with Lake available through Elan:

```sh
printf '%s\n' '{"p": 3}' > dimensions.json
(cd lean && lake build)
lean/.lake/build/bin/statdsl dimensions.json < raw.json > certified.json
npm run test:lean
```

The outer `research` workspace configures Zed's Lean extension to use `statdsl/lean` as its Lake project. If Zed was already running, restart the Lean language server or reopen the workspace to pick up the project and toolchain settings. Opening `statdsl/lean` directly also works.

The dimensions file maps symbolic dimensions to positive integers. Omit it when all dimensions are concrete. Failures exit nonzero and emit JSON diagnostics to stderr, with `node_id` and `span` when there is a source node to identify.

This verifier handles the Kalman slice: one `Real` or `Vector` latent state, and `filter(scan(step), observe(stream))`, where `step` splits into `seq(transition, emission)` at its root. The transition preserves the state space, and the emission matches the observation space. `Gaussian` and `MVNormal` are additive noise on the incoming value, with `loc` as the offset. Scale must be a positive literal or `PosReal` input; covariance must be a dimension-matched `PSDMatrix` input or a diagonal PSD literal. Values supplied at runtime must satisfy their declared domains. Accepted programs are classified as Rung 1 with target `JAX/Dynamax` for the Phase 1 JAX backend below. Regenerate older C-IR labeled `RxInfer.jl` to use this backend.

### Stage 3: Backend Codegen & Shared Host Runtime
Because C-IR already contains resolved shapes, bijectors, and proven rungs, target code generators are mechanical, stateless translators:
* **RxInfer.jl (Julia):** Target for Rung 1 & Rung 2 online `filter` models. Compiles factor graphs into exact conjugate Kalman/HMM updates or local analytic message passing on live streams.
* **JAX + NumPyro (Python):** Target for Rung 3 models (MLP, RNN, Self-Attention, GARCH, offline `smooth` via SVI/HMC).
* **GenJAX (Python / JAX — Optional):** Target for Rung 3 online Particle Filtering (SMC).
* **Shared Host Runtime (JAX):** Always owns `blend` (Multiplicative Weights / Hedge), `gate` (uncertainty cutoff), and `decide` (utility/turnover optimization), consuming predictive distributions $\mathcal{P}(Y)$ emitted by whichever backend ran.

**Phase 1 implementation (JAX):** `target/cli.js` lowers certified Kalman models to a standalone Python module using JAX directly; it does not require Dynamax. From `statdsl`, after generating `certified.json`:

```sh
python3 -m venv target/.venv
target/.venv/bin/python -m pip install -r target/requirements.txt
node target/cli.js certified.json > kalman_generated.py
PYTHON=target/.venv/bin/python npm run test:jax
```

For the README Kalman model with `p = 2` and the optional `action` declaration:

```python
import kalman_generated as model

prior = ([0., 0.], [[1., 0.], [0., 1.]])  # mean and covariance before the first tick
params = {'Q': [[0.1, 0.], [0., 0.1]], 'R': 0.5}
final, (means, covariances) = model.run(
    'posterior', prior, params,
    {'x': [[1., 0.], [0., 1.]], 'y': [0.2, -0.1]},
)
action = model.decide('action', {'posterior': final})
```

For online operation, call `model.step('posterior', prior, params, {'x': [1., 0.]}, 0.2)` and pass the returned posterior as the next prior. `Gaussian(loc, scale)` uses variance `scale²`; `MVNormal(loc, covariance)` uses the covariance directly. Supply parameters and observations that satisfy their declared domains, and an initial Gaussian prior with a valid covariance. Singular innovation covariances are supported for observations consistent with the model's support. Phase 1 `quadratic` decisions return the posterior mean, so the action space must match the belief's state space. The generator rejects a filter that reads its current observation as a kernel parameter, since that is not an exogenous input.

### Stage 4: Transpiler-2 (High-Level Model Graph)
A deterministic, stateless projection from **C-IR** to a high-level visual graph JSON (`nodes`, `edges`, `groups`):
* **Edge Semantics:** Solid arrows for deterministic `Map`/`Decision` edges; dashed arrows for stochastic `Kernel` edges; highlighted boundaries for `Inference`.
* **Collapsible Groups:** `scan`, `plate`, and `switch` render as bounding boxes around their child subgraphs.
* **Three-Band Stratification:** Visually enforces the three horizontal bands (**1. Forward Model $\to$ 2. Inference Boundary $\to$ 3. Decision Layer**) so the separation of assumptions, conditioning, and execution is immediately auditable.

**Phase 1 implementation:** `front/` contains two views of the same model: the textual DSL and the React Flow graph. Run `bun install` and `bun run dev` from `statdsl/front`. The bundled model shows the original `front/demo.statdsl` source and the graph projected from `front/demo.cir.json`, which was certified by Lean. For a model supplied as C-IR only, the DSL view reconstructs equivalent source without the original formatting or comments. To view a different certified model, set `VITE_CIR_URL` to a URL serving that C-IR (for example, put `model.cir.json` in `front/public/` and use `VITE_CIR_URL=/model.cir.json bun run dev`). Each C-IR program is shown as one graph; solid arrows show deterministic dependencies, purple dashed arrows show noise outputs, and teal arrows mark conditioning. The belief shown is the filter's posterior over the latent state. Normalization, gating, predictive beliefs, and turnover feedback are not part of the current C-IR and are not shown.

---

## 8. Suggested Implementation Roadmap (Vertical Slice Strategy)

Do not implement all ~60 keywords upfront. Build an end-to-end vertical slice for a single Rung 1 model first, then expand horizontally.

### Phase 1: The Rung 1 Vertical Slice (Kalman Filter End-to-End)
* **Scope:** `Real`, `Vector`, `PSDMatrix`, `PosReal`, `Linear`, `RandomWalk`, `Gaussian`, `MVNormal`, `seq`, `scan`, `filter`, `decide`.
* **Deliverables:**
  1. Define the **Zod Raw IR** and **C-IR** schemas for this subset.
  2. Build **Transpiler-1** (parser for the minimal DSL subset $\to$ Raw IR).
  3. Implement the **Lean 4 Verifier** (`FromJson` $\to$ indexed `Space`/`Map`/`Kernel`/`Belief`/`Decision` $\to$ Rung 1 check $\to$ C-IR `ToJson`).
  4. Build **Transpiler-2** (C-IR $\to$ stratified graph JSON).
  5. Wire **one backend** (either RxInfer.jl or JAX/Dynamax) + the host `decide` step and run a live/backtested Kalman Filter end-to-end.

### Phase 2: Rung 2 Expansion (Robustness & Regimes)
* **Scope:** Add `StudentT`, `Laplace`, `Discrete`, `Categorical`, `par`, `switch`, and `gate`.
* **Deliverables:**
  1. Extend the Lean 4 **Conjugate Pair Table** and **Topology Rules** (`switch` inside `scan` $\to$ Rung 2).
  2. Emit RxInfer.jl `@meta` / local approximation annotations for Rung 2 nodes.
  3. Add collapsible `switch` group rendering in Transpiler-2.

### Phase 3: Rung 3 Expansion (Nonlinear, GARCH & Deep Models)
* **Scope:** Add `Expr` (pure tensor sub-grammar), `Nonlinear`, `Affine`, `Softmax`, `plate`, `smooth`, and `param` vs. `latent` tainting.
* **Deliverables:**
  1. Add **Latent vs. Observed Tainting** and **Parameter-Slot Checking** in Lean 4 (verifying Polynomial Regression stays Rung 1 while GARCH/MLP/RNN/Attention route to Rung 3).
  2. Build the **JAX + NumPyro** codegen backend (`jax.lax.scan`, `vmap`, SVI/HMC).
  3. Validate with Polynomial Regression, ARIMA(1,1,1), GARCH(1,1), MLP, RNN, and Self-Attention test suites.

### Phase 4: Production Trading Loop & Ensembling
* **Scope:** Add `blend` (Hedge / BMA), `mask` (missing ticks), `via` compiler hints, and optional **GenJAX** (online SMC).
* **Deliverables:**
  1. Implement the closed-loop `prev_pos` state feedback (`Decision` $\to$ `Wiring`) and realized-loss feedback (`Decision` $\to$ `Inference` `blend`).
  2. Surface Lean 4 compiler warnings (e.g., *"StudentT broke Rung 1; lowered to Rung 2"*) directly alongside the Transpiler-2 visual graph.
