```markdown
# Refutation-Driven Statistical Property Discovery DSL (D-DSL)
**Comprehensive Architecture, Formal Specification, and Implementation Plan**

---

## 1. Vision & Core Intention

In quantitative finance, letting human researchers or autonomous agent swarms loose on messy, timestamped datasets typically fails in two ways: **temporal leakage** (subtle lookahead bias hidden in unaligned joins and reporting delays) and **swarm-scale p-hacking** (testing thousands of ad-hoc hypotheses until noise looks statistically significant).

Standard exploratory workflows create a **Verification Cliff**:
* **Ad-hoc notebooks & agent-generated scripts** (`pandas`, `scipy.stats`) allow arbitrary data slicing and testing, but silently leak future information, ignore multiple-testing debt, and rely on fragile asymptotic p-values that break under adaptive, sequential search.
* **Rigid feature-screening pipelines** prevent basic leakage, but lock you into linear correlations and static train/test splits that miss conditional, nonlinear, or regime-dependent market structure.

### The Intended Workflow
**D-DSL** is a declarative, refutation-driven Domain-Specific Language that acts as the formal front-end to the **Assumption-Driven Modeling DSL**. It separates *untrusted hypothesis generation* (by humans or agent swarms) from *deterministic, leak-proof statistical verification*:

1. **Bi-Temporal Airlock:** Ingest raw, messy datasets into immutable, time-safe empirical views tracking both `event_time` and `knowledge_time`.
2. **Declare Refutations:** Express candidate statistical properties as structured departures from a canonical Null Manifold (e.g., independence, martingale, stationarity, Gaussianity)—never as arbitrary imperative scripts.
3. **Formal Verification & Calibration:** A Lean 4 verifier checks causality (filtration measurability), type-checks conditioning and perturbation symmetries, and classifies the query onto an **Evidence Calibration Ladder**.
4. **Certificate Emission & Lowering:** Executing a Certified Query IR (**CQ-IR**) emits an immutable **Statistical Certificate**—a proof-carrying JSON artifact that updates a global evidence ledger and deterministically lowers into a typed **Modeling DSL sketch** with explicit `?holes` for downstream model fitting.

While the Modeling DSL is an **algebra of construction** (building generative mechanisms), D-DSL is an **algebra of refutation** (proving what the data is *not*—not independent, not a martingale, not Gaussian—with finite-sample, anytime-valid guarantees).

---

## 2. Mathematical Foundation

Discovering a statistical property is formally defined as **measuring a statistically significant departure of an empirical measure $P_n$ from a structured Null Manifold $\mathcal{M}_0$**, calibrated under a null-preserving symmetry group $G$ and accumulated via game-theoretic evidence.

D-DSL is grounded in five foundational pillars of mathematics and statistics:

1. **Filtered Measurable Spaces (Doob, Meyer):**
   Every dataset lives on a filtered space $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \in T})$. To handle delayed financial reporting, D-DSL uses a bi-temporal filtration $\mathcal{F}_{e, k}$ indexed by `event_time` ($e$) and `knowledge_time` ($k$). Any feature or test evaluated at time $\tau$ must be measurable with respect to $\bigvee_{e \le \tau, k \le \tau} \mathcal{F}_{e, k}$.
2. **Information Geometry & Null Manifolds (Csiszár, Amari):**
   The space of probability distributions $\mathcal{P}(\mathcal{X})$ contains canonical null submanifolds $\mathcal{M}_0 \subset \mathcal{P}(\mathcal{X})$ (e.g., product measures for independence, mixture-flat sets for martingales, exponential families for Gaussianity).
3. **Divergences & Integral Probability Metrics (Csiszár, Müller, Gretton):**
   Distance from $\mathcal{M}_0$ is measured via $f$-divergences ($D_f(P \Vert{} \mathcal{M}_0) = \inf_{Q \in \mathcal{M}_0} \int f(dP/dQ)\,dQ$) or Integral Probability Metrics ($D_{\mathcal{G}}(P, Q) = \sup_{g \in \mathcal{G}} \vert{}\mathbb{E}_P[g] - \mathbb{E}_Q[g]\vert{}$), unifying KL-divergence, mutual information, Wasserstein distance, MMD, and HSIC.
4. **Conditional Independence Algebra & Disintegration (Dawid, 1979):**
   Conditioning ($X \perp Y \mid Z$) is modeled via Markov kernels (regular conditional probabilities) obeying the *semigraphoid axioms*, allowing relational discovery without assuming a parametric equation.
5. **Group Invariance & Game-Theoretic Probability (Pitman, Lehmann, Ville, Shafer, Ramdas):**
   Finite-sample calibration uses measurable group actions $G \curvearrowright \mathcal{X}$ satisfying $P \in \mathcal{M}_0 \implies g_\# P = P$. Evidence is tracked via **e-processes** $(M_t)$—non-negative supermartingales with $\mathbb{E}_P[M_\tau] \le 1$ for all stopping times $\tau$—providing strict Type I error control under Ville's Inequality even when an agent swarm peeks and adapts sequentially:
   $$\sup_{P \in \mathcal{M}_0} P\!\left(\exists t \ge 1 : M_t \ge \frac{1}{\alpha}\right) \le \alpha$$

---

## 3. The Six Core Primitives & Keyword Reference

D-DSL reduces statistical property discovery to **six orthogonal primitive categories**, designed for clean 1-to-1 architectural alignment with the Modeling DSL.

### 3.1 Filtrations & Views (Typed Empirical Spaces)
Immutable, airlocked data domains equipped with explicit temporal causality and partition locks.

| Keyword | Meaning / Guarantee |
| :--- | :--- |
| `TimeGrid(freq)` | Regular discrete time series $\mathcal{F}_t$ (e.g., 1m, 1d bars) |
| `PointProcess` | Irregular timestamped events (ticks, trades, filings) |
| `Panel(assets, freq)` | Cross-sectional time series across a universe of entities |
| `asof_join(A, B, buffer)` | Backward-only bi-temporal join enforcing `knowledge_time + buffer <= tau` |
| `lag(X, k)` | Causal shift $X_{t-k}$ *(strictly $k \ge 0$; negative lags are a compile error)* |
| `lead(Y, k)` | Target horizon $Y_{t+k}$ *(allowed only in designated target slots)* |
| `partition(name)` | Locks view to `DISCOVERY` or `LOCKBOX` (agents can only address `DISCOVERY`) |

### 3.2 Null Manifolds ($\mathcal{M}_0$ — Baseline Hypotheses)
First-class declarations of the "boring world" being tested for refutation.

| Keyword | Mathematical Null $\mathcal{M}_0$ |
| :--- | :--- |
| `Independent` | $P_{X,Y} = P_X \otimes P_Y$ |
| `CondIndependent` | $P_{X,Y \mid Z} = P_{X \mid Z} \otimes P_{Y \mid Z}$ |
| `Martingale` | $\mathbb{E}[Y_{t+k} \mid \mathcal{F}_t] = Y_t$ (no predictable drift) |
| `Stationary` | $P_{X_t} = P_{X_{t+\tau}}$ across time blocks (no regime shift) |
| `Gaussian` | $P_X \in \mathcal{N}(\mu, \Sigma)$ (no fat tails or skew) |
| `Homoskedastic` | $\text{Var}(X_t \mid \mathcal{F}_{t-1}) = \sigma^2$ (no volatility clustering) |
| `Exchangeable` | Invariant under permutation across assets or blocks |

### 3.3 Discrepancy Functionals ($D$)
Metrics measuring how far the empirical data sits from $\mathcal{M}_0$.

| Keyword | Type / Role |
| :--- | :--- |
| `Pearson` / `Spearman` | Linear and rank-based dependence *(fast Rung 1 screening)* |
| `MutualInfo` | $f$-divergence (KL from product measure) for general dependence |
| `HSIC(kernel)` | Hilbert-Schmidt Independence Criterion (RKHS nonlinear dependence) |
| `MMD(kernel)` | Maximum Mean Discrepancy (two-sample / stationarity distance) |
| `Wasserstein(p)` | Optimal transport distance between empirical distributions |
| `TailDep(q)` | Lower/upper tail dependence $\lambda_L, \lambda_U$ at quantile $q$ |
| `ARCH_LM(lags)` | Volatility clustering / heteroskedasticity departure |
| `JarqueBera` / `Hill` | Normality / heavy-tail index diagnostics |

### 3.4 Conditioning & Slicing Combinators
Algebraic operators that localize a test to subspaces, regimes, or residualized controls.

| Keyword | Role |
| :--- | :--- |
| `given(Z)` | Conditions the test on control variables $Z$ (e.g., market beta) |
| `slice(predicate)` | Restricts measure to a causal regime $A \in \mathcal{F}_t$ (e.g., high volatility) |
| `blocks(granularity)` | Partitions timeline into non-overlapping windows (e.g., `QUARTERLY`) |
| `purged_cv(k, embargo)` | Purged K-Fold / CPCV split with embargo gap to prevent autocorrelation leakage |
| `cross_section` | Evaluates discrepancy across assets at each timestamp $t$ |

### 3.5 Null-Preserving Perturbations (Group Actions $G$)
Transformations applied by Falsifier agents to generate finite-sample null distributions and stress-test robustness.

| Keyword | Symmetry Preserved / Stress Test |
| :--- | :--- |
| `Permute` | Symmetric group $S_n$ (valid under `Exchangeable` / `Independent`) |
| `SignFlip` | $\{-1, +1\}^n$ (valid under symmetric zero-mean `Martingale`) |
| `CircularShift(block)` | Stationary block-shift preserving local autocorrelation |
| `DropOutliers(pct)` | Stress test removing top/bottom $p\%$ extreme observations |
| `JitterLag(delta)` | Stress test perturbing lead-lag alignment by $\pm \delta$ |

### 3.6 Evidence Combinators (E-Processes & Accounting)
Safe, anytime-valid accumulators that convert raw test statistics into composable statistical evidence.

| Keyword | Role |
| :--- | :--- |
| `e_value(stat, null)` | Converts a discrepancy + calibration into a valid e-variable ($\mathbb{E}_{P_0}[E] \le 1$) |
| `e_product(E1, E2)` | Multiplies independent/sequential e-values across time blocks |
| `e_average(weights, Es)` | Weighted average of arbitrarily dependent e-values (swarm-safe) |
| `consistency(min_ratio)` | Requires effect sign to hold across $\ge r$ fraction of rolling `blocks` |
| `account(ledger)` | Registers the test against the global trial counter $N$ (FDR / e-BH control) |
| `certify(threshold)` | Emits a `VERIFIED` or `REJECTED` **Statistical Certificate** |

---

## 4. Composition Rules & The 6x6 Interaction Matrix

### The Four Core Composition Rules
1. **Strict Causality (Filtration Discipline):** Features, `given(Z)` controls, and `slice` predicates must be $\mathcal{F}_t$-measurable. Only the designated target slot of a test may use `lead(Y, k)`.
2. **Null-Perturbation Compatibility:** A `Perturbation` $g \in G$ may only be applied to a `Null Manifold` $\mathcal{M}_0$ if $G$ is formally proven to leave $\mathcal{M}_0$ invariant (e.g., `Permute` is **blocked** on autocorrelated time series unless `CircularShift` is used).
3. **The Evidence Boundary:** Raw `Discrepancy` numbers cannot be emitted as discoveries; they must pass through `Evidence Combinators` (`e_value`, `consistency`, `account`) to produce a `Certificate`.
4. **Lockbox Isolation:** `DISCOVERY` views can be queried freely by agents; `LOCKBOX` views are inaccessible to D-DSL queries and reserved strictly for final Modeling DSL evaluation.

### The 6x6 Interaction Matrix (Row $\to$ Column)

| Row $\to$ Col | **1. Filtrations** | **2. Null Manifolds** | **3. Discrepancy** | **4. Conditioning** | **5. Perturbations** | **6. Evidence** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Filtrations** | Bi-temporal joins (`asof_join`), causal lags. | Bounds valid nulls (e.g., `TimeGrid` $\to$ `Martingale`). | Supplies typed empirical measures $P_n$. | Supplies $\mathcal{F}_t$-measurable controls $Z$ and slices $A$. | Constrains valid groups (autocorrelation blocks raw `Permute`). | Indexes sequential e-processes $(M_t)$ by time. |
| **2. Null Manifolds** | Requires matching domain support. | Intersections ($\mathcal{M}_1 \cap \mathcal{M}_2$, e.g., Gaussian Martingale). | Selects valid divergence/IPM metrics. | Lifts marginal null to conditional null (`Independent` $\to$ `CondIndependent`). | Dictates admissible symmetry group $G$ ($g_\# P = P$). | Defines supremum $\sup_{P \in \mathcal{M}_0} \mathbb{E}_P[E] \le 1$. |
| **3. Discrepancy** | Evaluates functional on empirical view. | Measures distance $D(P_n, \mathcal{M}_0)$. | Composite scores / diagnostic profiles. | Evaluates localized metric $D(P_{n \mid Z}, \mathcal{M}_0)$. | Re-evaluated over orbit $\{T(g \cdot x) : g \in G\}$. | Raw test statistic feeding `e_value`. |
| **4. Conditioning** | Produces restricted/residualized sub-views. | Slices null into regime-specific submanifolds. | Parameterizes conditional metrics (e.g., partial HSIC). | Composable (`given(Z)` + `slice(A)` + `blocks`). | Perturbations must respect conditioning strata ($g$ fixes $Z$). | Enables `blocks` $\to$ `consistency` and `e_product`. |
| **5. Perturbations** | Generates synthetic null views $g \cdot X$. | Must preserve $\mathcal{M}_0$ (enforced by Lean 4). | Computes empirical null distribution of $D$. | Stratified/conditional randomization within slices. | Group composition ($g_2 \circ g_1$). | Calibrates finite-sample e-values and falsification survival. |
| **6. Evidence** | **Read-only.** Never mutates source views. | Refutes or fails to refute $\mathcal{M}_0$. | **Blocked.** Cannot feed back into metric choice without accounting. | Aggregates block-level evidence into global survival. | Combines primary test + falsifier stress tests. | Composes via `e_product` / `e_average` $\to$ `certify`. |

---

## 5. Discovery Expressiveness (Worked Examples)

### Example 1: Conditional Lead-Lag Discovery (Scout Query)
```text
view imb   = asof_join(orderbook.imbalance, buffer=500ms) |> partition(DISCOVERY)
view ret_b = market.asset_b.returns                       |> partition(DISCOVERY)
view beta  = market.index.returns                         |> partition(DISCOVERY)
view vol   = market.asset_b.realized_vol_20m              |> partition(DISCOVERY)

claim lead_lag {
  test      = HSIC(kernel=RBF)
  against   = CondIndependent
  source    = lag(imb, 0)
  target    = lead(ret_b, 30s)
  condition = given(beta) |> slice(vol > quantile(vol, 0.75))
}

evidence = lead_lag
  |> blocks(QUARTERLY)
  |> calibrate(CircularShift(block=1h), reps=1000)
  |> e_product()
  |> consistency(min_sign_ratio=0.75)
  |> account(global_ledger)

cert_042 = certify(evidence, threshold=20.0)

```

### Example 2: Residual Noise & Volatility Clustering Probe (Diagnostic Query)

```text
view resid = cert_042.residuals |> partition(DISCOVERY)

claim fat_tails {
  test    = JarqueBera
  against = Gaussian
  source  = resid
}

claim vol_cluster {
  test    = ARCH_LM(lags=5)
  against = Homoskedastic
  source  = resid
}

diag_cert = e_average([0.5, 0.5], [
  fat_tails   |> calibrate(SignFlip, reps=1000) |> e_value(),
  vol_cluster |> calibrate(CircularShift(block=1d), reps=1000) |> e_value()
]) |> account(global_ledger) |> certify(threshold=10.0)

```

### Example 3: Falsifier Stress-Test (Critic Query)

```text
falsify cert_042 {
  stress_1 = DropOutliers(0.01)
  stress_2 = JitterLag(delta=5s)
  require  = e_value > 10.0
}

```

---

## 6. The Evidence Calibration Ladder

Parallel to the Modeling DSL's Inference Lowering Ladder, the D-DSL compiler classifies every query onto a 3-level **Calibration Lattice** ($\text{Tier 1} \sqsubseteq \text{Tier 2} \sqsubseteq \text{Tier 3}$):

| Tier | Triggered When | Calibration Method | Cost |
| --- | --- | --- | --- |
| **Tier 1 (Analytic E-Value)** | Parametric / exponential-family nulls (`Gaussian`, `Martingale` with bounded/sub-Gaussian increments), linear `Pearson` | Closed-form likelihood-ratio or GROW (Growth-Rate Optimal) e-processes | Microseconds |
| **Tier 2 (Group Randomization)** | Non-parametric `HSIC`, `MMD`, `Spearman`, or `TailDep` with a valid invariant group (`Permute`, `SignFlip`, `CircularShift`) | Exact or block-randomized permutation e-values via vectorized JAX `vmap` | Milliseconds |
| **Tier 3 (Conditional / Residualized)** | Nonlinear `CondIndependent` with continuous `given(Z)` controls | Conditional Randomization Test (CRT) or Kernel Conditional Independence (KCI) with nuisance regression | Seconds |

### Static Analysis Rules in Lean 4

1. **Filtration / Causality Check:** Rejects any query where `source`, `given(Z)`, or `slice` references a timestamp $> t$, or where `asof_join` lacks a non-negative latency buffer.
2. **Symmetry Compatibility Check:** Verifies that the chosen `Perturbation` group $G$ preserves the declared `Null Manifold` $\mathcal{M}_0$ (e.g., blocks `Permute` on `TimeGrid` without `CircularShift`).
3. **Partition Isolation Check:** Hard-blocks any agent query referencing `partition(LOCKBOX)`.
4. **Accounting Check:** Ensures every `certify` call passes through `account(global_ledger)` so no unrecorded trials can be executed.

---

## 7. End-to-End System Architecture

D-DSL sits directly upstream of the Modeling DSL, connected via the **Verified Property Registry** and a deterministic **Sketch Lowering Compiler**:

```text
[ Agent Swarm: Property Scouts & Falsifiers ]
                      |
                      | (Emits D-DSL Source / Hypothesis IR)
                      v
[ Transpiler-1: Parser + Zod Structural Validation ]
                      |
                      v
[ Lean 4 Verifier: Causality + Symmetry + Tier Check ]
                      |
                      v
[ Certified Query IR (CQ-IR) ]  <--- (On failure: structured errors by node_id)
                      |
                      v
[ Deterministic Execution Kernel (JAX + Bi-Temporal Airlock) ]
  (Evaluates Discrepancy + Group Perturbations + Global E-Ledger)
                      |
                      v
[ Statistical Certificate (Immutable JSON Artifact) ]
                      |
         +------------+------------+
         |                         |
         v                         v
[ Blackboard / Registry ]   [ Deterministic Sketch Lowering ]
 (Prevents duplicate work;    (Maps Certificate -> Modeling DSL
  triggers Falsifiers)         with typed ?holes for Model Agents)

```

### The Output Artifact: Statistical Certificate

Executing a `CQ-IR` emits a typed **Statistical Certificate** containing four layers:

1. **Provenance & Filtration Lock:** Cryptographic hash of the bi-temporal view, partition (`DISCOVERY`), latency buffer, and global trial index $N$.
2. **Refuted Null Spec:** The exact `claim` (null manifold, source, target, lag, conditioning controls, regime slice).
3. **Evidence & Survival Ledger:** E-value, rolling block consistency ratio, and perturbation/falsification survival metrics.
4. **Diagnostic Profile:** Non-parametric shape hints (direction, linearity ratio, excess kurtosis, skewness, ARCH-LM rejection) consumed by the Modeling DSL lowering pass.

### Bridging D-DSL to the Modeling DSL (Deterministic Sketching)

Because a statistical refutation underdetermines the exact generative mechanism, the bridge compiler deterministically lowers a `VERIFIED` certificate into a **Modeling DSL Sketch** with explicit typed holes (`?hole`):

| D-DSL Certificate Field | Deterministic Mapping to Modeling DSL | Remaining `?hole` for Agent / Human |
| --- | --- | --- |
| `provenance.views` | Locks `Spaces` 1-to-1 (preserving time-safety) | None |
| `claim.source / target / lag` | Locks `Wiring` parent sets and causal lags | Latent confounders (`?latent_state`) |
| `diagnostics.residual_profile` | Selects candidate `Noise Kernels` (e.g., `StudentT`) | Prior tightness / decay assumptions |
| `diagnostics.linearity_ratio` | Constrains `Structural Maps` input/output types | Functional form (`Linear` vs. spline vs. threshold) |
| `evidence.e_value` | Sets confidence metadata for `gate` / `blend` | `Decision Operator` (directional vs. execution skew) |

---

## 8. Suggested Implementation Roadmap (Vertical Slice Strategy)

Build a leak-proof vertical slice for a single discovery workflow first, then expand the library of nulls, discrepancies, and falsifiers.

### Phase 1: The Bi-Temporal Airlock & Tier 1/2 Vertical Slice

* **Scope:** `TimeGrid`, `asof_join`, `lag`, `lead`, `Independent`, `Gaussian`, `Pearson`, `HSIC`, `blocks`, `CircularShift`, `e_product`, `consistency`, `account`, `certify`.
* **Deliverables:**
1. Build the **Bi-Temporal Airlock** (immutable views enforcing `event_time` vs. `knowledge_time`).
2. Define the **Zod Raw Query IR**, **CQ-IR**, and **Statistical Certificate** schemas.
3. Implement the **Lean 4 Verifier** for filtration causality and null-perturbation compatibility.
4. Build the **JAX Execution Kernel** (`vmap`-vectorized `CircularShift` + global trial ledger).
5. Run an end-to-end lead-lag discovery query and emit a verified `Statistical Certificate`.

**Running the Phase 1 slice.** Build the verifier with `cd lean && lake build discovery`. With JAX installed from `target/requirements.txt`, run `PYTHON=target/.venv/bin/python npm run test:discovery` from the repository root. The [lead-lag fixture](discovery/verify.integration.js) is an executable example of the [structured query API](discovery/execute.js); the text examples above are illustrative, not parser input.

- The host registers immutable views with `ingest` and provides the view registry, publication cutoff, approved calibration assumption, and stable ledger directory. All timestamps, offsets and buffers are integer milliseconds. The host must supply trustworthy publication timestamps and partition labels. A query source such as `{"view":"signal","offset":0,"buffer":500,"asof_join":{"anchor":"bars"}}` requires an exact, known `bars` row at the lagged grid time, then selects the most recent `signal` published at least 500 ms before that time, for the same entity. Without a join, the source event must also be exact. The executor fails on missing inputs or unmatured labels rather than silently dropping rows. Source offsets are causal lags; target offsets are leads.
- Tier 1 `GaussianSplitLR` tests an i.i.d. **univariate Gaussian with unknown mean and variance** within each block. It fits a Laplace predictive density on the first half and divides its held-out likelihood by the maximum Gaussian likelihood on the second half, mixing the ratio equally with cash. The maximum null likelihood is at least the true null likelihood, so the ratio is a conditional e-value when the held-out half has the specified conditional Gaussian law. Require at least eight rows per block. `ScaleLR` remains available for the simple standard-normal null.
- Tier 2 uses the full within-block cyclic orbit for Pearson or RBF HSIC. Independence alone does **not** imply cyclic invariance: each block's target must be invariant under cyclic shifts conditional on the source and past evidence. Lean checks that the declared calibration matches the declared assumption; it cannot establish that assumption from timestamped data.
- The executor multiplies block e-values in log space, applies block consistency as a gate, and raises the threshold using a 5% global alpha-spending schedule. Validity across adaptive trials requires the e-value guarantee **conditional on search history** (for example, using fresh evaluation data with the required null law). Recording trials does not make repeatedly testing the same adaptively explored data valid. Keep the ledger outside agent control and use the same directory across executions. `REJECTED` means the query did not clear the evidence and consistency requirements, not that the null was proved.
- Each completed trial returns a frozen certificate and writes `<trial>.certificate.json` alongside its ledger reservation. The certificate records the exact claim, input digests, entity and publication cutoff, per-block log e-values and cyclic orbit ranks, plus skewness, excess kurtosis, and mean signed block Pearson correlation where applicable. Orbit ranks document the Phase 1 calibration, not the outcome of the Phase 2 Falsifier loop. Residual diagnostics and sketch lowering remain later-phase work.



### Phase 2: Conditioning, Regimes & Falsifier Loop

* **Scope:** Add `given(Z)`, `slice`, `CondIndependent`, `DropOutliers`, `JitterLag`, and `e_average`.
* **Deliverables:**
1. Connect the **Blackboard / Registry** so `VERIFIED` certificates automatically trigger Falsifier agents.
2. Implement Tier 3 conditional independence calibration (residualized / CRT).
3. Add diagnostic probes (`JarqueBera`, `ARCH_LM`, `TailDep`) to populate `diagnostics.residual_profile`.



### Phase 3: Deterministic Sketch Lowering to the Modeling DSL

* **Scope:** Build the compiler pass `Certificate -> Modeling DSL Sketch (?holes)`.
* **Deliverables:**
1. Map `provenance` $\to$ `Spaces`, `claim` $\to$ `Wiring`, and `diagnostics` $\to$ `Noise Kernels`.
2. Wire the **Model Synthesizer** agent to propose 3–5 hole completions per verified certificate.
3. Connect the **Out-of-Sample Lockbox** returning only coarse pass/fail signals to prevent holdout overfitting.
