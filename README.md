PoissonTracking
================

Overview
--------
PoissonTracking is a small demonstration of using Infer.NET to infer a smooth, time-varying Poisson rate from count data. The model assumes a latent log-rate x_t that follows a Gaussian random walk and observed counts y_t drawn from a Poisson with rate lambda_t = exp(x_t).

Generative model
----------------
For t = 0..T-1:

- x_0 ~ Normal(0, sigma0^2)
- x_t | x_{t-1} ~ Normal(x_{t-1}, sigmaTrans^2)
- y_t | x_t ~ Poisson(lambda_t) with lambda_t = exp(x_t)

This is a standard log-link generalized linear model with temporal smoothing imposed by the Gaussian random walk.

Files
-----
- `Program.cs` — simulator + Infer.NET model + inference runner. Generates synthetic data by default and prints a table comparing true vs estimated rates and posterior statistics for each latent x_t.

Quick start
-----------
From the repository root:

```bash
dotnet restore
dotnet build
dotnet run --project PoissonTracking
```

This runs the built-in simulator (100 timesteps) and prints a table with columns:

- Time — timestep index
- TrueRate — exp(true x_t) from the simulator
- EstRate — E[exp(x_t)] under the posterior (computed as exp(mu + var/2) for Gaussian posterior on x_t)
- Obs — observed Poisson count y_t
- mu(x) — posterior mean for x_t
- var(x) — posterior variance for x_t
- 95%CI_low, 95%CI_high — 95% credible interval for x_t (mu ± 1.96*sd)

Interpreting the output
-----------------------
- x_t is a log-rate. The model outputs posterior summaries for x_t (mu and var). To get the expected rate on the original (positive) scale use:
  E[lambda_t] = E[exp(x_t)] = exp(mu + var / 2)

- The credible interval printed is for x_t (log-space). If you want an interval for the rate, transform the endpoints:
  LowerRate = exp(ci_low), UpperRate = exp(ci_high).
  Note this is not the exact 95% interval for the rate because exp is nonlinear; a more accurate interval can be computed by sampling from the Gaussian posterior and transforming.

- Early timesteps may look biased toward the prior — this is expected because of prior influence and the smoothing imposed by the random walk. You can reduce this effect by a less informative prior on x_0 or by increasing the transition variance.

Tuning parameters
-----------------
- Initial prior variance for x_0 (in `Program.cs`): controls how strongly the prior pulls early estimates.
- Transition variance `sigmaTrans^2` (in `Program.cs`, set to a small value by default): controls how smooth the latent trajectory is. Larger values allow faster changes.
- Number of inference iterations (InferenceEngine.NumberOfIterations): increase this if estimates look unstable.

Practical suggestions
---------------------
- If counts are large, scale the prior/transition variance appropriately because exp(x) grows quickly.
- Print or save the posterior mean and variance to CSV for plotting/inspection. The README does not include plotting code to keep the demo dependency-free.
- To obtain uncertainty on the rate, sample from the Gaussian posterior for x_t and exponentiate the samples to build Monte Carlo credible intervals for λ_t.

Extending the model
-------------------
- Learn the transition variance from the data by placing a Gamma hyperprior on precision (or prior on variance) and make transitions depend on that hyperparameter.
- Add covariates with a linear term in the log-rate: x_t = z_t^T beta + w_t where w_t is the random walk.
- Replace the Gaussian random walk with an AR(1) or more structured state-space process.
