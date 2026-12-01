// M1w (Plan 49b-1): M1 with each woman's log-likelihood multiplied by her normalised survey weight.
// Pseudo-likelihood: not a generative model, so read point estimates only.
// M1: one-stage hierarchical logistic model (Plan 49).
// Country-varying coefficients with the same region hierarchy and priors as the M0 stage-2 pooling;
// survey, stratum and PSU varying intercepts carry the design (Gelman et al. 2026, sec. 8). Non-centred throughout.
functions {
  real partial_ll(array[] int y_slice, int start, int end,
                  matrix X, array[] int cty, array[] int srv, array[] int str, array[] int psu,
                  matrix beta, vector alpha, vector eta, vector gam, vector wn) {
    vector[end - start + 1] lp = alpha[srv[start:end]] + eta[str[start:end]] + gam[psu[start:end]]
      + rows_dot_product(X[start:end], beta[cty[start:end]]);
    vector[end - start + 1] yv = to_vector(y_slice);
    return dot_product(wn[start:end], yv .* log_inv_logit(lp) + (1 - yv) .* log1m_inv_logit(lp));
  }
}
data {
  int<lower=1> N; int<lower=1> K;
  int<lower=1> C; int<lower=1> R; int<lower=1> S; int<lower=1> T; int<lower=1> H;
  array[N] int<lower=0, upper=1> y;
  matrix[N, K] X;                              // covariates, centred at the sample mean
  array[N] int<lower=1, upper=C> cty;
  array[N] int<lower=1, upper=S> srv;
  array[N] int<lower=1, upper=T> str;
  array[N] int<lower=1, upper=H> psu;
  array[C] int<lower=1, upper=R> reg;          // region of each country
  array[S] int<lower=1, upper=C> scty;         // country of each survey
  vector<lower=0>[N] wn;                       // d005 normalised to mean 1 within survey
  real a0;
  int<lower=1> grain;
}
parameters {
  vector[K] mu;                                // overall log-OR for each covariate
  vector<lower=0>[K] omega;                    // between-region SD of each log-OR
  vector<lower=0>[K] tau;                      // between-country (within-region) SD
  matrix[R, K] U;                              // standardised region deviations
  matrix[C, K] Z;                              // standardised country deviations
  real A; real<lower=0> om_a; real<lower=0> tau_a; real<lower=0> sig_s;
  vector[R] ua; vector[C] za; vector[S] zs;
  real<lower=0> sig_k; vector[T] zk;
  real<lower=0> sig_h; vector[H] zh;
}
transformed parameters {
  matrix[C, K] beta;                           // country log-ORs
  for (c in 1:C) beta[c] = (mu + omega .* U[reg[c]]' + tau .* Z[c]')';
  vector[C] a_c = A + om_a * ua[reg] + tau_a * za;
  vector[S] alpha = a_c[scty] + sig_s * zs;
}
model {
  mu ~ normal(0, 1);  omega ~ normal(0, 0.5);  tau ~ normal(0, 0.5);
  to_vector(U) ~ std_normal();  to_vector(Z) ~ std_normal();
  A ~ normal(a0, 1.5);  om_a ~ normal(0, 1);  tau_a ~ normal(0, 1);  sig_s ~ normal(0, 1);
  ua ~ std_normal(); za ~ std_normal(); zs ~ std_normal();
  sig_k ~ normal(0, 1); zk ~ std_normal();
  sig_h ~ normal(0, 1); zh ~ std_normal();
  target += reduce_sum(partial_ll, y, grain, X, cty, srv, str, psu,
                       beta, alpha, sig_k * zk, sig_h * zh, wn);
}
generated quantities {
  vector[K] new_country;                       // prediction for a new country (new region + new country)
  for (k in 1:K) new_country[k] = mu[k] + omega[k] * normal_rng(0, 1) + tau[k] * normal_rng(0, 1);
}
