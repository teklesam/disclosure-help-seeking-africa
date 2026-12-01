// Plan 49a MB: vectorised Stan version of the ulam model in 98_ulam_mb.R (same parameters, priors and likelihood).
// Row i = one woman at risk of one cascade step; logit Pr(step taken) =
//   abar[k] + sc*xi[k,c] + ss*zeta[k,s] + sh*u[h] + sum_j (b[k,j] + t[k,j]*z[k][c,j]) * x[i,j]
functions {
  real partial_sum_lpmf(array[] int y_slice, int start, int end, matrix X, array[] int cs, vector icpt, matrix B) {
    return bernoulli_logit_lupmf(y_slice | icpt[start:end] + rows_dot_product(X[start:end], B[cs[start:end]]));
  }
}
data {
  int<lower=1> N; int<lower=1> K; int<lower=1> C; int<lower=1> S; int<lower=1> H;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=3> step;
  array[N] int<lower=1, upper=C> cid;
  array[N] int<lower=1, upper=S> sid;
  array[N] int<lower=1, upper=H> hid;
  matrix[N, K] X;
  int<lower=1> grain;
}
transformed data {
  array[N] int cs;                                   // row of the stacked (step, country) slope matrix
  for (i in 1:N) cs[i] = (step[i] - 1) * C + cid[i];
}
parameters {
  vector[3] abar;                                    // step means (logit)
  real<lower=0> sc; real<lower=0> ss; real<lower=0> sh;
  matrix[3, C] xi;                                   // country x step intercepts (non-centred)
  matrix[3, S] zeta;                                 // survey x step intercepts (non-centred)
  vector[H] u;                                       // PSU intercepts (non-centred)
  matrix[3, K] b;                                    // pooled log OR, step x term
  matrix<lower=0>[3, K] t;                           // between-country SD, step x term
  array[3] matrix[C, K] z;                           // standardised country deviations
}
transformed parameters {
  matrix[3 * C, K] B;                                // country slopes, stacked by step
  for (k in 1:3)
    B[((k - 1) * C + 1):(k * C)] = rep_matrix(b[k], C) + z[k] .* rep_matrix(t[k], C);
}
model {
  vector[N] icpt;
  for (i in 1:N)
    icpt[i] = abar[step[i]] + sc * xi[step[i], cid[i]] + ss * zeta[step[i], sid[i]] + sh * u[hid[i]];
  abar ~ normal(-0.85, 1.5);
  sc ~ exponential(1); ss ~ exponential(1); sh ~ exponential(1);
  to_vector(xi) ~ std_normal(); to_vector(zeta) ~ std_normal(); u ~ std_normal();
  to_vector(b) ~ normal(0, 1);
  to_vector(t) ~ normal(0, 0.5);                     // half-normal (t >= 0)
  for (k in 1:3) to_vector(z[k]) ~ std_normal();
  target += reduce_sum(partial_sum_lupmf, y, grain, X, cs, icpt, B);
}
