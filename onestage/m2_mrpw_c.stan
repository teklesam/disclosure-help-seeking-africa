// M2: MRP, weighted MRP and MRPW for one cascade outcome (Plan 49).
// mode 1 = unweighted MRP; 2 = weighted MRP (pseudo-likelihood, w_i as power); 3 = MRPW (Gelman, Si, West & Gabry 2026):
// Plan 49a: centred survey log-SDs of the weight residuals; otherwise identical to m2_mrpw.stan
// joint model of y | x, v and v | x with survey-specific residual SD (their eq. 9-10); population distribution of
// v in cell j is Normal(g_j + sigma_s^2, sigma_s) (their eq. 7/10); E(y | cell) by Monte Carlo over v and a new PSU.
data {
  int<lower=1> N; int<lower=1> S; int<lower=1> T; int<lower=1> H; int<lower=1> J;
  int<lower=1, upper=3> mode;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=S> srv;
  array[N] int<lower=1, upper=T> str;
  array[N] int<lower=1, upper=H> psu;
  vector[N] age1519;                 // 1 if aged 15-19
  vector[N] v;                       // log weight, centred within survey
  vector[N] wn;                      // weights normalised to sum to n within survey (mode 2 only)
  array[J] int<lower=1, upper=S> j_srv;
  array[J] int<lower=1, upper=T> j_str;
  vector[J] j_age;
  int<lower=1> L;                    // Monte Carlo draws per cell
  real a0;
}
parameters {
  real A; real<lower=0> sig_s; vector[S] zs;
  real b_age; real<lower=0> sig_k; vector[T] zk;
  real<lower=0> sig_h; vector[H] zh;
  // MRPW parts (sampled from their priors when mode != 3)
  real lam; real<lower=0> sig_lam; vector[S] zl;
  vector[S] g0; real g_age; real<lower=0> sig_gk; vector[T] zgk;
  real m_lsv; real<lower=0> s_lsv; vector[S] lsv;   // centred (Plan 49a)
}
transformed parameters {
  vector[S] alpha = A + sig_s * zs;
  vector[T] eta = sig_k * zk;
  vector[S] lam_s = lam + sig_lam * zl;
  vector[S] sig_v = exp(lsv);                         // survey-specific residual SD of log weights
  vector[T] geta = sig_gk * zgk;
}
model {
  A ~ normal(a0, 1.5); sig_s ~ normal(0, 1); zs ~ std_normal();
  b_age ~ normal(0, 1); sig_k ~ normal(0, 1); zk ~ std_normal();
  sig_h ~ normal(0, 1); zh ~ std_normal();
  lam ~ normal(0, 1); sig_lam ~ normal(0, 0.5); zl ~ std_normal();
  g0 ~ normal(0, 2); g_age ~ normal(0, 1); sig_gk ~ normal(0, 1); zgk ~ std_normal();
  m_lsv ~ normal(0, 1); s_lsv ~ normal(0, 0.5); lsv ~ normal(m_lsv, s_lsv);
  {
    vector[N] lp = alpha[srv] + eta[str] + b_age * age1519 + sig_h * zh[psu];
    if (mode == 3) {
      lp += lam_s[srv] .* v;
      v ~ normal(g0[srv] + geta[str] + g_age * age1519, sig_v[srv]);   // weight model
    }
    if (mode == 2) {
      for (i in 1:N) target += wn[i] * bernoulli_logit_lpmf(y[i] | lp[i]);
    } else {
      y ~ bernoulli_logit(lp);
    }
  }
}
generated quantities {
  vector[J] Yj;                                   // population mean of y in each cell
  for (j in 1:J) {
    real acc = 0;
    int s = j_srv[j];
    real base = alpha[s] + eta[j_str[j]] + b_age * j_age[j];
    real gj = g0[s] + geta[j_str[j]] + g_age * j_age[j];
    for (l in 1:L) {
      real e = base + sig_h * normal_rng(0, 1);   // a new PSU
      if (mode == 3) e += lam_s[s] * normal_rng(gj + square(sig_v[s]), sig_v[s]);
      acc += inv_logit(e);
    }
    Yj[j] = acc / L;
  }
}
