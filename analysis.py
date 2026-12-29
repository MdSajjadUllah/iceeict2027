"""
Analysis code, ICEEICT 2027 paper 2126
Adaptive Privacy-Budget Allocation in Federated Medical Imaging:
A Technical Analysis of Normalization and Privacy Accounting

Run:    python analysis.py          (about one minute, no GPU)
Needs:  numpy, scipy, matplotlib, and ssim_scores.csv in the same folder
Writes: results.txt, table_client_size.csv, table_normalization.csv,
        table_subsampling.csv, fig1.pdf, fig1.png

Input: ssim_scores.csv holds the 100 SSIM values per dataset read from the
published Figs. 3 and 4 of Zheng et al., Sensors 25(9):2847, 2025, by locating
each marker centre in the embedded image and scaling it to the axes.

No model is trained and no attack is run. beta is the parameter that Zheng et
al. call alpha. Every epsilon below holds only for the mechanism named beside
it; none is an audit of the original implementation.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

try:
    HERE = Path(__file__).resolve().parent
except NameError:                      # pasted into a notebook cell
    HERE = Path.cwd()

BETAS = (0.5, 1.0, 2.0)
EPS, DELTA = 2.0, 1e-5                 # uniform reference target
CLIENTS = 10                           # stated by Zheng et al.
# Images per client are not stated by Zheng et al.; an equal split is assumed.
# X-ray: COVID-QU-Ex, 21,715 training images. Fundus: AIROGS, 101,442 images.
N = {"X-ray": round(21715 / CLIENTS + 1e-9), "Fundus": round(101442 / CLIENTS)}

raw = np.genfromtxt(HERE / "ssim_scores.csv", delimiter=",", skip_header=1)
S = {"X-ray": raw[:, 1], "Fundus": raw[:, 2]}

LOG = []
def say(*a):
    t = " ".join(str(x) for x in a)
    print(t)
    LOG.append(t)

def save(name, head, rows):
    with open(HERE / name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


# ---------------- allocation rules: score R_i for each sample ----------------
def score(rule, s, n):
    """All rules then use eps_i ~ exp(-beta R_i) and sigma_i ~ 1/eps_i."""
    if rule == "Sum":                  # Zheng et al., Eq. (5): s_i / sum_j s_j
        return s / (n * s.mean())      # sum over n samples with this mean
    if rule == "Raw SSIM":
        return s
    if rule == "Min-max":
        return (s - s.min()) / (s.max() - s.min())
    if rule == "Rank":
        return np.argsort(np.argsort(s, kind="stable"), kind="stable") / (len(s) - 1)

RULES = ("Sum", "Raw SSIM", "Min-max", "Rank")

def allocate(R, beta):
    """Fix mean(1/sigma) to the uniform reference. Returns the budget ratio,
    the mean Gaussian RDP cost Q, and sigma_min / sigma_unif."""
    inv = np.exp(-beta * R)
    inv = inv / inv.mean()             # sigma_unif / sigma_i
    return inv.max() / inv.min(), (inv ** 2).mean(), 1 / inv.max()


# ---------------- closed forms of the paper (rank rule, large n) -------------
q_cost = lambda b: b * (1 - np.exp(-2 * b)) / (2 * (1 - np.exp(-b)) ** 2)   # Eq. (11)
sig_min = lambda b: (1 - np.exp(-b)) / b                                    # Eq. (12)
sig_mean = lambda b: (np.exp(b) - 1) / b                                    # Eq. (14)


# ---------------- privacy accountants ----------------------------------------
def eps_gauss(sigma, T):
    """Eq. (15): T Gaussian steps, no subsampling, minimum over the order."""
    a = T / (2 * sigma ** 2)
    return a + 2 * np.sqrt(a * np.log(1 / DELTA))

ORDERS = np.unique(np.concatenate([np.arange(1.05, 3, .05), np.arange(3, 12, .25),
                                   np.arange(12, 65), np.arange(66, 257, 6),
                                   np.arange(272, 1025, 32)]))

def rdp_sub(q, sigma, orders=ORDERS, m=6001):
    """RDP of one Poisson-subsampled Gaussian step (Mironov, Talwar, Zhang 2019),
    by numerical integration."""
    orders = np.atleast_1d(np.asarray(orders, float))
    lo, hi = -14 * sigma, orders[:, None] + 14 * sigma
    z = lo + (hi - lo) * np.linspace(0, 1, m)[None, :]
    logr = np.logaddexp(np.log1p(-q), np.log(q) + (2 * z - 1) / (2 * sigma ** 2))
    out = logsumexp(norm.logpdf(z, scale=sigma) + orders[:, None] * logr, axis=1)
    return np.maximum(out + np.log((hi - lo)[:, 0] / (m - 1)), 0) / (orders - 1)

def eps_sub(sigma, q, T):
    return float(np.min(T * rdp_sub(q, sigma) + np.log(1 / DELTA) / (ORDERS - 1)))

def calibrate(f, hi):
    """Smallest sigma for which the uniform reference meets EPS."""
    return brentq(lambda s: f(s) - EPS, 0.2, hi, xtol=1e-9)

def reference(n, B=None, epochs=None, T=200):
    """Returns (sigma_unif, function sigma -> epsilon)."""
    if B is None:
        f = lambda s: eps_gauss(s, T)
        return calibrate(f, 5000), f
    q, T = B / n, int(np.ceil(epochs * n / B))
    f = lambda s: eps_sub(s, q, T)
    return calibrate(f, 300), f


def main():
    say("0. INPUT SCORES")
    for d, s in S.items():
        say(f"   {d:7s} n={len(s)}  max={s.max():.3f} (sample {s.argmax()+1})  min={s.min():.3f}"
            f" (sample {s.argmin()+1})  mean={s.mean():.3f}  (max-min)/mean={(s.max()-s.min())/s.mean():.3f}")

    say("\n1. WORKED EXAMPLE OF ZHENG ET AL. (Sec. III-B)")
    x = np.array([.88, .65, .47]); y = np.array([.40, .30, .21])
    say(f"   Eq. (2) gives {np.round(x/x.sum(), 3)}: ratio {np.exp((x.max()-x.min())/x.sum()):.4f}")
    say(f"   reported values {y}: ratio {np.exp(y.max()-y.min()):.4f}")

    say("\n2. SUM RULE: MAX/MIN BUDGET RATIO AGAINST CLIENT SIZE, Eq. (5)")
    say("   n_k      X-ray: b=0.5    b=1     b=2     Fundus: b=0.5   b=1     b=2")
    rows = []
    for n in (3, 9, 100, 1000, 2172, 3392, 10144):
        v = [allocate(score("Sum", S[d], n), b)[0] for d in S for b in BETAS]
        rows.append([n, *v])
        say(f"   {n:<7d}       " + "  ".join(f"{t:.4f}" for t in v[:3]) + "          "
            + "  ".join(f"{t:.4f}" for t in v[3:]))
    save("table_client_size.csv", ["n_k"] + [f"{d}_beta{b:g}" for d in S for b in BETAS], rows)

    say("\n3. CLOSED FORMS FOR THE RANK RULE, Eqs. (11), (12), (14)")
    for b in BETAS:
        say(f"   beta={b:g}: Q={q_cost(b):.3f}  sigma_min/sigma_unif={sig_min(b):.3f}  mean sigma ratio={sig_mean(b):.2f}")

    say("\n4. NO SUBSAMPLING, Eq. (15): THE ESTIMATE DOES NOT DEPEND ON T")
    for T in (50, 200, 1000, 5000):
        su, f = reference(None, T=T)
        say(f"   T={T:<5d} sigma_unif={su:7.2f}  eps(beta=0.5,1,2) = " + "  ".join(f"{f(su*sig_min(b)):.2f}" for b in BETAS))

    # check of the subsampled accountant against the exact integer-order formula
    err = 0
    for q, s in ((1 / 2172, .72), (32 / 2172, 1.26), (32 / 2172, 3.14)):
        for a in (2, 3, 8, 16):
            k = np.arange(a + 1)
            lt = (gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1) + (a - k) * np.log1p(-q)
                  + k * np.log(q) + (k * k - k) / (2 * s * s))
            ex = logsumexp(lt) / (a - 1)
            err = max(err, abs(rdp_sub(q, s, [a])[0] / ex - 1))
    say(f"\n   accountant check, largest relative error: {err:.1e} ->", "PASS" if err < 1e-6 else "FAIL")

    say("\n5. FOUR NORMALIZATIONS, TWO DATASETS (uniform reference eps=2, delta=1e-5)")
    say("   eps = estimate for the least-noisy sample. B = batch size, 10 epochs assumed.")
    say("   dataset  rule      beta  ratio    Q       smin/sunif  eps:none   B=32     B=1")
    rows = []
    for d, s in S.items():
        refs = [reference(None), reference(N[d], 32, 10), reference(N[d], 1, 10)]
        for r in RULES:
            for b in BETAS:
                ratio, Q, m = allocate(score(r, s, N[d]), b)
                e = [f(su * m) for su, f in refs]
                rows.append([d, N[d], r, b, ratio, Q, m, *e])
                say(f"   {d:7s}  {r:8s}  {b:<4g}  {ratio:.4f}  {Q:.4f}  {m:.3f}       "
                    + "  ".join(f"{t:7.2f}" for t in e))
    save("table_normalization.csv", ["dataset", "n_k", "rule", "beta", "budget_ratio", "Q", "sigma_min_over_unif",
                                     "eps_no_subsampling", "eps_B32_10epochs", "eps_B1_10epochs"], rows)

    say("\n6. RANK RULE, X-RAY CLIENT SIZE 2172: BATCH SIZE AND EPOCHS")
    say("   B    epochs  sigma_unif   eps(beta=0.5)  eps(beta=1)  eps(beta=2)")
    rows = []
    for B in (32, 1):
        for E in (1, 10, 50, 100):
            su, f = reference(N["X-ray"], B, E)
            e = [f(su * sig_min(b)) for b in BETAS]
            rows.append([B, E, su, *e])
            say(f"   {B:<4d} {E:<7d} {su:.3f}        " + "        ".join(f"{t:6.2f}" for t in e))
    save("table_subsampling.csv", ["batch", "epochs", "sigma_unif", "eps_beta0.5", "eps_beta1", "eps_beta2"], rows)

    figure()
    (HERE / "results.txt").write_text("\n".join(LOG) + "\n")
    print("\nDONE. Results are saved in results.txt")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "dejavuserif",
                         "font.size": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 3.6), layout="constrained")
    n = np.logspace(np.log10(3), np.log10(2e4), 200)
    for d, ls, c, mk in (("X-ray", "-", "#0072B2", "o"), ("Fundus", "--", "#D55E00", "s")):
        k = (S[d].max() - S[d].min()) / S[d].mean()
        a.loglog(n, np.exp(k / n) - 1, ls, color=c, lw=1.3, label=d)
        a.plot(N[d], np.exp(k / N[d]) - 1, mk, color=c, ms=5)
        a.annotate(rf"$n_k={N[d]}$", (N[d], np.exp(k / N[d]) - 1), xytext=(-5, -4), textcoords="offset points",
                   ha="right", va="top", fontsize=7)
    a.set(xlabel=r"Client size $n_k$", ylabel=r"$\epsilon_{\max}/\epsilon_{\min}-1$", ylim=(2e-5, 2),
          title=r"(a) Sum normalization, $\beta=1$")
    a.legend(loc="upper right")
    bs = np.linspace(0, 2, 41)
    su, f = reference(None)
    for r, ls, c in (("Min-max", "-.", "#D55E00"), ("Rank", "--", "#0072B2"),
                     ("Raw SSIM", ":", "#007A5A"), ("Sum", "-", "black")):
        b.plot(bs, [f(su * allocate(score(r, S["X-ray"], N["X-ray"]), t)[2]) for t in bs], ls, color=c, lw=1.4, label=r)
    b.set(xlabel=r"Adjustment parameter $\beta$", ylabel=r"$\epsilon_{\mathrm{acct,min}}$", xlim=(0, 2), ylim=(1.5, 7.5),
          title="(b) Least-noisy sample, X-ray, no subsampling")
    b.legend(loc="upper left")
    fig.savefig(HERE / "fig1.pdf")
    fig.savefig(HERE / "fig1.png", dpi=250)


if __name__ == "__main__":
    main()
