"""Exploratory, not pre-registered (2026-12-09): amortized inference of the latent positions with a GNN encoder (a VAE or
an autoencoder) in place of EM's per-graph mean field. Same graphs, masks and score as confirm.py (SETTING=true) and
confirm_learned.py (SETTING=learned); nothing there changes.
  encoder   a message-passing GNN on the observed graph (hidden pairs removed, as EM sees it). Node input: eigenvectors 2 to
            EIGS + 1 of D^-1/2 A D^-1/2 (times sqrt n) and log degree; HIDDEN wide, LAYERS residual mean-aggregation layers
  vae_cat   q(z_i) categorical over EM's M cells, trained on objective (1) exactly (the mean-field ELBO soft EM maximizes):
            the only differences from soft EM are amortization and Adam in place of coordinate ascent. R = q
  vae_gauss z_i ~ N(mu_i, sigma_i^2), position Phi(z_i), so the N(0, 1) prior is uniform on [0, 1]; W read bilinearly
            (confirm.py's onehot); reparameterized ELBO with SAMPLES draws. R = onehot(Phi(mu))
  ae        the same encoder deterministic: position Phi(mu), log-likelihood only (no prior, no noise). R = onehot(Phi(mu))
  starts    like soft EM: the encoder is first fit to each of the Fiedler, degree and angular starts (PRE steps of cross
            entropy to soft_init, or regression of mu to Phi^-1 of the start), then trained on its objective for STEPS; each
            graph keeps the start whose run has the best objective on it (no truth used). vae_cat from a random init
            (no start) alongside as a diagnostic
  true W    the encoder is fit to the seed's K graphs themselves (transductive, like EM) and W is the truth. Soft EM with its
            start rule is recomputed on the same graphs as the baseline (its e must equal confirm_gph_*.json's)
  learned W confirm_learned.py's training and test graphs and its round-0 start choice; ROUNDS x (STEPS_ROUND encoder steps,
            then em_positions.py's M step on the encoder's R), random eigenvector signs while training; the test graphs'
            R is the encoder's output under the learned W (inductive: no per-graph optimization). e as confirm_learned.py,
            compared with its likelihood arm (soft EM) from confirm_learned_gph_*.json
Hyperparameters were set on smoke seed 100 (SEED0=100 SEEDS=1), off the seeds reported.
  ./vae_run.sh gph_ring_n300                     (SETTING=learned for the learned-W setting; GPU if visible)
"""
import copy, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
dataset = sys.argv[1] if len(sys.argv) > 1 else "gph_ring_n300"
SETTING = os.environ.get("SETTING", "true")
KINDS = os.environ.get("KINDS", "vae_cat,vae_gauss,ae").split(",")
EIGS, HIDDEN, LAYERS, LR = int(os.environ.get("EIGS", 16)), int(os.environ.get("HIDDEN", 128)), int(os.environ.get("LAYERS", 4)), float(os.environ.get("LR", 1e-3))
PRE, STEPS, SAMPLES = int(os.environ.get("PRE", 300)), int(os.environ.get("STEPS", 10000)), int(os.environ.get("SAMPLES", 4))
STEPS_ROUND = int(os.environ.get("STEPS_ROUND", 1250))
FT = int(os.environ.get("FT", 0))      # learned W: per-test-graph fine-tuning steps (0: none); output tagged _ft
TAG = f"_ft{FT}" if FT else ""
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

lib = (SRC / "confirm_learned.py").read_text().split("\nt0 = time.time()")[0]
sys.argv = [str(SRC / "confirm_learned.py"), dataset]
cl = {"__name__": "confirm_learned_lib", "__file__": str(SRC / "confirm_learned.py")}
exec(compile(lib, str(SRC / "confirm_learned.py"), "exec"), cl)
sys.argv = [str(SRC / "vae_positions.py"), dataset]
cs = cl["cs"]
SEEDS, K, SEED0, n, M, family, density, sg, uniform = (cs[k] for k in "SEEDS K SEED0 n M family density sg uniform".split())
sample_graph, prepare, objective, sq_errors, STARTS, START_NAMES, AVG_DEG = (cs[k] for k in
    "sample_graph prepare objective sq_errors STARTS START_NAMES AVG_DEG".split())
soft_init, soft_e_step, cand, W_true, logs, p_true = (cs[k] for k in "soft_init soft_e_step cand W_true logs p_true".split())
m_step, ROUNDS = cl["m_step"], cl["ROUNDS"]
L = ROOT / "results"
cl["w_sample"] = w_sample = sg.graphon(family)
LOG_M = float(np.log(M))


# ---- inputs -------------------------------------------------------------------------------------------------------
def features(A):
    """(n, EIGS + 1): eigenvectors 2.. of D^-1/2 A D^-1/2 by descending eigenvalue, times sqrt n, and centred log degree."""
    d = A.sum(1); s = 1 / d.clamp_min(1).sqrt()
    vals, vecs = torch.linalg.eigh((s[:, None] * A * s[None, :]).double())
    V = vecs[:, vals.argsort(descending=True)[1:EIGS + 1]].float() * np.sqrt(A.size(0))
    ld = torch.log1p(d); return torch.cat([V, (ld - ld.mean())[:, None]], 1)


def batch(ts):
    """The graphs (all of one n) stacked on DEV: A, obs, mean-aggregation matrix, features, observed pairs."""
    A = torch.stack([t["A"] for t in ts]).to(DEV); obs = torch.stack([t["obs"] for t in ts]).to(DEV)
    agg = A / A.sum(2, keepdim=True).clamp_min(1)
    X = torch.stack([features(t["A"]) for t in ts]).to(DEV)
    return dict(A=A, obs=obs, agg=agg, X=X, pairs=obs.sum((1, 2)) / 2)


# ---- encoder ------------------------------------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(s, d_in, d_out):
        super().__init__()
        s.inp = nn.Linear(d_in, HIDDEN)
        s.layers = nn.ModuleList([nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)) for _ in range(LAYERS)])
        s.norms = nn.ModuleList([nn.LayerNorm(HIDDEN) for _ in range(LAYERS)])
        s.out = nn.Linear(HIDDEN, d_out)

    def forward(s, X, agg):
        h = s.inp(X)
        for f, norm in zip(s.layers, s.norms):
            h = norm(h + f(torch.cat([h, agg @ h], -1)))
        return s.out(h)


def Phi(z):
    return 0.5 * (1 + torch.erf(z / np.sqrt(2)))


def bilinear(u):
    """confirm.py's onehot, batched and differentiable in u: r_i^T W r_j = W(u_i, u_j) by bilinear interpolation."""
    x = (u * (M - 1)).clamp(0, M - 1 - 1e-4); lo = x.detach().floor().long(); fr = x - lo
    R = torch.zeros(*u.shape, M, device=u.device)
    return R.scatter(-1, lo[..., None], (1 - fr)[..., None]).scatter_add(-1, (lo + 1).clamp(max=M - 1)[..., None], fr[..., None])


def per_graph_objective(kind, out, b, W, samples=SAMPLES):
    """Objective per observed pair, per graph (B,). vae_cat: objective (1) exactly; vae_gauss: the reparameterized ELBO;
    ae: the log-likelihood at the point positions."""
    log_on, log_off = logs(W)
    if kind == "vae_cat":
        logr = torch.log_softmax(out, -1); r = logr.exp()
        rAr, rOr = r.transpose(1, 2) @ b["A"] @ r, r.transpose(1, 2) @ b["obs"] @ r
        ll = (rAr * (log_on - log_off)).sum((1, 2)) + (rOr * log_off).sum((1, 2))
        kl = (r * logr).sum((1, 2)) + r.size(1) * LOG_M
        return (ll / 2 - kl) / b["pairs"]
    mu, sigma = out[..., 0], F.softplus(out[..., 1]) + 1e-4
    zs = [mu] if kind == "ae" else [mu + sigma * torch.randn_like(mu) for _ in range(samples)]
    ll = 0
    for z in zs:
        R = bilinear(Phi(z))
        P = (R @ W @ R.transpose(1, 2)).clamp(1e-12, 1 - 1e-6)
        ll = ll + (b["A"] * torch.log(P) + (b["obs"] - b["A"]) * torch.log1p(-P)).sum((1, 2)) / 2
    ll = ll / len(zs)
    if kind == "ae":
        return ll / b["pairs"]
    kl = 0.5 * (mu ** 2 + sigma ** 2 - 1 - 2 * torch.log(sigma)).sum(1)
    return (ll - kl) / b["pairs"]


def positions_R(kind, out):
    """The R the score uses: q itself (vae_cat, as soft EM's soft R), else the bilinear R of Phi(mu)."""
    return torch.softmax(out, -1) if kind == "vae_cat" else bilinear(Phi(out[..., 0]))


def new_encoder(kind, seed):
    torch.manual_seed(seed)
    return Encoder(EIGS + 1, M if kind == "vae_cat" else 2).to(DEV)


def pretrain(enc, kind, b, u0):
    """Fit the encoder to a start's positions u0 (B, n): soft EM's soft_init target, or mu = Phi^-1(u0) at sigma 0.1."""
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    target = torch.stack([soft_init(u) for u in u0.cpu()]).to(DEV) if kind == "vae_cat" else \
        torch.special.ndtri(u0.clamp(1e-3, 1 - 1e-3))
    for _ in range(PRE):
        out = enc(b["X"], b["agg"])
        if kind == "vae_cat":
            loss = -(target * torch.log_softmax(out, -1)).sum(-1).mean()
        else:
            loss = F.mse_loss(out[..., 0], target) + F.mse_loss(out[..., 1], torch.full_like(target, float(np.log(np.expm1(0.1)))))
        opt.zero_grad(); loss.backward(); opt.step()
    return opt


def train(enc, kind, b, W, steps, opt=None, flip=False):
    opt = opt or torch.optim.Adam(enc.parameters(), lr=LR)
    for _ in range(steps):
        X = b["X"]
        if flip:    # random eigenvector signs per graph (the log-degree column kept)
            sign = torch.ones_like(X[:, :1, :]); sign[..., :EIGS] = torch.randint(0, 2, (X.size(0), 1, EIGS), device=DEV) * 2 - 1
            X = X * sign
        loss = -per_graph_objective(kind, enc(X, b["agg"]), b, W).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return opt


@torch.no_grad()
def evaluate(enc, kind, b, W):
    """(R on CPU (B, n, M), objective per graph (B,)); vae_gauss's ELBO with 32 draws."""
    out = enc(b["X"], b["agg"])
    return positions_R(kind, out).cpu(), per_graph_objective(kind, out, b, W, samples=32).cpu()


def start_positions(ts, s):
    return torch.stack([STARTS[s](t) for t in ts]).to(DEV)


# ---- settings -----------------------------------------------------------------------------------------------------
def soft_em(t, W):
    rs = {s: soft_e_step(t["A"], t["obs"], soft_init(STARTS[s](t)), W, uniform) for s in START_NAMES}
    return max(rs.values(), key=lambda r: objective(t["A"], t["obs"], r, W))


def e_of(Rs, ts, W):
    err = ref = 0.0
    for R, t in zip(Rs, ts):
        a, c = sq_errors(R, p_true(t), W); err += a; ref += c
    return float(np.sqrt(err / ref))


def run_true(seed):
    rng, gen = np.random.default_rng((seed, sg.names().index(family))), torch.Generator().manual_seed(seed)
    ts = []
    for k in range(K):     # confirm.py's draws in its order: the same graphs and masks
        A, obs, extra = prepare(sample_graph(w_sample, n, AVG_DEG, rng), gen, True)
        ts.append(dict(A=A, obs=obs, **extra))
    b, W = batch(ts), W_true.to(DEV)
    res = {"soft EM": e_of([soft_em(t, W_true) for t in ts], ts, W_true)}
    for kind in KINDS:
        runs = {}
        for i, s in enumerate(START_NAMES + (("random",) if kind == "vae_cat" else ())):
            enc = new_encoder(kind, seed * 100 + i)
            opt = pretrain(enc, kind, b, start_positions(ts, s)) if s != "random" else None
            train(enc, kind, b, W, STEPS, opt)
            runs[s] = evaluate(enc, kind, b, W)
            res[f"{kind} from {s}"] = e_of(runs[s][0], ts, W_true)
        best = torch.stack([runs[s][1] for s in START_NAMES]).argmax(0)     # per graph, by its own objective
        res[kind] = e_of([runs[START_NAMES[j]][0][g] for g, j in enumerate(best.tolist())], ts, W_true)
        res[f"{kind} objective"] = float(torch.stack([runs[s][1] for s in START_NAMES]).max(0).values.mean())
        print(f"  seed {seed} {kind:9s} e {res[kind]:.3f}   (from " + ", ".join(f"{s} {res[f'{kind} from {s}']:.3f}" for s in runs)
              + f")   soft EM {res['soft EM']:.3f}   [{time.time() - t0:.0f} s]", flush=True)
    res["soft EM objective"] = float(np.mean([objective(t["A"], t["obs"], soft_em(t, W_true), W_true) for t in ts]))
    return res


def run_learned(seed):
    fi = sg.names().index(family)
    trains = cl["draw"](np.random.default_rng((seed, fi, 1)), torch.Generator().manual_seed(seed), False, K)
    tests = cl["draw"](np.random.default_rng((seed, fi, 2)), torch.Generator().manual_seed(seed + 10_000), True, K)
    W0, ll0 = {}, {}
    for s in START_NAMES:      # confirm_learned.py's round-0 start choice
        rs = [soft_init(STARTS[s](t)) for t in trains]
        W0[s] = m_step([(t["A"], t["obs"], None) for t in trains], rs, torch.full((M, M), density), False)[0]
        ll0[s] = sum(objective(t["A"], t["obs"], r, W0[s]) for t, r in zip(trains, rs))
    start = max(ll0, key=ll0.get)
    btr, bte = batch(trains), batch(tests)
    res = dict(start=start)
    for kind in KINDS:
        enc, W = new_encoder(kind, seed * 100), W0[start].clone()
        opt = pretrain(enc, kind, btr, start_positions(trains, start))
        for _ in range(ROUNDS):
            opt = train(enc, kind, btr, W.to(DEV), STEPS_ROUND, opt, flip=True)
            R_tr, _ = evaluate(enc, kind, btr, W.to(DEV))
            W, _ = m_step([(t["A"], t["obs"], None) for t in trains], list(R_tr), W, False)
        R_te, obj = evaluate(enc, kind, bte, W.to(DEV))
        res[kind] = e_of(R_te, tests, W)
        res[f"{kind} train e"] = e_of(evaluate(enc, kind, btr, W.to(DEV))[0], trains, W)
        extra = ""
        if FT:     # semi-amortized: a copy of the encoder per test graph, FT more steps on that graph's objective, W fixed
            R_ft, obj_ft = [], []
            for i in range(len(tests)):
                b1 = {k: v[i:i + 1] for k, v in bte.items()}
                e1 = copy.deepcopy(enc); train(e1, kind, b1, W.to(DEV), FT)
                R1, o1 = evaluate(e1, kind, b1, W.to(DEV)); R_ft.append(R1[0]); obj_ft.append(float(o1[0]))
            res[f"{kind} fine-tuned"] = e_of(R_ft, tests, W)
            rs_em = [soft_em(t, W) for t in tests]     # inference baseline under this arm's own W: is the gap W or inference?
            res[f"soft EM under {kind} W"] = e_of(rs_em, tests, W)
            res[f"{kind} test objective"] = float(obj.mean()); res[f"{kind} fine-tuned objective"] = float(np.mean(obj_ft))
            res[f"soft EM under {kind} W objective"] = float(np.mean([objective(t["A"], t["obs"], r, W) for t, r in zip(tests, rs_em)]))
            extra = (f"   fine-tuned {res[f'{kind} fine-tuned']:.3f}   soft EM under its W {res[f'soft EM under {kind} W']:.3f}   objective "
                     f"{res[f'{kind} test objective']:.4f} -> {res[f'{kind} fine-tuned objective']:.4f} (soft EM {res[f'soft EM under {kind} W objective']:.4f})")
        print(f"  seed {seed} (start {start}) {kind:9s} test e {res[kind]:.3f}   train e {res[f'{kind} train e']:.3f}{extra}   [{time.time() - t0:.0f} s]", flush=True)
    return res


t0 = time.time()
print(f"{dataset}: SETTING={SETTING}, seeds {SEED0}..{SEED0 + SEEDS - 1}, K {K}, n {n}, M {M}, device {DEV}; encoder {LAYERS} layers x {HIDDEN}, "
      f"{EIGS} eigenvectors; PRE {PRE}, STEPS {STEPS if SETTING == 'true' else f'{ROUNDS} x {STEPS_ROUND}'}, lr {LR}", flush=True)
per_seed = [(run_true if SETTING == "true" else run_learned)(seed) for seed in range(SEED0, SEED0 + SEEDS)]

if SETTING == "learned":
    ref = L / f"confirm_learned_{dataset}.json"
    em = json.load(open(ref))["per_seed"] if ref.exists() and SEED0 == 0 else None
    for r, i in zip(per_seed, range(SEEDS)):
        r["soft EM"] = em[i]["likelihood"]["e"] if em and i < len(em) and em[i]["start"] == r["start"] else None
tests = {}
for kind in [k for k in per_seed[0] if k in KINDS or k.endswith("fine-tuned")]:
    d = np.array([r[kind] - r["soft EM"] for r in per_seed if r.get("soft EM") is not None])
    if len(d):
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        tests[kind] = dict(mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), per_seed=d.tolist())
print(f"{dataset}, {SETTING} W: e (mean over seeds), and e[arm] - e[soft EM] paired over seeds")
for name in [k for k in per_seed[0] if k != "start" and not k.endswith("objective")]:
    vals = [r[name] for r in per_seed if r.get(name) is not None]
    t = tests.get(name)
    print(f"  {name:22s} e {np.mean(vals):.3f}" + (f"   minus soft EM {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]" if t else ""), flush=True)
smoke = "" if SEED0 == 0 and SEEDS == 3 and K == 10 else "_smoke"
json.dump(dict(per_seed=per_seed, vs_soft_em=tests, config=dict(dataset=dataset, setting=SETTING, seeds=list(range(SEED0, SEED0 + SEEDS)), K=K, n=n, M=M,
               kinds=KINDS, eigs=EIGS, hidden=HIDDEN, layers=LAYERS, lr=LR, pre=PRE, steps=STEPS, steps_round=STEPS_ROUND, rounds=ROUNDS,
               samples=SAMPLES, ft=FT, device=str(DEV))),
          open(L / f"vae_positions_{dataset}_{SETTING}{TAG}{smoke}.json", "w"), indent=1)
