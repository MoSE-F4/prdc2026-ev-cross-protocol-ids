#!/usr/bin/env python3
"""A4-SV (paper A3-SC) OCPP-only re-evaluation on the initial-SoC-matched subset
(request 3 from 03-evids-53, professor review item 3).

Pre-registered: results/sc_matched/preregistration.md (15:26 KST).
Reuses a4mv_sv_diagnostics.py (true_initial_soc_per_session, greedy_match) and
a4mv_train_eval.py (load, scopes_from_prefix, eval_kfold, build_models) WITHOUT
running a4mv_sv_diagnostics.main() (that would overwrite a4sv_soc_matched_reeval.csv).

Usage: python a4sv_matched_ocpp.py --boot 1000
       /usr/bin/python3 a4sv_matched_plot.py
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde, rankdata, norm
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/features")
add_path("A3-MV-SC/models")
from a4mv_sv_diagnostics import true_initial_soc_per_session, greedy_match  # noqa: E402
from a4mv_train_eval import load, scopes_from_prefix, eval_kfold, summarize, build_models  # noqa: E402
from a4mv_feature_extract import BATCH_DIRS, find_sessions  # noqa: E402

OUT = results_dir("A3-MV-SC", "sc_matched")
OFFSETS = [-5.0, -8.0, -12.0]
MODELS = ("LogisticRegression", "RandomForest", "XGBoost")


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_ci(pos, neg, nboot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(nboot)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def oof_scores(X, y, model):
    s = np.zeros(len(y))
    for seed in (0, 1, 2):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            n_pos = int(y[tr].sum())
            spw = (len(tr) - n_pos) / n_pos if n_pos else 1.0
            clf = build_models(seed, spw)[model]
            clf.fit(X[tr], y[tr])
            s[te] += clf.predict_proba(X[te])[:, 1] / 3
    return s


def bayes_bound(normal_soc, deltas, seed, m, nboot):
    x = np.asarray(normal_soc, float)

    def one(xx, rng, mm):
        f = gaussian_kde(xx)
        zn = f.resample(mm, seed=rng)[0]
        za = np.concatenate([f.resample(mm // len(deltas), seed=rng)[0] - d for d in deltas])
        logf = lambda z: f.logpdf(z)  # noqa: E731
        g = lambda z: np.log(np.mean([np.exp(f.logpdf(z + d)) for d in deltas], axis=0) + 1e-300)  # noqa: E731
        s = lambda z: g(z) - logf(z)  # noqa: E731
        return auroc(s(za), s(zn))
    pt = one(x, np.random.default_rng(seed), m)
    rng = np.random.default_rng(seed + 1)
    bs = []
    for _ in range(nboot):
        xb = rng.choice(x, len(x))
        try:
            bs.append(one(xb, rng, 3000))
        except np.linalg.LinAlgError:
            pass
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def noether_n_attack(auc, ratio=2.0, alpha=0.05, power=0.80):
    """Noether (1987): N_total = (z_a + z_b)^2 / (12 c (1-c) (AUC-0.5)^2), c = attack fraction."""
    if auc <= 0.5:
        return float("inf")
    c = 1.0 / (1.0 + ratio)
    n_total = (norm.ppf(1 - alpha) + norm.ppf(power)) ** 2 / (12 * c * (1 - c) * (auc - 0.5) ** 2)
    return float(np.ceil(n_total * c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--reuse12", action="store_true", help="reuse saved stage [1]-[2] CSV (after a stage-3 crash)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log(f"start boot={args.boot}")

    X, m, feat_cols = load()
    df = m.merge(X, on="session_id")
    scopes = scopes_from_prefix(feat_cols)
    df["true_initial_soc"] = df.session_id.map(true_initial_soc_per_session())
    df = df.dropna(subset=["true_initial_soc"])
    sv = df[df.label == 2].copy()
    normal = df[df.label == 0].copy()
    sv["scale"] = sv["scale"].astype(float)

    # matching exactly as a4mv_sv_diagnostics.analysis1, plus per-attack assignment (same greedy order)
    matched_ids = greedy_match(sv, normal, k=2, seed=0)
    matched_normal = normal[normal.session_id.isin(matched_ids)]
    rng = np.random.RandomState(0)
    order = rng.permutation(sv.index)
    assign = {}
    for i, idx in enumerate(order):
        for nid in matched_ids[2 * i:2 * i + 2]:
            assign[nid] = sv.loc[idx, "session_id"]
    log(f"matching: {len(matched_normal)} normal matched to {len(sv)} attack (1:2, no reuse); "
        f"true_initial_soc normal(all) {normal.true_initial_soc.mean():.2f}±{normal.true_initial_soc.std():.2f}, "
        f"normal(matched) {matched_normal.true_initial_soc.mean():.2f}±{matched_normal.true_initial_soc.std():.2f}, "
        f"attack {sv.true_initial_soc.mean():.2f}±{sv.true_initial_soc.std():.2f}")

    # ------------------------------------------------------------ step 0: reproduce
    old = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4sv_soc_matched_reeval.csv"))
    sub = pd.concat([sv, matched_normal], ignore_index=True)
    y = (sub.label == 2).astype(int).to_numpy()
    repro_ok = True
    repro_rows = []
    for scope in ("S-ISO", "S-OCPP", "S-CROSS"):
        summ = summarize(eval_kfold(sub[scopes[scope]].to_numpy(float), y))
        for _, r in summ.iterrows():
            o = old[(old.scope == scope) & (old.model == r.model)].auroc_mean.iloc[0]
            ok = abs(o - r.auroc_mean) <= 0.01
            repro_ok &= ok
            repro_rows.append(dict(item=f"matched {scope} {r.model} AUROC", existing=round(o, 4), reproduced=round(r.auroc_mean, 4), ok=ok))
    u, p = stats.mannwhitneyu(normal.ocpp_soc_last, sv.ocpp_soc_last, alternative="two-sided")
    old_dir = auroc(sv.ocpp_soc_last, normal.ocpp_soc_last)
    repro_rows.append(dict(item="full ocpp_soc_last AUROC (existing direction: higher=attack)", existing=0.426,
                           reproduced=round(old_dir, 4), ok=abs(old_dir - 0.426) <= 0.01))
    repro_rows.append(dict(item="full Mann-Whitney two-sided p", existing=0.29, reproduced=round(p, 4), ok=abs(p - 0.29) <= 0.01))
    repro_ok &= repro_rows[-1]["ok"] and repro_rows[-2]["ok"]
    pd.DataFrame(repro_rows).to_csv(os.path.join(OUT, "step0_reproduction.csv"), index=False)
    for r in repro_rows:
        log(f"[step0] {r}")
    if not repro_ok:
        log("[step0] REPRODUCTION FAILED -> stop (pre-registered)")
        sys.exit(2)
    log("[step0] reproduction OK")

    # ------------------------------------------------------------ per-session table (for plots)
    ps = pd.concat([normal.assign(group="normal"), sv.assign(group="attack")])
    ps["matched"] = ps.session_id.isin(matched_ids) | (ps.group == "attack")
    ps["true_soc_at_ocpp"] = np.where(ps.group == "attack", ps.ocpp_soc_last - ps.scale.astype(float).where(ps.group == "attack", 0), ps.ocpp_soc_last)
    ps["matched_to"] = ps.session_id.map(assign)
    ps[["session_id", "group", "scale", "batch", "matched", "matched_to", "true_initial_soc", "ocpp_soc_last",
        "true_soc_at_ocpp", "cross_soc_diff"]].to_csv(os.path.join(OUT, "per_session_soc.csv"), index=False)

    # ------------------------------------------------------------ [1] + [2]
    def sets():
        yield "full", "pooled", sv, normal, [5, 8, 12], normal
        for off in OFFSETS:
            a = sv[sv.scale == off]
            yield "full", f"offset{int(off)}", a, normal, [-off], normal
        yield "matched", "pooled", sv, matched_normal, [5, 8, 12], matched_normal
        for off in OFFSETS:
            a = sv[sv.scale == off]
            nids = [n for n, at in assign.items() if at in set(a.session_id)]
            nn = normal[normal.session_id.isin(nids)]
            yield "matched", f"offset{int(off)}", a, nn, [-off], nn

    rows = []
    seed = 100
    reuse = os.path.join(OUT, "a4sv_ocpp_full_vs_matched.csv")
    for basis, level, a, n, deltas, nb in ([] if args.reuse12 else sets()):
        seed += 10
        row = dict(basis=basis, level=level, n_attack=len(a), n_normal=len(n))
        ra = auroc(-a.ocpp_soc_last, -n.ocpp_soc_last)
        row["rule_auroc_low_is_attack"] = ra
        row["rule_ci_lo"], row["rule_ci_hi"] = boot_ci(-a.ocpp_soc_last, -n.ocpp_soc_last, args.boot, seed)
        row["rule_auroc_existing_direction"] = 1 - ra
        row["rule_mwu_p"] = float(stats.mannwhitneyu(a.ocpp_soc_last, n.ocpp_soc_last, alternative="two-sided").pvalue)
        s2 = pd.concat([a, n], ignore_index=True)
        yy = (s2.label == 2).astype(int).to_numpy()
        for scope in ("S-OCPP", "S-ISO", "S-CROSS"):
            Xs = s2[scopes[scope]].to_numpy(float)
            fold = summarize(eval_kfold(Xs, yy)).set_index("model")
            for mdl in MODELS:
                sc = oof_scores(Xs, yy, mdl)
                tag = f"{scope}_{mdl}"
                row[f"{tag}_fold_auroc_mean"] = fold.loc[mdl, "auroc_mean"]
                row[f"{tag}_fold_auroc_std"] = fold.loc[mdl, "auroc_std"]
                row[f"{tag}_oof_auroc"] = auroc(sc[yy == 1], sc[yy == 0])
                lo, hi = boot_ci(sc[yy == 1], sc[yy == 0], args.boot, seed + hash(tag) % 1000)
                row[f"{tag}_oof_ci_lo"], row[f"{tag}_oof_ci_hi"] = lo, hi
        pt, blo, bhi = bayes_bound(nb.ocpp_soc_last.to_numpy(float), deltas, seed, 20000, args.boot)
        row["bayes_bound"], row["bayes_ci_lo"], row["bayes_ci_hi"] = pt, blo, bhi
        row["power_n_attack_needed_at_bound"] = noether_n_attack(pt)
        rows.append(row)
        log(f"[1-2] {basis}/{level}: rule {ra:.3f} [{row['rule_ci_lo']:.3f},{row['rule_ci_hi']:.3f}] p={row['rule_mwu_p']:.3f} | "
            f"RF-OCPP oof {row['S-OCPP_RandomForest_oof_auroc']:.3f} [{row['S-OCPP_RandomForest_oof_ci_lo']:.3f},{row['S-OCPP_RandomForest_oof_ci_hi']:.3f}] | "
            f"bound {pt:.3f} [{blo:.3f},{bhi:.3f}]")
    if args.reuse12:
        res = pd.read_csv(reuse)
        log("[1-2] reused saved a4sv_ocpp_full_vs_matched.csv (--reuse12)")
    else:
        res = pd.DataFrame(rows)
        res.to_csv(reuse, index=False)

    # ------------------------------------------------------------ [3] bias diagnostics
    allsv = pd.concat([sv, normal])
    edges = np.quantile(allsv.true_initial_soc, [0, .25, .5, .75, 1.0])
    allsv["stratum"] = np.clip(np.searchsorted(edges, allsv.true_initial_soc, side="right") - 1, 0, 3)
    strata = []
    for sidx, g in allsv.groupby("stratum"):
        ga, gn = g[g.label == 2], g[g.label == 0]
        strata.append(dict(stratum=int(sidx), lo=edges[sidx], hi=edges[sidx + 1], n_attack=len(ga), n_normal=len(gn),
                           rule_auroc=auroc(-ga.ocpp_soc_last, -gn.ocpp_soc_last) if len(ga) and len(gn) else np.nan,
                           attack_true_init_mean=ga.true_initial_soc.mean() if len(ga) else np.nan,
                           normal_true_init_mean=gn.true_initial_soc.mean() if len(gn) else np.nan))
    st = pd.DataFrame(strata)
    valid = st.dropna(subset=["rule_auroc"])
    w = valid.n_attack * valid.n_normal
    strat_auc = float((valid.rule_auroc * w).sum() / w.sum())
    brng = np.random.default_rng(999)
    bs = []
    groups = {int(s): (g[g.label == 2].ocpp_soc_last.to_numpy(), g[g.label == 0].ocpp_soc_last.to_numpy())
              for s, g in allsv.groupby("stratum")}
    for _ in range(args.boot):
        num = den = 0.0
        for s, (ga, gn) in groups.items():
            if len(ga) and len(gn):
                ww = len(ga) * len(gn)
                num += ww * auroc(-brng.choice(ga, len(ga)), -brng.choice(gn, len(gn)))
                den += ww
        bs.append(num / den)
    st.to_csv(os.path.join(OUT, "bias_stratified.csv"), index=False)
    log(f"[3] stratified (true initial SoC quartiles) weighted rule AUROC = {strat_auc:.3f} "
        f"[{np.percentile(bs, 2.5):.3f},{np.percentile(bs, 97.5):.3f}]; strata: {st[['n_attack','n_normal','rule_auroc']].to_dict('records')}")

    # logistic regression (unpenalised Newton-Raphson, Wald CI) - statsmodels not installed
    Z = allsv[["ocpp_soc_last", "true_initial_soc"]].astype(float)
    Z = ((Z - Z.mean()) / Z.std()).to_numpy()
    Xl = np.c_[np.ones(len(Z)), Z]
    yl = (allsv.label == 2).astype(float).to_numpy()
    beta = np.zeros(3)
    separated = False
    for it in range(200):
        pr = np.clip(1 / (1 + np.exp(-Xl @ beta)), 1e-12, 1 - 1e-12)
        H = Xl.T @ (Xl * (pr * (1 - pr))[:, None])
        if np.linalg.cond(H) > 1e12 or np.abs(beta).max() > 30:
            separated = True
            break
        step = np.linalg.solve(H, Xl.T @ (yl - pr))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    # separation diagnostic: best linear separator accuracy via the direction ocpp_soc_last - true_initial_soc
    lin = allsv.ocpp_soc_last - allsv.true_initial_soc
    sep_auc = auroc(-lin[allsv.label == 2], -lin[allsv.label == 0])
    if separated:
        logit = dict(status="(quasi-)complete separation: MLE diverges, Wald CI undefined", iterations=it,
                     coef_ocpp_soc_last_z_at_stop=beta[1], coef_true_initial_soc_z_at_stop=beta[2],
                     auroc_minus_soc_gain=sep_auc)
    else:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
        zst = beta / se
        logit = dict(status="converged", coef_ocpp_soc_last_z=beta[1], ci_lo=beta[1] - 1.96 * se[1], ci_hi=beta[1] + 1.96 * se[1],
                     p=float(2 * norm.sf(abs(zst[1]))), coef_true_initial_soc_z=beta[2],
                     p_true_initial=float(2 * norm.sf(abs(zst[2]))),
                     auroc_minus_soc_gain=sep_auc)
    log(f"[3] logistic y~z(ocpp_soc_last)+z(true_initial_soc): {logit}")

    # format leak check
    fmt = []
    for grp, g in (("normal", normal), ("attack", sv)):
        v = g.ocpp_soc_last.to_numpy(float)
        fmt.append(dict(group=grp, n=len(v), frac_non_integer=float(np.mean(np.abs(v - np.round(v)) > 1e-9)),
                        min=v.min(), max=v.max(), n_below_normal_min=int(np.sum(v < normal.ocpp_soc_last.min())),
                        n_above_normal_max=int(np.sum(v > normal.ocpp_soc_last.max()))))
    keysets, nsoc, rawpat = {}, {}, {}
    lab = dict(zip(df.session_id, df.label))
    for bn, bd in BATCH_DIRS.items():
        for seq, sid, mlog, olog in find_sessions(bd):
            if lab.get(sid) not in (0, 2):
                continue
            grp = "normal" if lab[sid] == 0 else "attack"
            txt = open(olog, errors="ignore").read()
            cnt = 0
            for bl in re.findall(r'ChargePoint>CentralSystem TransactionEvent \n(\[.*?\n\])\n', txt, re.S):
                for mv in json.loads(bl)[3].get("meterValue", []):
                    for svv in mv.get("sampledValue", []):
                        if svv.get("measurand") == "SoC":
                            cnt += 1
                            key = json.dumps({k: (vv if k != "value" else type(vv).__name__) for k, vv in svv.items()}, sort_keys=True)
                            keysets.setdefault(grp, {}).setdefault(key, 0)
                            keysets[grp][key] += 1
                for obj in re.finditer(r'\{(?:[^{}]|\{[^{}]*\})*\}', bl):
                    t = obj.group(0)
                    if '"measurand": "SoC"' in t:
                        mv_ = re.search(r'"value": ([0-9.eE+-]+)', t)
                        if mv_:
                            rawpat.setdefault(grp, set()).add(re.sub(r"\d+", "N", mv_.group(1)))
            nsoc.setdefault(grp, []).append(cnt)
    for f in fmt:
        f["soc_samples_per_session"] = str(dict(pd.Series(nsoc[f["group"]]).value_counts()))
        f["sampledValue_field_sets"] = json.dumps(keysets[f["group"]])
        f["raw_value_text_patterns"] = " ".join(sorted(rawpat.get(f["group"], [])))
    pd.DataFrame(fmt).to_csv(os.path.join(OUT, "format_leak_check.csv"), index=False)
    for f in fmt:
        log(f"[3] format {f}")

    pd.DataFrame([dict(strat_weighted_rule_auroc=strat_auc, strat_ci_lo=np.percentile(bs, 2.5), strat_ci_hi=np.percentile(bs, 97.5),
                       **logit)]).to_csv(os.path.join(OUT, "bias_adjusted_summary.csv"), index=False)

    # ------------------------------------------------------------ [4] verdict
    mp = res[(res.basis == "matched") & (res.level == "pooled")].iloc[0]
    rule_inc = mp.rule_ci_lo <= 0.5 <= mp.rule_ci_hi
    rf_inc = mp["S-OCPP_RandomForest_oof_ci_lo"] <= 0.5 <= mp["S-OCPP_RandomForest_oof_ci_hi"]
    bound_ok = mp.bayes_ci_lo < 0.70
    shrink = mp.rule_ci_lo > 0.5 or mp["S-OCPP_RandomForest_oof_ci_lo"] > 0.5
    if shrink:
        verdict = "delete sentence / narrow scope"
        first = None
        for off in OFFSETS:
            r = res[(res.basis == "matched") & (res.level == f"offset{int(off)}")].iloc[0]
            if r.rule_ci_lo > 0.5 or r["S-OCPP_RandomForest_oof_ci_lo"] > 0.5:
                first = off
                break
        detail = f"first offset with CI lower > 0.5 (matched): {first}"
    elif rule_inc and rf_inc and bound_ok:
        verdict = "not a sample problem - keep"
        detail = "-"
    else:
        verdict = "inconclusive"
        detail = f"power: attack sessions needed (pooled, 1:2) = {mp.power_n_attack_needed_at_bound}"
    v = dict(verdict=verdict, rule_auroc=mp.rule_auroc_low_is_attack, rule_ci=f"[{mp.rule_ci_lo:.3f},{mp.rule_ci_hi:.3f}]", rule_ci_includes_05=rule_inc,
             rf_ocpp_oof=mp["S-OCPP_RandomForest_oof_auroc"],
             rf_ci=f"[{mp['S-OCPP_RandomForest_oof_ci_lo']:.3f},{mp['S-OCPP_RandomForest_oof_ci_hi']:.3f}]", rf_ci_includes_05=rf_inc,
             matched_bound=mp.bayes_bound, bound_ci=f"[{mp.bayes_ci_lo:.3f},{mp.bayes_ci_hi:.3f}]", bound_ci_lo_below_070=bound_ok,
             detail=detail)
    pd.DataFrame([v]).to_csv(os.path.join(OUT, "verdict.csv"), index=False)
    log(f"[4] VERDICT: {v}")
    log("done")


if __name__ == "__main__":
    main()
