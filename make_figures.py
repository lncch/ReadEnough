#!/usr/bin/env python3
"""Paper figures for SETTLE, computed offline from recorded trajectories (no GPU).

Policies, scoring, tuning and token accounting are IMPORTED FROM analyze.py, so every
figure is guaranteed to agree with the tables. (An earlier version re-implemented them
and silently drifted: Fig 4 printed 16.7/0.0/16.7 where the table said 20.8/4.2/8.3.)

  python make_figures.py belief  --traj results/traj_lbv2_14b.jsonl
  python make_figures.py scatter --traj results/traj_sniah_14b.jsonl
  python make_figures.py anytime --traj results/traj_oolong_32b.jsonl
  python make_figures.py degrade --traj results/traj_sniah_q25.jsonl:Qwen2.5-7B \
                                        results/traj_sniah_14b.jsonl:Qwen3-14B \
                                        results/traj_sniah_32b.jsonl:Qwen3-32B
"""
import argparse, math, os, random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze as az
from common import is_dev, jsd, prior_corrected, read_jsonl

OUT = "figures"
LET = ["A", "B", "C", "D"]
C = {"measured": "#1b6ca8", "conf": "#5dade2", "asked": "#c0392b",
     "fixed": "#7f8c8d", "random": "#95a5a6", "full": "#2c3e50"}


def setup(cfg_path="config.yaml"):
    cfg = az.load_config(cfg_path)
    az.STABILITY_W = int(cfg["stopping"].get("stability_window", 3))
    az.ACCUMULATOR_CFG = {**az.ACCUMULATOR_DEFAULTS, **(cfg.get("accumulator") or {})}
    az.ONLINE_STOP_CFG = cfg.get("online_stop")
    return cfg


def load(path):
    return [t for t in read_jsonl(path) if t.get("steps")]


def split(trajs):
    dev = [t for t in trajs if is_dev(t["id"])]
    test = [t for t in trajs if not is_dev(t["id"])] or trajs
    return dev or trajs, test


def posts(tr, correct=True):
    base = tr.get("baseline_posterior") or tr.get("null_posterior")
    return [prior_corrected(s["posterior"], base) if correct else s["posterior"]
            for s in tr["steps"]]


def first_evidence_chunk(tr):
    st = tr.get("evidence_char_starts") or []
    return (min(st) // int(tr.get("chunk_chars") or 24000) + 1) if st else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}/{name}.pdf/.png")


# ---------------------------------------------------------------- Fig 1
def fig_belief(a):
    cfg = setup()
    trajs = [t for t in load(a.traj) if t["task_shape"] == "mcq" and len(t["steps"]) >= 6]
    if not trajs:
        raise SystemExit("need MCQ trajectories with >= 6 chunks (LongBench-v2 file)")
    dev, _ = split(trajs)
    th, ep = az.tune_measured(dev, cfg)

    def quality(tr):
        """Prefer: ends correct, argmax flips at least once, and the belief actually
        settles (late divergences small). A max-flips pick looks like chaos, not
        convergence, and misrepresents the mechanism."""
        ps = posts(tr)
        arg = [max(p, key=p.get) for p in ps]
        flips = sum(arg[i] != arg[i - 1] for i in range(1, len(arg)))
        d = [jsd(ps[i - 1], ps[i]) for i in range(1, len(ps))]
        tail = sum(d[-3:]) / max(len(d[-3:]), 1)
        ans, _ = az.step_answer(tr, len(tr["steps"]))
        ok = az.score_answer(tr, ans) > 0.5
        return (ok, 1 <= flips <= 3, -tail, len(tr["steps"]))

    pick = (next((t for t in trajs if t["id"] == a.qid), None) if a.qid
            else max(trajs, key=quality))
    ps, st = posts(pick), pick["steps"]
    xs = list(range(1, len(st) + 1))
    stop = az.stop_measured(pick, theta=th, eps=ep)
    gold = pick.get("answer")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True,
                                   gridspec_kw={"height_ratios": [2.1, 1]})
    for L in LET:
        is_gold = (L == gold)
        ax1.plot(xs, [p.get(L, 0) for p in ps], marker="o", ms=3.6,
                 lw=2.4 if is_gold else 1.4, alpha=1.0 if is_gold else 0.55,
                 color=C["measured"] if is_gold else None,
                 label=f"{L} (gold)" if is_gold else L, zorder=3 if is_gold else 2)
    ax1.axvline(stop, color=C["measured"], ls="--", lw=1.6, zorder=1)
    ax1.text(stop - 0.12, 1.02, "SETTLE stops", color=C["measured"], fontsize=9,
             ha="right", va="bottom")
    ax1.set_ylabel("answer probability")
    ax1.set_ylim(-0.03, 1.06)
    ax1.legend(fontsize=8, ncol=4, frameon=False, loc="upper left",
               bbox_to_anchor=(0.0, -0.02))
    ax1.set_title("The answer distribution while reading, and where it settles", fontsize=11)

    d = [jsd(ps[i - 1], ps[i]) for i in range(1, len(ps))]
    # JSD is exactly 0 once the belief locks; a log axis drops those points and the line
    # appears to plunge off the plot. Clamp to a visible floor and mark them hollow.
    pos = [x for x in d if x > 0]
    floor = max(min(pos, default=1e-4) * 0.3, 1e-6)
    dv = [max(x, floor) for x in d]
    ax2.plot(xs[1:], dv, lw=1.8, color="#8e44ad", zorder=2)
    zero = [(x, floor) for x, v in zip(xs[1:], d) if v <= 0]
    ax2.scatter([x for x, _ in zero], [y for _, y in zero], s=26, facecolors="white",
                edgecolors="#8e44ad", linewidths=1.4, zorder=3)
    ax2.scatter([x for x, v in zip(xs[1:], d) if v > 0], pos, s=22, marker="s",
                color="#8e44ad", zorder=3)
    if zero:
        ax2.text(zero[0][0] + 0.15, floor * 1.6, "belief stops moving", fontsize=8,
                 color="#8e44ad", va="bottom")
    ax2.axhline(ep, color="#8e44ad", ls=":", lw=1.3)
    ax2.text(xs[-1], ep * 1.25, f"$\\varepsilon$ = {ep}", fontsize=8.5,
             color="#8e44ad", ha="right", va="bottom")
    ax2.axvline(stop, color=C["measured"], ls="--", lw=1.6)
    ax2.set_ylabel("belief change\n(JSD, bits)")
    ax2.set_xlabel("chunks read")
    ax2.set_yscale("log")
    ax2.set_ylim(floor * 0.6, max(max(d), ep) * 3)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig1_belief_trajectory")
    print(f"question={pick['id']} gold={gold} chunks={len(st)} stop={stop} "
          f"theta={th} eps={ep}")


# ---------------------------------------------------------------- Fig 2
def fig_scatter(a):
    cfg = setup()
    trajs = [t for t in load(a.traj) if t.get("evidence_char_starts")]
    if not trajs:
        raise SystemExit("no evidence_char_starts (run add_oracle_labels.py first)")
    dev, rows = split(trajs)
    th, ep = az.tune_measured(dev, cfg)
    rng = random.Random(0)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color="#95a5a6", lw=1.4, zorder=1)
    ax.fill_between([0, 1], [0, 0], [0, 1], color="#e74c3c", alpha=0.06, zorder=0)
    ax.text(0.68, 0.20, "stopped BEFORE\nthe evidence", color="#c0392b", fontsize=9,
            ha="center")
    ax.text(0.26, 0.90, "read past\nthe evidence", color="#7f8c8d", fontsize=9, ha="center")

    for name, fn, col, mk, sz in [
            ("SETTLE (measured)", lambda t: az.stop_measured(t, theta=th, eps=ep),
             C["measured"], "o", 40),
            ("verbalized gate (asked)", lambda t: az.stop_verbalized(t, 80),
             C["asked"], "^", 34),
            ("random stop", lambda t: az.stop_random(t, rng), C["random"], "x", 28)]:
        x, y = [], []
        for tr in rows:
            e, n = first_evidence_chunk(tr), len(tr["steps"])
            if not e:
                continue
            x.append(e / n + rng.uniform(-0.012, 0.012))
            y.append(fn(tr) / n)
        ax.scatter(x, y, s=sz, c=col, marker=mk, alpha=0.75, label=name,
                   edgecolors="none", zorder=3)
    ax.set_xlabel("oracle: where the evidence first appears (fraction of document)")
    ax.set_ylabel("where the policy stopped (fraction of document)")
    ax.set_title("Does it stop once the evidence has been read?", fontsize=11)
    ax.set_xlim(0, 1.03); ax.set_ylim(0, 1.06)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig2_oracle_scatter")


# ---------------------------------------------------------------- Fig 3
def fig_anytime(a):
    cfg = setup()
    trajs = load(a.traj)
    dev, test = split(trajs)
    th, ep = az.tune_measured(dev, cfg)
    rng = random.Random(0)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs, ys = [], []
    for i in range(1, 21):
        r = az.evaluate(test, az.stop_fixed, uses=(), frac=i / 20)
        xs.append(r["tokens"]); ys.append(r["score"])
    ax.plot(xs, ys, color=C["fixed"], lw=1.8, marker=".", ms=5,
            label="fixed fraction (no signal)", zorder=2)

    pts = [("SETTLE (measured)", az.stop_measured, ("probe",),
            dict(theta=th, eps=ep), C["measured"], "o", 90),
           ("verbalized (asked)", az.stop_verbalized, ("verb",), dict(v=80),
            C["asked"], "^", 80),
           ("random stop", az.stop_random, (), dict(rng=rng), C["random"], "x", 70),
           ("full reading", az.stop_full, (), {}, C["full"], "*", 160)]
    res = {}
    for name, fn, uses, kw, col, mk, sz in pts:
        r = az.evaluate(test, fn, uses=uses, **kw)
        res[name] = r
        ax.scatter([r["tokens"]], [r["score"]], s=sz, c=col, marker=mk, zorder=4,
                   edgecolors="white", linewidths=0.9, label=name)
        print(f"{name:22s} score={r['score']:.3f} tokens={r['tokens']:,.0f}")

    # Honest y-range: these accuracies differ by ~1 point. Auto-scaling turns that into a
    # cliff and misreads as a large effect. Anchor at 0 and shade +/-1 SE around full
    # reading, so "equal accuracy, far fewer tokens" is what the reader sees.
    full = res["full reading"]
    se = (full["score"] * (1 - full["score"]) / max(len(test), 1)) ** 0.5
    ax.axhspan(full["score"] - se, full["score"] + se, color=C["full"], alpha=0.10, zorder=0)
    ax.text(ax.get_xlim()[1], full["score"] + se, " full reading $\\pm$1 SE", fontsize=8,
            color=C["full"], va="bottom", ha="right")
    top = max(r["score"] for r in res.values())
    ax.set_ylim(0, max(top * 1.35, full["score"] + 4 * se))
    m = res["SETTLE (measured)"]
    ax.annotate("", xy=(m["tokens"], top * 1.12), xytext=(full["tokens"], top * 1.12),
                arrowprops=dict(arrowstyle="<->", color=C["measured"], lw=1.4))
    ax.text((m["tokens"] + full["tokens"]) / 2, top * 1.15,
            f"{full['tokens'] / max(m['tokens'], 1):.1f}$\\times$ fewer tokens",
            color=C["measured"], fontsize=9, ha="center")
    ax.set_xlabel("tokens processed per question (each policy charged for its own calls)")
    ax.set_ylabel("accuracy")
    ax.set_title("Same accuracy, far fewer tokens: knowing when to stop", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig3_anytime")


# ---------------------------------------------------------------- Fig 4
def fig_degrade(a):
    cfg = setup()
    labels, meas, askd = [], [], []
    for spec in a.traj:
        path, _, label = spec.partition(":")
        trajs = [t for t in load(path) if t.get("evidence_char_starts")]
        if not trajs:
            print(f"skip {path}: no evidence labels"); continue
        dev, rows = split(trajs)
        th, ep = az.tune_measured(dev, cfg)

        def prem(fn):
            n = e = 0
            for tr in rows:
                ev = first_evidence_chunk(tr)
                if not ev:
                    continue
                n += 1
                e += fn(tr) < ev
            return 100 * e / max(n, 1)

        labels.append(label or os.path.basename(path))
        m = prem(lambda tr: az.stop_measured(tr, theta=th, eps=ep))
        k = prem(lambda tr: az.stop_verbalized(tr, 80))
        meas.append(m); askd.append(k)
        print(f"{labels[-1]:14s} measured={m:5.1f}%  asked={k:5.1f}%  (theta={th}, eps={ep})")

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(x, askd, marker="^", ms=9, lw=2.4, color=C["asked"],
            label="verbalized gate (asked)")
    ax.plot(x, meas, marker="o", ms=9, lw=2.4, color=C["measured"],
            label="SETTLE (measured)")
    ax.fill_between(x, meas, askd, color=C["asked"], alpha=0.07)
    for xi, (m, k) in enumerate(zip(meas, askd)):
        ax.annotate(f"{m:.1f}%", (xi, m), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9, color=C["measured"])
        ax.annotate(f"{k:.1f}%", (xi, k), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color=C["asked"])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("stops before the evidence (%)      lower is better")
    # NOT a capability story: the asked gate is worst on the STRONGEST model here, so
    # "weak models cannot self-assess" is not what the data says. The defensible claim is
    # consistency: measured stays in a narrow band, asked is erratic across models.
    ax.set_title("Measured stopping is consistent across models; asked is not", fontsize=11)
    ax.axhspan(min(meas), max(meas), color=C["measured"], alpha=0.07, zorder=0)
    ax.text(len(labels) - 1, max(meas) + 1.0,
            f"measured band: {min(meas):.1f}-{max(meas):.1f}%", fontsize=8.5,
            color=C["measured"], ha="right", va="bottom")
    ax.set_ylim(-4, max(askd + meas) * 1.3 + 4)
    ax.legend(fontsize=9, frameon=False, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig4_degradation")


# ---------------------------------------------------------------- Fig 5
def fig_buckets(a):
    """Accuracy vs document length: direct / ReadEnough / full reading.

    The mechanism behind the direct baseline's collapse is truncation, so it is shown
    rather than asserted: a bucket is marked "did not fit" when direct's mean token
    count falls materially below the full-reading cost of the same documents, and the
    fraction it actually saw is printed under the point.
    """
    cfg = setup()
    trajs = load(a.traj)
    dev, test = split(trajs)
    th, ep = az.tune_measured(dev, cfg)

    direct = {}
    if a.direct:
        ids = {t["id"] for t in test}
        direct = {r["id"]: r for r in read_jsonl(a.direct) if r["id"] in ids}

    groups = {}
    for tr in test:
        if tr.get("bucket") is not None:
            groups.setdefault(int(tr["bucket"]), []).append(tr)
    if not groups:
        raise SystemExit("trajectories carry no `bucket` field (S-NIAH/RULER only)")

    xs, labels, ns = [], [], []
    re_y, re_t, full_y, full_t, dir_y, dir_t = [], [], [], [], [], []
    print(f"{'context':>9} {'n':>4} {'direct':>7} {'d.tok':>8} "
          f"{'ReadEnough':>11} {'RE tok':>8} {'full':>7} {'full tok':>9}")
    for i, (b, rows) in enumerate(sorted(groups.items())):
        r_re = az.evaluate(rows, az.stop_measured, uses=("probe",), theta=th, eps=ep)
        r_fu = az.evaluate(rows, az.stop_full, uses=())
        ds = [direct[t["id"]] for t in rows if t["id"] in direct]
        d_s = (sum(az.score_answer(d, d["pred_corrected"]) for d in ds) / len(ds)
               if ds else float("nan"))
        d_t = sum(d["tokens"] for d in ds) / len(ds) if ds else float("nan")
        xs.append(i)
        labels.append(f"{b // 1024}K")
        ns.append(len(rows))
        re_y.append(r_re["score"]); re_t.append(r_re["tokens"])
        full_y.append(r_fu["score"]); full_t.append(r_fu["tokens"])
        dir_y.append(d_s); dir_t.append(d_t)
        print(f"{b:>9} {len(rows):>4} {d_s:>7.3f} {d_t:>8,.0f} "
              f"{r_re['score']:>11.3f} {r_re['tokens']:>8,.0f} "
              f"{r_fu['score']:>7.3f} {r_fu['tokens']:>9,.0f}")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    # shade the region where the document stopped fitting in one call
    seen = [d / f if f and not math.isnan(d) else 1.0 for d, f in zip(dir_t, full_t)]
    trunc = [i for i, s in enumerate(seen) if s < 0.95]
    if trunc:
        ax.axvspan(trunc[0] - 0.5, xs[-1] + 0.4, color="#e67e22", alpha=0.06, zorder=0)
        ax.text(trunc[0] - 0.42, 0.045, "document no longer fits in one call",
                fontsize=8.5, color="#b9770e", va="bottom")

    ax.plot(xs, full_y, marker="s", ms=8, lw=2.2, color=C["full"],
            label="full reading (upper bound)", zorder=3)
    ax.plot(xs, re_y, marker="o", ms=9, lw=2.8, color=C["measured"],
            label="ReadEnough (ours)", zorder=4)
    ax.plot(xs, dir_y, marker="v", ms=9, lw=2.4, color="#e67e22",
            label="direct (single call)", zorder=3)

    for i, (d, s) in enumerate(zip(dir_y, seen)):
        if not math.isnan(d):
            ax.annotate(f"{d:.2f}", (i, d), textcoords="offset points", xytext=(0, -17),
                        ha="center", fontsize=9, color="#b9770e")
            if s < 0.95:
                ax.annotate(f"saw {100 * s:.0f}%", (i, d), textcoords="offset points",
                            xytext=(0, -30), ha="center", fontsize=7.5, color="#b9770e")
    for i, r in enumerate(re_y):
        ax.annotate(f"{r:.2f}", (i, r), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, color=C["measured"])

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, ns)], fontsize=9.5)
    ax.set_xlabel("document length")
    ax.set_ylabel("accuracy")
    ax.set_title("Beyond the context window, only chunked reading survives", fontsize=11)
    ax.set_xlim(-0.5, xs[-1] + 0.4)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig5_context_length")
    print(f"\ntheta={th} eps={ep}; ReadEnough vs full tokens: " +
          ", ".join(f"{l} {100 * r / f:.0f}%" for l, r, f in zip(labels, re_t, full_t) if f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("belief", "scatter", "anytime"):
        p = sub.add_parser(cmd); p.add_argument("--traj", required=True)
        p.add_argument("--config", default="config.yaml")
        if cmd == "belief":
            p.add_argument("--qid", default=None)
    p = sub.add_parser("degrade")
    p.add_argument("--traj", nargs="+", required=True, help="path[:label], weakest first")
    p.add_argument("--config", default="config.yaml")
    p = sub.add_parser("buckets")
    p.add_argument("--traj", required=True)
    p.add_argument("--direct", default=None, help="run_direct.py output for the same ids")
    p.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    {"belief": fig_belief, "scatter": fig_scatter, "anytime": fig_anytime,
     "degrade": fig_degrade, "buckets": fig_buckets}[a.cmd](a)
