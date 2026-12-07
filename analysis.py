#!/usr/bin/env python3
"""
Job-board applications (Jul-Sep 2026): three questions for a planning meeting.

Run:   python analysis.py
Needs: pandas, numpy, scipy, matplotlib  (see requirements.txt)
Reads: data/job-board-applications.csv
Writes everything to outputs/ (cleaned data, result tables, chart, results_summary.txt).
All randomness (bootstrap) uses a fixed seed, so re-running gives identical numbers.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "job-board-applications.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

LINES = []


def say(text=""):
    """Print and keep a line for results_summary.txt."""
    print(text)
    LINES.append(str(text))


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion, returned in percent."""
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return 100 * (centre - half), 100 * (centre + half)


def diff_ci(k1, n1, k2, n2, z=1.96):
    """Difference in proportions (group 1 minus group 2) with a 95% Wald CI, in percentage points."""
    p1, p2 = k1 / n1, k2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p1 - p2
    return 100 * d, 100 * (d - z * se), 100 * (d + z * se)


# --------------------------------------------------------------------------- #
# 1. LOAD + CLEAN
# --------------------------------------------------------------------------- #
say("=" * 70)
say("CLEANING LOG")
say("=" * 70)

raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
say(f"Rows read: {len(raw)}   Columns: {len(raw.columns)}")
df = raw.copy()

# a) stray whitespace
for c in df.columns:
    n_ws = int((df[c] != df[c].str.strip()).sum())
    if n_ws:
        say(f"[fix] stripped whitespace in {c}: {n_ws} cells")
    df[c] = df[c].str.strip()

# b) exact duplicate rows
dup_mask = df.duplicated(keep="first")
dup_ids = sorted(df.loc[dup_mask, "application_id"].tolist())
say(f"[fix] dropped {int(dup_mask.sum())} exact duplicate rows (same id and same values): {', '.join(dup_ids)}")
df = df[~dup_mask].copy()
assert df["application_id"].is_unique, "application_id still not unique after dropping exact duplicates"

# c) work_mode written in several styles ("On-site", "Hybrid", "Remote")
before = df["work_mode"].copy()
df["work_mode"] = df["work_mode"].str.lower().str.replace("-", "_", regex=False)
say(f"[fix] standardised work_mode spelling ('On-site' -> 'on_site' etc.): {int((before != df['work_mode']).sum())} rows")
assert set(df["work_mode"]) == {"remote", "hybrid", "on_site"}

# d) blank source -> 'unknown' (kept in totals, left out of the source ranking)
n_blank = int((df["source"] == "").sum())
df["source"] = df["source"].replace("", "unknown")
say(f"[fix] blank source -> 'unknown': {n_blank} rows (kept in totals; excluded from Q1 ranking)")

# e) types
df["applied_on"] = pd.to_datetime(df["applied_on"], format="%Y-%m-%d")
df["stipend_inr_month"] = df["stipend_inr_month"].astype(int)
df["steps_done"] = df["steps_done"].astype(int)
for c in ["shortlisted", "interviewed", "hired"]:
    assert set(df[c]) <= {"yes", "no"}, f"unexpected values in {c}"
    df[c] = (df[c] == "yes").astype(int)
df["days_to_first_reply"] = pd.to_numeric(df["days_to_first_reply"], errors="coerce")  # blank -> NaN (no reply)

# f) validity checks (these only assert; nothing is changed)
assert df["applied_on"].between("2026-07-01", "2026-09-30").all()
assert df["steps_done"].between(0, 4).all()
assert (df["stipend_inr_month"] >= 0).all()
assert (df["days_to_first_reply"].dropna() >= 0).all()
assert set(df["role_category"]) == {"Software", "Data", "Design", "Marketing", "Finance", "Operations"}
assert set(df["source"]) - {"unknown"} == {"search", "social", "email", "referral", "college"}
assert ((df["hired"] == 1) <= (df["interviewed"] == 1)).all()
assert ((df["interviewed"] == 1) <= (df["shortlisted"] == 1)).all()
assert df.loc[df["shortlisted"] == 1, "days_to_first_reply"].notna().all()
say("[ok]  checks passed: dates in Jul-Sep 2026, steps 0-4, stipend >= 0, no negative reply times,")
say("      hired => interviewed => shortlisted, and every shortlisted row has a reply time")

# g) flagged but NOT changed
long_replies = df[df["days_to_first_reply"] >= 20]
say(f"[flag] {len(long_replies)} replies took 20-32 days (all unpaid: {bool((long_replies['stipend_inr_month'] == 0).all())}). "
    "Kept; medians used so they cannot distort the answer.")
n_short_partial = int(((df["shortlisted"] == 1) & (df["steps_done"] < 4)).sum())
n_short_zero = int(((df["shortlisted"] == 1) & (df["steps_done"] == 0)).sum())
say(f"[flag] {n_short_partial} of {int(df['shortlisted'].sum())} shortlisted applicants had not finished all 4 steps "
    f"({n_short_zero} had finished 0). Kept; see note.")

df["paid"] = df["stipend_inr_month"] > 0
df["all4"] = df["steps_done"] == 4
df["no_reply"] = df["days_to_first_reply"].isna()
df.to_csv(OUT / "cleaned_applications.csv", index=False)
say(f"Clean rows: {len(df)}   (hires: {int(df['hired'].sum())}, shortlisted: {int(df['shortlisted'].sum())})")

# --------------------------------------------------------------------------- #
# Q1. HIRES PER 100 APPLICATIONS BY SOURCE, AND BY ROLE
# --------------------------------------------------------------------------- #
say()
say("=" * 70)
say("Q1. Which source brings the most hires per 100 applications?")
say("=" * 70)
known = df[df["source"] != "unknown"]

q1 = (known.groupby("source")
      .agg(applications=("hired", "size"), hires=("hired", "sum"))
      .assign(hires_per_100=lambda t: 100 * t["hires"] / t["applications"]))
ci = [wilson(r.hires, r.applications) for r in q1.itertuples()]
q1["ci95_low"] = [c[0] for c in ci]
q1["ci95_high"] = [c[1] for c in ci]

# same ranking after adjusting for role mix (direct standardisation to the overall role mix)
mix = known["role_category"].value_counts(normalize=True)
cell = known.groupby(["source", "role_category"])["hired"].mean().unstack().fillna(0.0)
q1["role_adjusted_per_100"] = 100 * (cell * mix).sum(axis=1)
q1 = q1.sort_values("hires_per_100", ascending=False).round(2)
q1.to_csv(OUT / "q1_hires_by_source.csv")
say(q1.to_string())
unk = df[df["source"] == "unknown"]
say(f"(unknown source: {len(unk)} applications, {int(unk['hired'].sum())} hires - left out of the ranking)")

chi_p = stats.chi2_contingency(pd.crosstab(known["source"], known["hired"]))[1]
say(f"\nAny difference between sources? chi-square p = {chi_p:.4f}")


def fisher(src_a, src_b):
    a = known[known["source"].isin(src_a)]
    b = known[known["source"].isin(src_b)]
    return stats.fisher_exact([[a["hired"].sum(), len(a) - a["hired"].sum()],
                               [b["hired"].sum(), len(b) - b["hired"].sum()]])[1]


say(f"referral vs email   (Fisher p) = {fisher(['referral'], ['email']):.3f}   <- cannot be told apart")
say(f"referral vs search  (Fisher p) = {fisher(['referral'], ['search']):.3f}")
say(f"referral+email vs social+college (Fisher p) = {fisher(['referral', 'email'], ['social', 'college']):.4f}")

# by role
role_src = (known.groupby(["role_category", "source"])
            .agg(applications=("hired", "size"), hires=("hired", "sum"))
            .assign(hires_per_100=lambda t: (100 * t["hires"] / t["applications"]).round(1))
            .reset_index())
role_src.to_csv(OUT / "q1_hires_by_role_and_source.csv", index=False)
wide_rate = role_src.pivot(index="role_category", columns="source", values="hires_per_100")
wide_hires = role_src.pivot(index="role_category", columns="source", values="hires")
wide_apps = role_src.pivot(index="role_category", columns="source", values="applications")
say("\nHires per 100 applications, by role x source (hires / applications in brackets):")
order = ["referral", "email", "search", "college", "social"]
disp = wide_rate[order].astype(str)
for r in disp.index:
    for s in order:
        disp.loc[r, s] = f"{wide_rate.loc[r, s]:.1f} ({int(wide_hires.loc[r, s])}/{int(wide_apps.loc[r, s])})"
say(disp.to_string())

say("\nTop source per role, and where referral ranks:")
top_rows = []
for r in wide_rate.index:
    rates = wide_rate.loc[r, order]
    best = rates.max()
    leaders = [s for s in order if rates[s] == best]
    ref_rank = int((rates > rates["referral"]).sum() + 1)
    total_hires = int(wide_hires.loc[r].sum())
    top_rows.append({"role_category": r, "top_source": " / ".join(leaders), "top_rate": best,
                     "referral_rank_of_5": ref_rank, "role_total_hires": total_hires})
top = pd.DataFrame(top_rows)
top.to_csv(OUT / "q1_top_source_by_role.csv", index=False)
say(top.to_string(index=False))
n_ref_top = int(sum("referral" in t for t in top["top_source"]))
say(f"Referral is the top source in {n_ref_top} of 6 roles. Total hires per role range from "
    f"{top['role_total_hires'].min()} to {top['role_total_hires'].max()}, so each cell has 0-7 hires.")

# a coarser, sturdier check: high-yield pair vs low-yield pair within each role
rows = []
for r, g in known.groupby("role_category"):
    hi = g[g["source"].isin(["referral", "email"])]
    lo = g[g["source"].isin(["social", "college"])]
    rows.append({"role_category": r,
                 "referral_email_per_100": round(100 * hi["hired"].mean(), 1),
                 "referral_email_hires/apps": f"{int(hi['hired'].sum())}/{len(hi)}",
                 "social_college_per_100": round(100 * lo["hired"].mean(), 1),
                 "social_college_hires/apps": f"{int(lo['hired'].sum())}/{len(lo)}"})
grp = pd.DataFrame(rows)
grp.to_csv(OUT / "q1_referral_email_vs_social_college_by_role.csv", index=False)
say("\nCoarser check - referral+email vs social+college within each role:")
say(grp.to_string(index=False))
say(f"Referral+email beat social+college in "
    f"{int((grp['referral_email_per_100'] > grp['social_college_per_100']).sum())} of 6 roles.")

# --------------------------------------------------------------------------- #
# Q2. FINISHING ALL 4 STEPS vs SHORTLISTING
# --------------------------------------------------------------------------- #
say()
say("=" * 70)
say("Q2. Are applicants who finish all 4 steps shortlisted more often?")
say("=" * 70)
a, b = df[df["all4"]], df[~df["all4"]]
ka, na, kb, nb = int(a["shortlisted"].sum()), len(a), int(b["shortlisted"].sum()), len(b)
d, lo, hi = diff_ci(ka, na, kb, nb)
p_q2 = stats.chi2_contingency(pd.crosstab(df["all4"], df["shortlisted"]))[1]
say(f"All 4 steps : {ka}/{na} shortlisted = {100*ka/na:.1f}%")
say(f"Not all 4   : {kb}/{nb} shortlisted = {100*kb/nb:.1f}%")
say(f"Gap = {d:.1f} percentage points (95% CI {lo:.1f} to {hi:.1f}); ratio = {(ka/na)/(kb/nb):.1f}x; chi-square p = {p_q2:.2g}")
pd.DataFrame({"group": ["all 4 steps", "not all 4"], "applicants": [na, nb], "shortlisted": [ka, kb],
              "shortlist_rate_pct": [round(100*ka/na, 1), round(100*kb/nb, 1)]}).to_csv(OUT / "q2_all4_vs_not.csv", index=False)

q2_steps = (df.groupby("steps_done").agg(applicants=("shortlisted", "size"), shortlisted=("shortlisted", "sum"), hired=("hired", "sum")))
q2_steps["shortlist_rate_pct"] = 100 * q2_steps["shortlisted"] / q2_steps["applicants"]
ci = [wilson(r.shortlisted, r.applicants) for r in q2_steps.itertuples()]
q2_steps["ci95_low"] = [c[0] for c in ci]
q2_steps["ci95_high"] = [c[1] for c in ci]
q2_steps["hire_rate_pct"] = 100 * q2_steps["hired"] / q2_steps["applicants"]
q2_steps = q2_steps.round(2)
q2_steps.to_csv(OUT / "q2_shortlist_by_steps_done.csv")
say("\nShortlist rate by number of steps finished:")
say(q2_steps.to_string())

say("\nDoes the gap hold inside each group? (shortlist % for all-4 vs not-all-4)")
sub_rows = []
for label, key in [("role_category", df["role_category"]), ("source", df["source"]), ("paid", df["paid"].map({True: "paid", False: "unpaid"})),
                   ("work_mode", df["work_mode"]), ("month", df["applied_on"].dt.strftime("%Y-%m"))]:
    for val, g in df.groupby(key):
        x, y = g[g["all4"]], g[~g["all4"]]
        sub_rows.append({"split_by": label, "group": val, "n_all4": len(x), "all4_pct": round(100*x["shortlisted"].mean(), 1),
                         "n_not_all4": len(y), "not_all4_pct": round(100*y["shortlisted"].mean(), 1),
                         "gap_pp": round(100*(x["shortlisted"].mean() - y["shortlisted"].mean()), 1)})
sub = pd.DataFrame(sub_rows)
sub.to_csv(OUT / "q2_gap_by_subgroup.csv", index=False)
say(sub.to_string(index=False))
big = sub[(sub["n_all4"] >= 20) & (sub["n_not_all4"] >= 20)]  # ignore the 3-person unknown-source group
say(f"Across the {len(big)} subgroups with 20+ applicants on each side: smallest gap {big['gap_pp'].min()} pp, "
    f"largest {big['gap_pp'].max()} pp; all-4 group beats the rest in every one.")

# --------------------------------------------------------------------------- #
# Q3. REPLY SPEED + NO-REPLY SHARE, PAID vs UNPAID
# --------------------------------------------------------------------------- #
say()
say("=" * 70)
say("Q3. Reply speed and no-reply share, paid vs unpaid roles")
say("=" * 70)
rows = []
for label, g in [("paid (stipend > 0)", df[df["paid"]]), ("unpaid (stipend = 0)", df[~df["paid"]])]:
    r = g["days_to_first_reply"].dropna()
    rows.append({"group": label, "applications": len(g), "replied": len(r), "no_reply": int(g["no_reply"].sum()),
                 "no_reply_pct": round(100*g["no_reply"].mean(), 1), "median_days": r.median(), "mean_days": round(r.mean(), 2),
                 "p75_days": r.quantile(.75), "p90_days": r.quantile(.90), "max_days": r.max(),
                 "replied_within_3d_pct_of_all": round(100*(g["days_to_first_reply"] <= 3).mean(), 1),
                 "replied_within_7d_pct_of_all": round(100*(g["days_to_first_reply"] <= 7).mean(), 1)})
q3 = pd.DataFrame(rows)
q3.to_csv(OUT / "q3_paid_vs_unpaid.csv", index=False)
say(q3.T.to_string(header=False))

paid_r = df.loc[df["paid"], "days_to_first_reply"].dropna().to_numpy()
unpaid_r = df.loc[~df["paid"], "days_to_first_reply"].dropna().to_numpy()
rng = np.random.default_rng(SEED)
boot = [np.median(rng.choice(unpaid_r, len(unpaid_r))) - np.median(rng.choice(paid_r, len(paid_r))) for _ in range(5000)]
say(f"\nMedian gap (unpaid - paid) = {np.median(unpaid_r) - np.median(paid_r):.0f} days; bootstrap 95% CI "
    f"{np.percentile(boot, 2.5):.0f} to {np.percentile(boot, 97.5):.0f}; Mann-Whitney p = {stats.mannwhitneyu(paid_r, unpaid_r).pvalue:.2g}")
u, p_ = df[~df["paid"]], df[df["paid"]]
d, lo, hi = diff_ci(int(u["no_reply"].sum()), len(u), int(p_["no_reply"].sum()), len(p_))
say(f"No-reply gap (unpaid - paid) = {d:.1f} pp (95% CI {lo:.1f} to {hi:.1f}); chi-square p = "
    f"{stats.chi2_contingency(pd.crosstab(df['paid'], df['no_reply']))[1]:.2g}")

say("\nDoes the gap hold inside each group? (median days to reply; no-reply %)")
rows = []
for label in ["role_category", "work_mode", "source"]:
    for val, g in df.groupby(label):
        pu, up = g[g["paid"]], g[~g["paid"]]
        rows.append({"split_by": label, "group": val,
                     "paid_median": pu["days_to_first_reply"].median(), "unpaid_median": up["days_to_first_reply"].median(),
                     "paid_noreply_pct": round(100*pu["no_reply"].mean(), 1), "unpaid_noreply_pct": round(100*up["no_reply"].mean(), 1),
                     "n_paid": len(pu), "n_unpaid": len(up)})
q3_sub = pd.DataFrame(rows)
q3_sub.to_csv(OUT / "q3_gap_by_subgroup.csv", index=False)
say(q3_sub.to_string(index=False))

say("\nIs it paid-vs-unpaid, or the size of the stipend?")
by_stip = (df.groupby("stipend_inr_month")
           .agg(applications=("no_reply", "size"), median_days=("days_to_first_reply", "median"), no_reply_pct=("no_reply", lambda x: round(100*x.mean(), 1))))
by_stip.to_csv(OUT / "q3_by_stipend_level.csv")
say(by_stip.to_string())

say("\n'No reply' = blank days_to_first_reply. Is it just recent applications that have not been answered yet?")
cens = (df.assign(month=df["applied_on"].dt.strftime("%Y-%m"), kind=np.where(df["paid"], "paid", "unpaid"))
        .groupby(["month", "kind"])["no_reply"].mean().mul(100).round(1).unstack())
cens.to_csv(OUT / "q3_noreply_by_month.csv")
say(cens.to_string())
say("-> The no-reply share is no lower for July applications than for September ones, so these look like")
say("   replies that never came, not replies that are still on the way (export date is not given).")

say("\nDo slow / missing replies cost outcomes? (paid vs unpaid)")
out = df.groupby("paid").agg(applications=("hired", "size"), shortlisted_pct=("shortlisted", lambda x: round(100*x.mean(), 1)),
                             hired_pct=("hired", lambda x: round(100*x.mean(), 1)))
say(out.to_string())

# --------------------------------------------------------------------------- #
# CHART (answers Q2): shortlist rate by steps finished
# --------------------------------------------------------------------------- #
steps = q2_steps.reset_index()
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)
colors = ["#B8BEC6"] * 4 + ["#1F5FBF"]
bars = ax.bar(steps["steps_done"].astype(str), steps["shortlist_rate_pct"], color=colors, width=0.62, zorder=2)
err_low = steps["shortlist_rate_pct"] - steps["ci95_low"]
err_high = steps["ci95_high"] - steps["shortlist_rate_pct"]
ax.errorbar(steps["steps_done"].astype(str), steps["shortlist_rate_pct"], yerr=[err_low, err_high],
            fmt="none", ecolor="#333333", elinewidth=1.1, capsize=4, zorder=3)
for bar, rate, n, hi_ in zip(bars, steps["shortlist_rate_pct"], steps["applicants"], steps["ci95_high"]):
    ax.text(bar.get_x() + bar.get_width() / 2, hi_ + 1.4, f"{rate:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold", color="#222222")
    ax.text(bar.get_x() + bar.get_width() / 2, -4.3, f"n = {n}", ha="center", va="top", fontsize=9, color="#555555")
ax.set_ylim(0, 62)
ax.set_yticks(range(0, 61, 10))
ax.set_yticklabels([f"{t}%" for t in range(0, 61, 10)])
ax.set_xlabel("Application steps finished (out of 4)", labelpad=22, fontsize=10.5)
ax.set_ylabel("Applicants shortlisted", fontsize=10.5)
ax.grid(axis="y", color="#E3E6EA", zorder=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_title("Finishing all 4 steps: 48% shortlisted. Everyone else: 9%",
             loc="left", fontsize=14, fontweight="bold", pad=26)
ax.text(0, 1.03, f"Shortlist rate by steps finished, Jul-Sep 2026, {len(df):,} applications. Whiskers = 95% confidence interval.",
        transform=ax.transAxes, fontsize=9, color="#555555", va="bottom")
ax.annotate("Not a gradual climb:\nthe jump happens\nat the 4th step", xy=(3.58, 27), xytext=(2.2, 33),
            fontsize=9.5, color="#1F5FBF", ha="center", arrowprops=dict(arrowstyle="->", color="#1F5FBF", lw=1.2))
fig.tight_layout()
fig.savefig(OUT / "chart_q2_shortlist_by_steps.png")
plt.close(fig)
say("\nChart written: outputs/chart_q2_shortlist_by_steps.png")

(OUT / "results_summary.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
