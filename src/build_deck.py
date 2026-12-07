import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") + "/"
BLUE, NAVY, MID, SOFT, PALE, GRID = "#1f5fd1", "#0b2a6f", "#7fa6ec", "#c9dafa", "#edf3ff", "#dfe7f6"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.edgecolor": GRID,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.facecolor": "white", "figure.facecolor": "white", "font.size": 15})
W, H = 13.333, 7.5

# ------------------------------------------------ data
df = pd.read_csv(ROOT + "data/transacoes_historico_2025.csv", parse_dates=["datahora_transacao"])
df["fraud"] = df.flag_fraude.astype(int); df["hour"] = df.datahora_transacao.dt.hour; df["month"] = df.datahora_transacao.dt.month
base = df.fraud.mean()
num = json.load(open(ROOT + "artifacts/final_numbers.json")); T_HIGH, T_LOW, PER_DAY = num["T_HIGH"], 1 / 3, num["per_day"]
z = np.load(ROOT + "artifacts/block_a_predictions.npz", allow_pickle=True); yte, pt = z["yte"], z["HistGB__test"]
legit = (yte == 0).sum(); FRAUD_DAY = yte.sum() * PER_DAY
jan = pd.read_csv(ROOT + "data/transacoes_jan2026_classificado.csv", usecols=["risk_zone", "fraud_probability", "predicted_fraud"])
jdays = 31
def cut(k): m = pt >= 1 / (1 + k); tp = yte[m].sum(); return tp * PER_DAY, (m.sum() - tp) * PER_DAY, (m.sum() - tp) / legit * 100
Z = {"block": pt >= T_HIGH, "check": (pt >= T_LOW) & (pt < T_HIGH), "approve": pt < T_LOW}
zs = {k: dict(n=m.sum() * PER_DAY, fr=yte[m].sum() * PER_DAY, lg=(m.sum() - yte[m].sum()) * PER_DAY, share=yte[m].mean()) for k, m in Z.items()}

# ------------------------------------------------ helpers
pdf = PdfPages(ROOT + "reports/fraud_case_presentation.pdf"); N = [0]
def slide(title):
    N[0] += 1
    fig = plt.figure(figsize=(W, H)); fig.patch.set_facecolor("white")
    if title:
        fig.text(.06, .895, title, fontsize=34, color=BLUE, va="center", ha="left")
        fig.add_artist(Line2D([.06, .94], [.838, .838], color=BLUE, lw=2.2, transform=fig.transFigure))
        fig.text(.94, .04, str(N[0]), fontsize=13, color=MID, ha="right", va="center")
        fig.text(.06, .04, "Fraud detection case", fontsize=13, color=MID, ha="left", va="center")
    return fig
def say(fig, text, y=.115, size=22, bold=False):
    fig.text(.06, y, text, fontsize=size, color=NAVY, va="center", ha="left", fontweight="bold" if bold else None)
def ax_(fig, l, b, w, h): return fig.add_axes([l, b, w, h])
def clean(ax, grid="y"):
    ax.tick_params(labelsize=14, length=0); ax.grid(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=.8); ax.set_axisbelow(True)
def save(fig): pdf.savefig(fig); plt.close(fig)
def box(fig, x, y, w, h, fc, ec=None):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.012", fc=fc, ec=ec or fc, lw=1.5, transform=fig.transFigure))

# ------------------------------------------------ 1 title
fig = slide(None)
fig.add_artist(Rectangle((.06, .50), .005, .20, fc=BLUE, ec="none", transform=fig.transFigure))
fig.text(.08, .64, "Fraud detection", fontsize=54, color=BLUE, va="center")
fig.text(.08, .55, "Results and recommendation", fontsize=30, color=NAVY, va="center")
fig.text(.08, .34, "Artefact - Data science case  ·  scoring of January 2026", fontsize=18, color=MID, va="center")
fig.text(.08, .26, "Hemilyn Stephanye", fontsize=24, color=NAVY, va="center")
save(fig)

# ------------------------------------------------ 2 challenge
fig = slide("The challenge")
for i, (big, small) in enumerate([(f"{len(df):,}", "transactions in 2025\nto learn from"), (f"{base:.1%}", "of them are fraud"), (f"{len(jan):,}", "transactions in January 2026\nto classify")]):
    x = .06 + i * .305; box(fig, x, .40, .27, .30, PALE)
    fig.text(x + .135, .60, big, fontsize=46, color=BLUE, ha="center", va="center"); fig.text(x + .135, .47, small, fontsize=18, color=NAVY, ha="center", va="center", linespacing=1.3)
say(fig, "Goal: catch fraud early without blocking good customers.", y=.24, size=24)
say(fig, "Constraints: data volume, response time, false alarms.", y=.16, size=18)
save(fig)

# ------------------------------------------------ 3 profile
fig = slide("Fraud has a clear profile")
a = ax_(fig, .08, .27, .40, .46); h = df.groupby("hour").fraud.mean() * 100
a.bar(h.index, h.values, color=[BLUE if v >= 10 else SOFT for v in h.values], width=.78); clean(a)
a.axhline(base * 100, color=NAVY, lw=1.2, ls="--"); a.text(-.4, base * 100 + 1.3, f"average {base:.1%}", fontsize=13, color=NAVY)
a.set_xticks(range(0, 24, 4)); a.set_xlabel("hour of day", fontsize=15); a.set_ylabel("fraud rate (%)", fontsize=15)
a.set_title("By hour", fontsize=19, color=NAVY, loc="left"); a.text(22.5, h.loc[22] + 1, "22h–23h\n≈ 30%", ha="center", fontsize=13, color=BLUE)
sig = [("New device", df.is_new_device.astype(bool)), ("Night", df.turno == "noite"), ("Fuel station", df.tipo_estabelecimento == "Fuel"), ("Mobile", df.device_type == "mobile")]
S = [(n, df[m].fraud.mean() * 100, df[m].fraud.mean() / df[~m].fraud.mean()) for n, m in sig]
b = ax_(fig, .60, .27, .30, .46); yy = np.arange(len(S))[::-1]
b.barh(yy, [s[1] for s in S], color=BLUE, height=.55); clean(b, "x")
for y_, s in zip(yy, S): b.text(s[1] + .3, y_, f"{s[1]:.1f}%  ({s[2]:.1f}×)", va="center", fontsize=14, color=NAVY)
b.axvline(base * 100, color=NAVY, lw=1.2, ls="--"); b.set_yticks(yy); b.set_yticklabels([s[0] for s in S], fontsize=16); b.set_xlim(0, 19); b.set_xlabel("fraud rate when present (%)", fontsize=15)
b.set_title("By signal  (× = vs when absent)", fontsize=19, color=NAVY, loc="left")
say(fig, "Fraud concentrates at night, on new devices and at fuel stations.")
save(fig)

# ------------------------------------------------ 4 december
fig = slide("December is different")
a = ax_(fig, .08, .27, .40, .46); m = df.groupby("month").fraud.mean() * 100
a.bar(m.index, m.values, color=[BLUE if i == 12 else SOFT for i in m.index], width=.75); clean(a); a.set_xticks(range(1, 13))
a.set_xlabel("month of 2025", fontsize=15); a.set_ylabel("fraud rate (%)", fontsize=15); a.set_title("Fraud rate by month", fontsize=19, color=NAVY, loc="left")
a.text(12, m.loc[12] + .15, f"{m.loc[12]:.1f}%", ha="center", fontsize=14, color=BLUE)
dec = df.month == 12; ec = df.tipo_estabelecimento == "E-commerce"; r0, r1 = df[ec & ~dec].fraud.mean() * 100, df[ec & dec].fraud.mean() * 100
fig.text(.62, .66, "E-commerce", fontsize=19, color=NAVY, ha="left"); fig.text(.62, .58, "fraud rate", fontsize=15, color=MID, ha="left")
fig.text(.62, .44, f"{r0:.1f}%", fontsize=50, color=MID, ha="left", va="center"); fig.add_artist(FancyArrowPatch((.745, .44), (.80, .44), arrowstyle="-|>", mutation_scale=28, color=NAVY, lw=2.5, transform=fig.transFigure))
fig.text(.82, .44, f"{r1:.1f}%", fontsize=50, color=BLUE, ha="left", va="center"); fig.text(.62, .30, "Jan–Nov", fontsize=15, color=MID, ha="left"); fig.text(.82, .30, "December", fontsize=15, color=BLUE, ha="left")
say(fig, "Probably seasonal (holidays, bonuses), but one year of data cannot confirm it.", size=20)
save(fig)

# ------------------------------------------------ 5 judging
fig = slide("How we judged the models")
for i, (t, p, d, fc, tc) in enumerate([("Train", "60%", "the model learns", SOFT, NAVY), ("Validation", "20%", "we choose between models", MID, "white"), ("Test", "20%", "opened once, at the end", BLUE, "white")]):
    x = .06 + i * .305; box(fig, x, .47, .27, .24, fc)
    fig.text(x + .135, .64, t, fontsize=30, color=tc, ha="center", va="center"); fig.text(x + .135, .575, p, fontsize=22, color=tc, ha="center", va="center"); fig.text(x + .135, .51, d, fontsize=17, color=tc, ha="center", va="center")
    if i < 2: fig.add_artist(FancyArrowPatch((x + .275, .59), (x + .30, .59), arrowstyle="-|>", mutation_scale=22, color=NAVY, lw=2, transform=fig.transFigure))
fig.text(.06, .33, "Score: PR-AUC", fontsize=26, color=BLUE, ha="left"); fig.text(.06, .26, "how well the model ranks real frauds above good transactions", fontsize=20, color=NAVY, ha="left")
fig.text(.06, .19, "random guessing = 0.04      perfect = 1.00", fontsize=20, color=NAVY, ha="left")
save(fig)

# ------------------------------------------------ 6 experiments
fig = slide("Combining columns is what matters")
tp_ = num["test_pr_auc"]; names = ["LR · all columns", "LR · 6 signals", "MLP (16 units)", "Decision tree", "Random forest", "HistGB"]
labels = ["Logistic regression, all columns", "Logistic regression, 6 signals", "Neural net (MLP)", "Decision tree", "Random forest", "HistGB"]
a = ax_(fig, .30, .27, .42, .47); yy = np.arange(6)[::-1]
a.barh(yy, [tp_[n] for n in names], color=[SOFT, SOFT, MID, MID, MID, BLUE], height=.6); clean(a, "x")
for y_, n in zip(yy, names): a.text(tp_[n] + .012, y_, f"{tp_[n]:.2f}", va="center", fontsize=15, color=NAVY)
a.axvline(yte.mean(), color=NAVY, lw=1.2, ls="--"); a.set_yticks(yy); a.set_yticklabels(labels, fontsize=15); a.set_xlim(0, .85); a.set_xlabel("test PR-AUC  (dashed line: random guessing, 0.04)", fontsize=14)
for y0, y1, t in [(5, 4, "straight-line models"), (3, 3, "can combine columns"), (2, 0, "tree models")]:
    fig.text(.76, .27 + .47 * ((y0 + y1) / 2 + .5) / 6, t, fontsize=15, color=BLUE, va="center", ha="left")
say(fig, "Winner: HistGB, the simplest of the models that tie at the top.")
save(fig)

# ------------------------------------------------ 7a why 33%
fig = slide("Flag anything with a 1-in-3 chance of fraud")
fig.text(.06, .765, "We propose that a missed fraud costs about twice a false alarm  (false alarm = 1, missed fraud = 2).", fontsize=18, color=NAVY, ha="left", va="center")
fig.text(.06, .705, "Take 100 transactions that all have the same chance of fraud. Is it cheaper to flag all 100 or approve all 100?", fontsize=18, color=MID, ha="left", va="center")
xs = [.08, .29, .50, .74]
for x, t in zip(xs, ["chance of fraud", "flag all 100\n(cost = false alarms)", "approve all 100\n(cost = 2 × missed frauds)", "cheaper"]):
    fig.text(x, .60, t, fontsize=16, color=MID, ha="left", va="center", linespacing=1.3)
fig.add_artist(Line2D([.06, .94], [.545, .545], color=GRID, lw=1.5, transform=fig.transFigure))
for j, pc in enumerate([10, 20, 33, 50]):
    y = .465 - j * .085; flag, appr = 100 - pc, 2 * pc; hit = pc == 33
    if hit: box(fig, .06, y - .042, .88, .084, PALE)
    verdict = "equal: the flip" if hit else ("flag" if flag < appr else "approve")
    for x, t in zip(xs, [f"{pc}%", f"{flag}", f"2 × {pc} = {appr}", verdict]):
        fig.text(x, y, t, fontsize=21, color=BLUE if hit else NAVY, ha="left", va="center", fontweight="bold" if hit else None)
say(fig, "Below 33% approving is cheaper, above it flagging is. If a missed fraud cost 5×, the cutoff would drop to 17%.", y=.11, size=19)
save(fig)

# ------------------------------------------------ 7 one cutoff
fig = slide("One cutoff is a dial")
a = ax_(fig, .08, .27, .55, .46); fpr, tpr, _ = roc_curve(yte, pt)
a.plot(fpr * legit * PER_DAY, tpr * FRAUD_DAY, color=NAVY, lw=2.5); clean(a, "both")
pts = {k: cut(k) for k in (1, 2, 5)}
for k, (c, b_, _) in pts.items():
    a.scatter([b_], [c], s=130, color=BLUE, zorder=3, edgecolor="white", linewidth=2); a.text(b_ + 2.5, c - 3.5, f"{k}:1", fontsize=16, color=BLUE)
a.axhline(FRAUD_DAY, color=MID, lw=1.2, ls="--"); a.text(98, FRAUD_DAY + 1.2, f"all {FRAUD_DAY:.0f} frauds", ha="right", fontsize=13, color=MID)
a.set_xlim(0, 100); a.set_ylim(0, 63); a.set_xlabel("good customers blocked per day", fontsize=15); a.set_ylabel("frauds caught per day", fontsize=15)
fig.text(.68, .67, "cost of a missed fraud\nvs a false alarm", fontsize=15, color=MID, va="center", linespacing=1.3)
for i, k in enumerate((1, 2, 5)):
    c, b_, pc = pts[k]; y = .56 - i * .14; fig.text(.68, y, f"{k}:1", fontsize=26, color=BLUE, va="center")
    fig.text(.77, y + .02, f"{c:.0f} frauds caught", fontsize=17, color=NAVY, va="center"); fig.text(.77, y - .025, f"{b_:.0f} good customers blocked", fontsize=17, color=NAVY, va="center")
say(fig, "At 2:1: about 7 in 10 frauds caught, under 2% of good customers blocked.", size=21)
save(fig)

# ------------------------------------------------ 7b zone edges
fig = slide("Two proposals set where the zones start and end")
for x, head, prop, res, fc, tc in [(.06, "Zones start: approve below", "We propose a missed fraud costs\nabout 2 × a false alarm", f"Flagging is cheaper from {T_LOW:.0%}", SOFT, NAVY),
                                   (.52, "Zones end: block above", "We propose at least 8 in 10 blocked\ntransactions are real fraud", f"This holds from {T_HIGH:.0%}", BLUE, "white")]:
    box(fig, x, .36, .42, .38, fc)
    fig.text(x + .02, .68, head, fontsize=22, color=tc, ha="left", va="center"); fig.text(x + .02, .54, prop, fontsize=19, color=tc, ha="left", va="center", linespacing=1.3)
    fig.text(x + .02, .43, res, fontsize=26, color=tc, ha="left", va="center", fontweight="bold")
say(fig, f"In between ({T_LOW:.0%} to {T_HIGH:.0%}): worth acting on, not sure enough to block, so we ask for a safety check.", y=.24, size=19)
fig.text(.06, .15, "Both proposals can be changed by the business; the amber workload moves with them.", fontsize=16, color=MID, ha="left", va="center")
save(fig)

# ------------------------------------------------ 8 three zones
fig = slide("Recommendation: three zones")
cols = [("Block", f"above {T_HIGH:.0%}", BLUE, "white", zs["block"], f"{zs['block']['share'] * 10:.0f} in 10 are fraud"),
        ("Safety check", f"{T_LOW:.0%} to {T_HIGH:.0%}", MID, "white", zs["check"], "about half are fraud"),
        ("Approve", f"below {T_LOW:.0%}", SOFT, NAVY, zs["approve"], f"{(1 - zs['approve']['share']) * 100:.0f}% are legitimate")]
for i, (t, rng, fc, tc, d, note) in enumerate(cols):
    x = .06 + i * .305; box(fig, x, .30, .27, .44, fc)
    fig.text(x + .135, .685, t, fontsize=30, color=tc, ha="center", va="center"); fig.text(x + .135, .625, f"probability {rng}", fontsize=15, color=tc, ha="center", va="center")
    fig.text(x + .135, .52, f"{d['n']:,.0f}", fontsize=44, color=tc, ha="center", va="center"); fig.text(x + .135, .455, "transactions per day", fontsize=15, color=tc, ha="center", va="center")
    fig.text(x + .135, .37, note, fontsize=19, color=tc, ha="center", va="center")
say(fig, f"Only {zs['block']['lg']:.1f} good customers a day are blocked; the uncertain ones are asked to confirm.", y=.20, size=20)
fig.text(.06, .13, "Assumes a confirmation step (SMS or app) exists.", fontsize=16, color=MID, ha="left", va="center")
save(fig)

# ------------------------------------------------ 9 january
fig = slide("January 2026 result")
vc = jan.risk_zone.value_counts()
fig.text(.06, .72, f"{len(jan):,} transactions classified", fontsize=28, color=BLUE, ha="left", va="center")
hdr = ["", "block", "safety check", "approve"]; xs = [.06, .36, .55, .74]
for x, t in zip(xs, hdr): fig.text(x, .60, t, fontsize=18, color=MID, ha="left")
fig.add_artist(Line2D([.06, .94], [.575, .575], color=GRID, lw=1.5, transform=fig.transFigure))
rows = [("January (per day)", [vc["red"] / jdays, vc["amber"] / jdays, vc["green"] / jdays]), ("Expected from 2025 (per day)", [zs["block"]["n"], zs["check"]["n"], zs["approve"]["n"]])]
for j, (lab, vals) in enumerate(rows):
    y = .50 - j * .10; fig.text(xs[0], y, lab, fontsize=18, color=NAVY, ha="left", va="center")
    for x, v in zip(xs[1:], vals): fig.text(x, y, f"{v:,.0f}", fontsize=24, color=BLUE if j == 0 else NAVY, ha="left", va="center")
fig.text(.06, .30, f"Average predicted fraud probability:  {jan.fraud_probability.mean():.1%}  (2025 actual: {base:.1%})", fontsize=19, color=NAVY, ha="left", va="center")
say(fig, "January looks like a normal month: no sign of a shift.", y=.18, size=22)
save(fig)

# ------------------------------------------------ 10 assumptions & next
fig = slide("Assumptions and next steps")
fig.text(.06, .72, "To confirm with the business", fontsize=26, color=BLUE, ha="left", va="center")
for i, t in enumerate(["A safety check exists for the middle zone\n(about 45 checks a day)", "A missed fraud costs ≈ 2 × a false alarm\n(our proposal)", "At least 8 in 10 blocked are real fraud\n(our proposal)", "January behaves like a normal month"]):
    fig.text(.07, .61 - i * .10, "•  " + t, fontsize=18, color=NAVY, ha="left", va="center", linespacing=1.25)
fig.text(.54, .72, "Next steps", fontsize=26, color=BLUE, ha="left", va="center")
for i, t in enumerate(["Use the real cost of fraud vs a false alarm", "Size the middle zone by daily check capacity", "Track the zone mix each month; retrain on drift"]):
    fig.text(.55, .61 - i * .13, "•  " + t, fontsize=19, color=NAVY, ha="left", va="center")
fig.add_artist(Line2D([.50, .50], [.28, .76], color=GRID, lw=1.5, transform=fig.transFigure))
say(fig, "Thank you", y=.13, size=26)
save(fig)

pdf.close(); print("slides:", N[0])
