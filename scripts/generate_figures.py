import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def read_csv_map(path: Path, key_cols: tuple[str, ...]) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = tuple(row[c] for c in key_cols) if len(key_cols) > 1 else row[key_cols[0]]
            out[k] = row
    return out


def make_fig1():
    r3 = read_csv_map(
        REPO / "experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv",
        ("cell_line", "label"),
    )
    r4 = read_csv_map(
        REPO / "experiments/tahoe_drug_screen/results/round4_colo205_summary.csv",
        ("cell_line", "label"),
    )
    data = {**r3, **r4}

    lines = [("A549", "A549\n(NSCLC)"), ("LoVo", "LoVo\n(KRAS-mut Colon)"), ("COLO205", "COLO 205\n(BRAF-mut Colon)")]
    conds = [
        ("IFNG_alone", "IFN-γ alone", "#94a3b8"),
        ("Binimetinib_0.5uM", "Binimetinib 0.5 µM", "#60a5fa"),
        ("Afatinib_0.5uM", "Afatinib 0.5 µM", "#34d399"),
        ("Combo_Binimetinib+IFNG", "Binimetinib + IFN-γ", "#1d4ed8"),
        ("Combo_Afatinib+IFNG", "Afatinib + IFN-γ", "#047857"),
    ]

    x = np.arange(len(lines))
    w = 0.15
    fig, ax = plt.subplots(figsize=(9.5, 4.6))

    for i, (lbl, nice, color) in enumerate(conds):
        vals = [float(data[(cl, lbl)]["immune_score"]) for cl, _ in lines]
        flags = [data[(cl, lbl)]["stress_flagged"] == "True" for cl, _ in lines]
        bars = ax.bar(x + (i - 2) * w, vals, width=w, label=nice, color=color, edgecolor="white", linewidth=0.6)
        for b, v, fl in zip(bars, vals, flags):
            if fl:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.012,
                    "*",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold",
                    color="#b91c1c",
                )

    ax.axhline(0, color="#334155", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([title for _, title in lines], fontweight="bold")
    ax.set_ylabel("Composite MHC-I Immune Score (LFC)")
    ax.set_title("Legacy R3/R4 Archive (Includes GPNMB; Superseded by Fig 9)", fontweight="bold", pad=12)
    ax.set_ylim(0, 0.54)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.5)
    ax.text(
        0.99, 0.96, "* PPP1R15A > 0.20 (ER-stress flag)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#b91c1c"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_cross_tumor_synergy.png")
    plt.close(fig)


def make_fig2():
    r3 = read_csv_map(
        REPO / "experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv",
        ("cell_line", "label"),
    )
    r4 = read_csv_map(
        REPO / "experiments/tahoe_drug_screen/results/round4_colo205_summary.csv",
        ("cell_line", "label"),
    )
    r5 = read_csv_map(
        REPO / "experiments/tahoe_drug_screen/results/round5_lowdose_summary.csv",
        ("cell_line", "label"),
    )

    pts = [
        ("A549", "Binimetinib 0.1 µM + IFN-γ", r5[("A549", "Combo_Binimetinib_0.1uM+IFNG")], "#1d4ed8", "o"),
        ("A549", "Binimetinib 0.25 µM + IFN-γ", r5[("A549", "Combo_Binimetinib_0.25uM+IFNG")], "#1d4ed8", "s"),
        ("A549", "Binimetinib 0.5 µM + IFN-γ", r3[("A549", "Combo_Binimetinib+IFNG")], "#1d4ed8", "^"),
        ("A549", "Afatinib 0.5 µM + IFN-γ", r3[("A549", "Combo_Afatinib+IFNG")], "#047857", "^"),
        ("COLO 205", "Binimetinib 0.1 µM + IFN-γ", r5[("COLO205", "Combo_Binimetinib_0.1uM+IFNG")], "#ea580c", "o"),
        ("COLO 205", "Binimetinib 0.25 µM + IFN-γ", r5[("COLO205", "Combo_Binimetinib_0.25uM+IFNG")], "#ea580c", "s"),
        ("COLO 205", "Binimetinib 0.5 µM + IFN-γ", r4[("COLO205", "Combo_Binimetinib+IFNG")], "#ea580c", "^"),
        ("COLO 205", "Afatinib 0.1 µM + IFN-γ", r5[("COLO205", "Combo_Afatinib_0.1uM+IFNG")], "#7c3aed", "o"),
        ("COLO 205", "Afatinib 0.25 µM + IFN-γ", r5[("COLO205", "Combo_Afatinib_0.25uM+IFNG")], "#7c3aed", "s"),
        ("COLO 205", "Afatinib 0.5 µM + IFN-γ", r4[("COLO205", "Combo_Afatinib+IFNG")], "#7c3aed", "^"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.axvspan(0.10, 0.20, color="#dcfce7", alpha=0.45, label="Clean window (PPP1R15A < 0.20)")
    ax.axvline(0.20, color="#b91c1c", linestyle="--", linewidth=1.2, label="ER-stress threshold (0.20)")

    offsets = {
        "A549: Binimetinib 0.1 µM + IFN-γ": (8, 4),
        "A549: Binimetinib 0.25 µM + IFN-γ": (-120, -15),
        "A549: Binimetinib 0.5 µM + IFN-γ": (8, 2),
        "A549: Afatinib 0.5 µM + IFN-γ": (-110, 8),
        "COLO 205: Binimetinib 0.1 µM + IFN-γ": (-138, 6),
        "COLO 205: Binimetinib 0.25 µM + IFN-γ": (8, -2),
        "COLO 205: Binimetinib 0.5 µM + IFN-γ": (8, -4),
        "COLO 205: Afatinib 0.1 µM + IFN-γ": (-72, 10),
        "COLO 205: Afatinib 0.25 µM + IFN-γ": (-135, 8),
        "COLO 205: Afatinib 0.5 µM + IFN-γ": (-155, -6),
    }

    for line, name, row, col, marker in pts:
        x_v = float(row["PPP1R15A_mean"])
        y_v = float(row["B2M_mean"])
        ax.scatter(x_v, y_v, s=85, color=col, marker=marker, edgecolor="white", linewidth=0.8, zorder=4)
        tag = f"{line}: {name}"
        dx, dy = offsets.get(tag, (6, 4))
        ax.annotate(tag, (x_v, y_v), xytext=(dx, dy), textcoords="offset points", fontsize=8, color="#1e293b")

    ax.set_xlabel("PPP1R15A ER-Stress Mean LFC")
    ax.set_ylabel("B2M (MHC-I) Mean LFC")
    ax.set_title("Dose-Titration Trade-Off: A549 (PB20) & COLO 205 (Legacy Single-Cell)", fontweight="bold", pad=12)
    ax.set_xlim(0.11, 0.345)
    ax.set_ylim(0.04, 0.26)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dose_stress_tradeoff.png")
    plt.close(fig)


def make_fig3():
    k2 = read_csv_map(
        REPO / "experiments/k562_crispr_screen/round2_epigenetic_mapk/results/k562_round2_summary.csv",
        ("label", "gene"),
    )
    k3 = read_csv_map(
        REPO / "experiments/k562_crispr_screen/round3_synergy_controls/results/k562_round3_summary.csv",
        ("label", "gene"),
    )
    k4 = read_csv_map(
        REPO / "experiments/k562_crispr_screen/round4_stat1_epistasis/results/k562_round4_summary.csv",
        ("label", "gene"),
    )

    items = [
        ("STAT1 KD\n(neg ctrl)", k3[("STAT1_KD", "WARS1")], "#94a3b8"),
        ("MYC KD\n(neg ctrl)", k3[("MYC_KD", "WARS1")], "#94a3b8"),
        ("EGFR KD", k2[("EGFR_KD", "WARS1")], "#60a5fa"),
        ("MAP2K1 KD", k2[("MAP2K1_KD", "WARS1")], "#60a5fa"),
        ("PTPN2+EGFR+STAT1\nTKD", k4[("PTPN2_EGFR_STAT1_TKD", "WARS1")], "#f59e0b"),
        ("PTPN2+STAT1\nDKD", k4[("PTPN2_STAT1_DKD", "WARS1")], "#f59e0b"),
        ("PTPN2 KD", k4[("PTPN2_KD", "WARS1")], "#2563eb"),
        ("PTPN2+EGFR\nDKD (EGFR-null!)", k4[("PTPN2_EGFR_DKD", "WARS1")], "#047857"),
    ]

    labels = [it[0] for it in items]
    means = [float(it[1]["mean_lfc"]) for it in items]
    sds = [float(it[1]["std_lfc"]) for it in items]
    pcts = [float(it[1]["pct_pos_gt_0.05"]) for it in items]
    colors = [it[2] for it in items]

    y = np.arange(len(items))
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    bars = ax.barh(y, means, xerr=sds, color=colors, height=0.62, capsize=3, error_kw={"ecolor": "#475569", "lw": 1.0})
    ax.axvline(0.05, color="#b91c1c", linestyle="--", linewidth=1.0, label="LFC = 0.05 reference")

    for b, m, s, p in zip(bars, means, sds, pcts):
        ax.text(m + s + 0.008, b.get_y() + b.get_height() / 2, f"{m:.4f} ({p:.0f}% > 0.05)", va="center", fontsize=8.4, color="#1e293b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlabel("WARS1 Mean LFC ± SD (512 tok, 99.5% trunc; confounded w/ ATF4/ISR)")
    ax.set_title("K562 CRISPR WARS1 (512 tok; EGFR-Null Prompt-Prior Caveat)", fontweight="bold", pad=12)
    ax.set_xlim(0, 0.39)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_k562_stat1_epistasis.png")
    plt.close(fig)


def make_fig4():
    csv_path = REPO / "experiments/tumor_tcell_interaction/results/two_way_coevolution_summary.csv"
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    arms = [
        ("A549_Binimetinib_0.25uM", "A549 + Binimetinib 0.25 µM", "#1d4ed8", "o"),
        ("A549_Afatinib_0.5uM", "A549 + Afatinib 0.5 µM", "#047857", "s"),
        ("COLO205_Afatinib_0.25uM", "COLO 205 + Afatinib 0.25 µM", "#7c3aed", "D"),
        ("A549_Untreated", "A549 Untreated", "#64748b", "^"),
        ("A549_Panobinostat_0.5uM", "A549 + Panobinostat 0.5 µM (neg)", "#dc2626", "v"),
    ]

    by_key = {(r["arm"], int(r["turn"])): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # Left panel: Tumor Immune Score across Turns 0 -> 1 -> 2 -> 3
    turns = [0, 1, 2, 3]
    for key, label, col, mk in arms:
        ys = [0.0] + [float(by_key[(key, t)]["tumor_immune_score_mean"]) for t in (1, 2, 3)]
        ax1.plot(turns, ys, marker=mk, linewidth=2.1, markersize=6.5, color=col, label=label)

    ax1.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax1.set_xticks(turns)
    ax1.set_xticklabels(["T0\n(Base)", "Turn 1", "Turn 2", "Turn 3"])
    ax1.set_ylabel("Cumulative Tumor MHC-I Immune Score (LFC)")
    ax1.set_title("A. Tumor Immune Visibility Trajectory", fontweight="bold", pad=10)
    ax1.set_ylim(-0.06, 0.35)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.0)

    # Right panel: Turn-3 Feedback Balance (% Positive Reinforcement vs % Escape Signaling)
    arm_labels = [
        "A549\nBini 0.25µM",
        "A549\nAfat 0.5µM",
        "COLO 205\nAfat 0.25µM",
        "A549\nUntreated",
        "A549\nPano 0.5µM",
    ]
    reinf = [float(by_key[(k, 3)]["tcell_reinforced_pct"]) for k, _, _, _ in arms]
    esc = [float(by_key[(k, 3)]["tumor_escape_signal_pct"]) for k, _, _, _ in arms]

    x = np.arange(len(arms))
    w = 0.35
    b1 = ax2.bar(x - w / 2, reinf, width=w, color="#059669", label="Pro-Immune Feedback (IL2 + IFN-γ)")
    b2 = ax2.bar(x + w / 2, esc, width=w, color="#dc2626", label="Immune Escape Signal (TGFB1 + IL10)")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, fontsize=8.5)
    ax2.set_ylabel("% of Replicate Slots (Turn 3, 6 Pairs × 2 Seeds)")
    ax2.set_title("B. Legacy Track 3 v1 Toy-Loop Rule Triggers (Turn 3)", fontweight="bold", pad=10)
    ax2.set_ylim(0, 112)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.suptitle("Legacy Track 3 v1 Archive (Pre-Audit Drifted Toy Loop; Superseded by v2/v4)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_two_way_coevolution.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    import json

    v2_csv = REPO / "experiments/tumor_tcell_interaction/results/two_way_coevolution_v2_summary.csv"
    with open(v2_csv, encoding="utf-8") as f:
        v2_rows = list(csv.DictReader(f))
    by_key = {(r["arm"], int(r["turn"])): r for r in v2_rows}

    bm_path = REPO / "experiments/tahoe_drug_screen/validation/tahoe_cross_tumor_benchmark.json"
    bm = json.loads(bm_path.read_text(encoding="utf-8"))["cell_lines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9))

    # Panel A: Track 3 v2 Drift-Free 4096-token Effector/Exhaustion Ratio & Turn-3 Tumor Score (A549 arms + COLO205)
    arms_a = [
        ("A549_Binimetinib_0.25uM", "A549\nBini 0.25µM", "#1d4ed8"),
        ("A549_Afatinib_0.5uM", "A549\nAfat 0.5µM", "#047857"),
        ("A549_Untreated", "A549\nUntreated", "#64748b"),
        ("A549_Panobinostat_0.5uM", "A549\nPano 0.5µM", "#dc2626"),
        ("COLO205_Binimetinib_0.25uM", "COLO 205\nBini 0.25µM", "#7c3aed"),
    ]
    x = np.arange(len(arms_a))
    ratios = [float(by_key[(k, 3)]["tcell_eff_exh_ratio_mean"]) for k, _, _ in arms_a]
    engs = [float(by_key[(k, 3)]["tcell_engaged_pct"]) for k, _, _ in arms_a]
    cols = [c for _, _, c in arms_a]

    bars = ax1.bar(x, ratios, width=0.55, color=cols, edgecolor="white")
    for b, r_val, eng in zip(bars, ratios, engs):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            r_val + 0.35,
            f"{r_val:.1f}x\n({eng:.0f}% eng)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1e293b",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms_a], fontsize=8.5)
    ax1.set_ylabel("CD8+ T-Cell Effector / Exhaustion Ratio (Turn 3)")
    ax1.set_title("A. Track 3 v2 Toy Loop (A549 PB20; COLO 205 Legacy SC)", fontweight="bold", pad=10)
    ax1.set_ylim(0, 16.5)

    # Panel B: Experimental Tahoe-100M 0.5 uM Cross-Tumor Benchmark (B2M vs CD274 across A549, COLO 205, HT-29)
    drugs = ["Trametinib", "Binimetinib", "Afatinib", "Panobinostat"]
    lines = [
        ("A549_CVCL_0023", "A549", "#1d4ed8", "o"),
        ("COLO205_CVCL_0218", "COLO 205", "#047857", "s"),
        ("HT29_CVCL_0320", "HT-29 (R6)", "#ea580c", "D"),
    ]
    ax2.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax2.axvspan(0.0, 1.2, ymin=0.0, ymax=0.9 / 3.2, color="#dcfce7", alpha=0.50, label="Ideal quadrant (B2M ↑, CD274 ↓)")

    lbl_offsets = {
        ("A549", "Trametinib"): (6, -3),
        ("COLO 205", "Trametinib"): (6, -4),
        ("HT-29 (R6)", "Trametinib"): (-28, -14),
        ("A549", "Binimetinib"): (6, 3),
        ("COLO 205", "Binimetinib"): (6, 3),
        ("HT-29 (R6)", "Binimetinib"): (6, -3),
        ("A549", "Afatinib"): (-28, 6),
        ("COLO 205", "Afatinib"): (-30, -10),
        ("HT-29 (R6)", "Afatinib"): (6, -4),
        ("A549", "Panobinostat"): (7, -4),
        ("COLO 205", "Panobinostat"): (7, 4),
    }

    for lkey, lname, lcol, mk in lines:
        for d in drugs:
            entry = bm[lkey].get(d)
            if not entry or entry.get("B2M") is None or entry.get("CD274") is None:
                continue
            bx, by = entry["B2M"], entry["CD274"]
            ax2.scatter(bx, by, s=75, color=lcol, marker=mk, edgecolor="white", linewidth=0.8, zorder=4)
            dx, dy = lbl_offsets.get((lname, d), (6, 4))
            short_d = d[:4] if d != "Panobinostat" else "Pano"
            ax2.annotate(f"{short_d}", (bx, by), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color=lcol, fontweight="bold")
        ax2.scatter([], [], s=60, color=lcol, marker=mk, label=lname)

    ax2.set_xlabel("Experimental Tahoe-100M B2M log2FC (0.5 µM)")
    ax2.set_ylabel("Experimental Tahoe-100M CD274 (PD-L1) log2FC")
    ax2.set_title("B. Experimental Cross-Tumor Benchmark (A549, COLO 205, HT-29)", fontweight="bold", pad=10)
    ax2.set_xlim(-2.1, 1.2)
    ax2.set_ylim(-0.9, 2.3)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_v2_coevolution_and_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6():
    import json

    r3_raw = json.loads((REPO / "experiments/tahoe_drug_screen/results/round3_ifng_factorial_results.json").read_text(encoding="utf-8"))
    r10_raw = json.loads((REPO / "experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_results.json").read_text(encoding="utf-8"))

    # Compute pure MHC-I (excluding GPNMB) directly from raw records so fig6 matches Table 1 identically
    acc = {}
    for src in (r3_raw["records"], r10_raw["records"]):
        for rec in src:
            g = rec.get("genes") or rec.get("tracked_lfc") or {}
            sc = g.get("B2M", 0.0) + g.get("HLA-A", 0.0) + g.get("HLA-B", 0.0) + g.get("HLA-C", 0.0) - max(0.0, g.get("CD274", 0.0))
            k = (rec["cell_line"], rec["label"])
            acc.setdefault(k, []).append(sc)
    pure_m = {k: sum(vs) / len(vs) for k, vs in acc.items()}

    lines = [
        ("A549", "A549\n(Lung NSCLC, KRAS)"),
        ("LOX_IMVI", "LOX-IMVI\n(Melanoma, BRAF)"),
        ("Hs766T", "Hs 766T\n(PDAC, KRAS)"),
        ("HT29", "HT-29\n(Colon, BRAF)"),
        ("COLO205", "COLO 205\n(Colon, BRAF)"),
        ("LoVo", "LoVo\n(Colon, KRAS)"),
    ]
    cols = [
        ("IFNG_alone", "IFN-γ alone"),
        ("Binimetinib_0.5uM", "Binimetinib\n0.5 µM"),
        ("Combo_Binimetinib+IFNG", "Binimetinib\n+ IFN-γ"),
        ("Trametinib_0.5uM", "Trametinib\n0.5 µM"),
        ("Combo_Trametinib+IFNG", "Trametinib\n+ IFN-γ"),
        ("Afatinib_0.5uM", "Afatinib\n0.5 µM"),
        ("Combo_Afatinib+IFNG", "Afatinib\n+ IFN-γ"),
    ]

    mat = np.full((len(lines), len(cols)), np.nan)
    for i, (cl, _) in enumerate(lines):
        for j, (lbl, _) in enumerate(cols):
            if (cl, lbl) in pure_m:
                mat[i, j] = pure_m[(cl, lbl)]

    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=0.58)

    for i in range(len(lines)):
        for j in range(len(cols)):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", color="#94a3b8", fontsize=9)
            else:
                txt_col = "white" if v > 0.34 else "#0f172a"
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[1] for c in cols], fontsize=8.8)
    ax.set_yticks(np.arange(len(lines)))
    ax.set_yticklabels([l[1] for l in lines], fontsize=8.6, fontweight="bold")
    ax.set_title("Matched PB20 Pure MHC-I Scores (Excl. GPNMB; 4/6 Pass HSA, COLO 205 Sub-Add.)", fontweight="bold", pad=12, fontsize=10.0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Pure MHC-I Score (B2M + HLA-A/B/C - max(0, CD274), ln LFC)", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_pancancer_6line_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def make_fig7():
    import json

    bm = json.loads((REPO / "experiments/tahoe_drug_screen/validation/tahoe_round9_superstars_benchmark.json").read_text(encoding="utf-8"))

    moa_group = {
        "Afatinib": ("RTK / MAPK (in-domain)", "#1d4ed8", "o"),
        "Binimetinib": ("RTK / MAPK (in-domain)", "#1d4ed8", "o"),
        "Trametinib": ("RTK / MAPK (in-domain)", "#1d4ed8", "o"),
        "Dabrafenib": ("RTK / MAPK (in-domain)", "#1d4ed8", "o"),
        "Vemurafenib": ("RTK / MAPK (in-domain)", "#1d4ed8", "o"),
        "XRK3F2": ("Autophagy / GSK-3β / PI3K-AKT", "#047857", "s"),
        "ULK-101": ("Autophagy / GSK-3β / PI3K-AKT", "#047857", "s"),
        "9-ING-41": ("Autophagy / GSK-3β / PI3K-AKT", "#047857", "s"),
        "GSK1059615": ("Autophagy / GSK-3β / PI3K-AKT", "#047857", "s"),
        "Ipatasertib": ("Autophagy / GSK-3β / PI3K-AKT", "#047857", "s"),
        "Palbociclib": ("CDK4/6 / Epigenetic", "#7c3aed", "^"),
        "Abemaciclib": ("CDK4/6 / Epigenetic", "#7c3aed", "^"),
        "Decitabine": ("CDK4/6 / Epigenetic", "#7c3aed", "^"),
        "Tofacitinib": ("Suppressor (JAKi / HDACi / FGFRi / Encor.)", "#dc2626", "D"),
        "Panobinostat": ("Suppressor (JAKi / HDACi / FGFRi / Encor.)", "#dc2626", "D"),
        "Encorafenib": ("Suppressor (JAKi / HDACi / FGFRi / Encor.)", "#dc2626", "D"),
        "Erdafitinib": ("Suppressor (JAKi / HDACi / FGFRi / Encor.)", "#dc2626", "D"),
    }

    offsets_a549 = {
        "XRK3F2": (6, 8),
        "GSK1059615": (-18, 34),
        "9-ING-41": (8, -24),
        "Ipatasertib": (-10, 14),
        "ULK-101": (-16, -24),
        "Decitabine": (-38, -28),
        "Binimetinib": (-22, 12),
        "Dabrafenib": (-58, -10),
        "Palbociclib": (7, -4),
        "Afatinib": (7, 1),
        "Vemurafenib": (-60, 4),
        "Abemaciclib": (-54, 6),
        "Tofacitinib": (-28, 8),
        "Panobinostat": (7, -3),
        "Encorafenib": (-32, 8),
        "Erdafitinib": (7, -4),
    }
    leader_a549 = {"GSK1059615", "9-ING-41", "Ipatasertib", "ULK-101", "Decitabine", "Dabrafenib", "Binimetinib"}
    offsets_colo = {
        "9-ING-41": (-24, 16),
        "Ipatasertib": (-34, -22),
        "Decitabine": (7, -3),
        "Binimetinib": (7, 3),
        "Dabrafenib": (7, -7),
        "Trametinib": (8, 5),
        "Afatinib": (7, 2),
        "Abemaciclib": (-58, -4),
        "Tofacitinib": (-10, 9),
        "Encorafenib": (-26, 9),
        "Panobinostat": (7, -3),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    panels = [
        (ax1, "A549", "A. A549 PB20 Pooled R3/7/9 (n = 16, r = +0.24, ρ = +0.13)", (-7.5, 4.9), (-0.10, 0.135), offsets_a549),
        (ax2, "COLO205", "B. COLO 205 Legacy SC Pooled R4/7/9 (n = 11, r = -0.12)", (-5.5, 4.3), (-0.23, 0.34), offsets_colo),
    ]

    for ax, line_key, title, xlim, ylim, offs in panels:
        recs = bm["by_line"][line_key]["records"]
        ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
        ax.axhline(0.0502, color="#64748b", linestyle=":", linewidth=1.1, label="mean_delta_global floor (+0.050)")
        ax.axvspan(xlim[0], 0.0, ymin=(0.0 - ylim[0]) / (ylim[1] - ylim[0]), ymax=1.0, color="#fee2e2", alpha=0.42)
        ax.text(xlim[0] + 0.25, ylim[1] - 0.015 * (ylim[1] - ylim[0]), "False-positive\nsign-inversion zone", fontsize=8.0, color="#991b1b", va="top", fontweight="bold")

        seen_labels = set()
        for r in recs:
            d = r["drug"]
            grp, col, mk = moa_group.get(d, ("Other", "#475569", "o"))
            lbl = grp if grp not in seen_labels else None
            seen_labels.add(grp)
            x, y = r["gt_MHC_sum"], r["pred_MHC_sum"]
            ax.scatter(x, y, s=74, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=4, label=lbl)
            dx, dy = offs.get(d, (6, 4))
            ap = dict(arrowstyle="-", color="#64748b", lw=0.7) if (line_key == "A549" and d in leader_a549) else None
            ax.annotate(d, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#0f172a", fontweight="bold", arrowprops=ap)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Experimental Tahoe-100M MHC-I Sum (B2M + HLA-A + HLA-B, 0.5 µM)")
        ax.set_ylabel("CellGemma Predicted MHC-I Sum (LFC)")
        ax.set_title(title, fontweight="bold", pad=10)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / "fig7_dynamic_range_audit.png", bbox_inches="tight")
    plt.close(fig)


def make_fig8():
    r4 = read_csv_map(REPO / "experiments/tahoe_drug_screen/results/round4_colo205_summary.csv", ("cell_line", "label"))
    r6 = read_csv_map(REPO / "experiments/tahoe_drug_screen/results/round6_ht29_summary.csv", ("cell_line", "label"))
    r8 = read_csv_map(REPO / "experiments/tahoe_drug_screen/results/round8_pancreas_melanoma_summary.csv", ("cell_line", "label"))
    r10 = read_csv_map(REPO / "experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_summary.csv", ("cell_line", "label"))
    sc_all = {**r4, **r6, **r8}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel A: Single-cell vs 20-cell pseudobulk Combo - IFNG synergy reversal
    lines = [
        ("COLO205", "Combo_Binimetinib+IFNG", "COLO 205\n(Bini+IFN-γ)"),
        ("HT29", "Combo_Binimetinib+IFNG", "HT-29\n(Bini+IFN-γ)"),
        ("Hs766T", "Combo_Binimetinib+IFNG", "Hs 766T\n(Bini+IFN-γ)"),
        ("LOX_IMVI", "Combo_Trametinib+IFNG", "LOX-IMVI\n(Tram+IFN-γ)"),
    ]
    sc_syn, pb_syn, sc_ifng, pb_ifng = [], [], [], []
    for cl, combo, _ in lines:
        s_i = float(sc_all[(cl, "IFNG_alone")]["immune_score"])
        s_c = float(sc_all[(cl, combo)]["immune_score"])
        p_i = float(r10[(cl, "IFNG_alone")]["immune_score"])
        p_c = float(r10[(cl, combo)]["immune_score"])
        sc_ifng.append(s_i)
        pb_ifng.append(p_i)
        sc_syn.append(s_c - s_i)
        pb_syn.append(p_c - p_i)

    x = np.arange(len(lines))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sc_syn, width=w, color="#94a3b8", edgecolor="white", label="Prior Single-Cell Control (R4/R6/R8)")
    b2 = ax1.bar(x + w / 2, pb_syn, width=w, color="#0284c7", edgecolor="white", label="Re-Validated 20-Cell Pseudobulk (R10)")
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for bar in b1:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.012 if h >= 0 else -0.014
        ax1.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.3f}", ha="center", va=va, fontsize=8.0, color="#475569", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:+.3f}", ha="center", va="bottom", fontsize=8.3, color="#0369a1", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l[2] for l in lines], fontsize=8.6, fontweight="bold")
    ax1.set_ylabel("Combo − IFN-γ Alone (Δ LFC; Note: Not HSA)")
    ax1.set_ylim(-0.24, 0.53)
    ax1.set_title("A. Round 10 Audit: Single-Cell vs. PB20 Shift in Combo − IFN-γ", fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.3)

    # Panel B: K562 CRISPR Rounds 1-6 (WARS1 LFC, 512 tok — EGFR-null & ISR caveats)
    k_arms = [
        ("PTPN2 + EGFR\n(R3/R4, EGFR-null!)", 0.1850, "#1d4ed8"),
        ("PTPN2 + SOCS1\n(R6)", 0.1774, "#047857"),
        ("PTPN2 + ADAR\n(R5)", 0.1487, "#1d4ed8"),
        ("PTPN2+EGFR+ADAR\n(R6)", 0.1101, "#047857"),
        ("SOCS1 KD\n(R5)", 0.1052, "#6366f1"),
        ("PTPN2+EGFR+STAT1\n(R4)", 0.0911, "#d97706"),
        ("SOCS1 + EGFR\n(R6)", 0.0820, "#047857"),
        ("SOCS1 + STAT1\n(R6 baseline)", 0.0408, "#dc2626"),
    ]
    yk = np.arange(len(k_arms))
    vals = [a[1] for a in k_arms]
    cols_k = [a[2] for a in k_arms]
    bars = ax2.barh(yk, vals, color=cols_k, height=0.64, edgecolor="white")
    ax2.axvline(0.0408, color="#334155", linestyle="--", linewidth=1.1, label="k562 mean_delta_global WARS1 (+0.0408)")
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"+{v:.4f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax2.set_yticks(yk)
    ax2.set_yticklabels([a[0] for a in k_arms], fontsize=8.1, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.235)
    ax2.set_xlabel("K562 Predicted WARS1 (512 tok, ~100% trunc; ISR-confounded)")
    ax2.set_title("B. K562 R1–R6 WARS1 (EGFR-Null & Constant-Baseline Caveats)", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_pseudobulk_revalidation_and_k562_r6.png", bbox_inches="tight")
    plt.close(fig)


def make_fig9():
    import json

    vm = json.loads((REPO / "scripts/verified_metrics.json").read_text(encoding="utf-8"))
    pb_rows = [r for r in vm["pancancer_pb20_factorial"] if not (r["cell_line"] == "A549" and r["combo"] == "Combo_Binimetinib+IFNG")]
    pb_rows.sort(key=lambda r: -r["combo_mhc_no_gpnmb"])
    sa_arms = vm["stageA_direct_tcell_safety_all9"]["arms"]
    stim_eff = vm["stageA_direct_tcell_safety_all9"]["stim_eff_mean"]
    stim_exh = vm["stageA_direct_tcell_safety_all9"]["stim_exh_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8))

    # Panel A: 9 Tumor Lines (Pure MHC-I excl. GPNMB) showing Combo, Drug, IFNG & exact HSA/Bliss verdict
    y = np.arange(len(pb_rows))
    h = 0.26
    c_v = [r["combo_mhc_no_gpnmb"] for r in pb_rows]
    d_v = [r["drug_mhc_no_gpnmb"] for r in pb_rows]
    i_v = [r["ifng_mhc_no_gpnmb"] for r in pb_rows]

    def _col(r):
        if r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] > 0:
            return "#047857"  # super-additive
        if r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] < 0:
            return "#dc2626"  # sub-additive
        if r["vs_HSA"]["p"] < 0.05 and r["vs_HSA"]["diff"] > 0:
            return "#0284c7"  # HSA-positive / additive
        return "#94a3b8"      # fails HSA

    ax1.barh(y - h, c_v, height=h, color=[_col(r) for r in pb_rows], edgecolor="white", label="Combo (green=Bliss p<0.05, blue=HSA only, red=antag., gray=NS)")
    ax1.barh(y, d_v, height=h, color="#cbd5e1", edgecolor="white", label="Drug alone (0.5 µM)")
    ax1.barh(y + h, i_v, height=h, color="#64748b", edgecolor="white", label="IFN-γ alone")

    for i, r in enumerate(pb_rows):
        tag = ""
        if r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] > 0:
            tag = " [Bliss*]" if r["interaction_C_minus_D_minus_I"]["q_fdr"] < 0.05 else " [Bliss nom.]"
        elif r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] < 0:
            tag = " [Sub-add.]"
        elif r["vs_HSA"]["p"] < 0.05 and r["vs_HSA"]["diff"] > 0:
            tag = " [HSA]"
        else:
            tag = " [Fails HSA]"
        ax1.text(max(c_v[i], d_v[i]) + 0.015, i - h * 0.5, f"{c_v[i]:+.3f}{tag}", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#0f172a")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['cell_line']}\n({r['lineage']})" for r in pb_rows], fontsize=7.9, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.32)
    ax1.set_xlabel("Pure MHC-I Score (B2M + HLA-A/B/C - max(0, CD274), ln LFC)")
    ax1.set_title("A. PB20 Factorial: 6/9 Pass HSA; 2/9 Nominal Bliss (1/9 FDR)", fontweight="bold", pad=10, fontsize=10.2)
    ax1.legend(frameon=False, loc="lower right", fontsize=7.1)

    # Panel B: ALL 9 Direct CD8+ T-Cell Safety Arms vs Stim (highlighting ALL 4 nominal p<0.05 suppressors)
    ax2.scatter(stim_exh, stim_eff, s=95, color="#0f172a", marker="o", edgecolor="white", linewidth=1.0, zorder=6)
    ax2.annotate("Stim (IFNG+TNF)", (stim_exh, stim_eff), xytext=(-85, 6), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#0f172a")

    offsets_b = {
        "Trametinib_0.25uM+Stim": (-14, -22),
        "Ipatasertib_0.25uM+Stim": (8, -6),
        "Dabrafenib_0.25uM+Stim": (8, -4),
        "9-ING-41_0.25uM+Stim": (10, -10),
        "Afatinib_0.25uM+Stim": (8, 2),
        "Binimetinib_0.25uM+Stim": (-78, 12),
        "Palbociclib_0.5uM+Stim": (10, -14),
        "Abemaciclib_0.5uM+Stim": (-24, -22),
        "Panobinostat_0.5uM+Stim": (-95, 10),
    }
    for arm in sa_arms:
        cname = arm["condition"]
        short = cname.split("_")[0]
        p_eff = arm["dEff"]["p"]
        exh, eff = arm["exh_mean"], arm["eff_mean"]
        sig = p_eff < 0.05
        col = "#dc2626" if sig else "#64748b"
        mk = "D" if sig else "s"
        ax2.scatter(exh, eff, s=82, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=5)
        lbl = f"{short} (p={p_eff:.3f})" if sig else f"{short} (NS)"
        dx, dy = offsets_b.get(cname, (6, 4))
        ap = dict(arrowstyle="-", color="#94a3b8", lw=0.6) if abs(dx) > 40 else None
        ax2.annotate(lbl, (exh, eff), xytext=(dx, dy), textcoords="offset points", fontsize=7.4, fontweight="bold" if sig else "normal", color="#991b1b" if sig else "#334155", arrowprops=ap)

    ax2.scatter([], [], s=65, color="#dc2626", marker="D", label="Nominal dEff drop (p < 0.05; 0/9 BH-FDR q < 0.05)")
    ax2.scatter([], [], s=65, color="#64748b", marker="s", label="Inconclusive / NS (70–93% trunc; not non-inferior)")
    ax2.set_xlim(0.30, 1.14)
    ax2.set_ylim(0.08, 1.75)
    ax2.set_xlabel("CD8⁺ T-Cell Exhaustion Sum (dong Decoder)")
    ax2.set_ylabel("CD8⁺ T-Cell Effector Sum (dong Decoder)")
    ax2.set_title("B. Direct CD8⁺ T-Cell Screen (4/9 Nominal dEff Drops; 0/9 FDR)", fontweight="bold", pad=10, fontsize=10.2)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_pancancer_9line_and_tcell_safety.png", bbox_inches="tight")
    plt.close(fig)


def make_fig10():
    import json

    c4 = read_csv_map(REPO / "experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_summary.csv", ("arm", "turn"))
    r4_raw = json.loads((REPO / "experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_results.json").read_text(encoding="utf-8"))
    by_arm_vals = {}
    for tr in r4_raw["trajectories"]:
        tlfc = tr["history"][2]["tumor"].get("tracked_lfc", {})
        pure_mhc = (
            tlfc.get("B2M", 0.0) + tlfc.get("HLA-A", 0.0) + tlfc.get("HLA-B", 0.0) + tlfc.get("HLA-C", 0.0)
            - max(0.0, tlfc.get("CD274", 0.0))
        )
        by_arm_vals.setdefault(tr["arm"], []).append(pure_mhc)
    by_arm_t3 = {k: float(np.mean(v)) for k, v in by_arm_vals.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Panel A: Track 3 v4 PB20 Toy Loop Turn 3 (Pure MHC-I excl. GPNMB; all NS at df = 4)
    arms_v4 = [
        ("LOX_IMVI_Binimetinib_0.25uM", "LOX-IMVI\nBini 0.25µM\n(NS, p=0.27)", "#047857"),
        ("LOX_IMVI_Trametinib_0.25uM", "LOX-IMVI\nTram 0.25µM\n(NS, p=0.70)", "#0284c7"),
        ("LOX_IMVI_Untreated", "LOX-IMVI\nUntreated\n(ref)", "#64748b"),
        ("LOX_IMVI_Dabrafenib_0.25uM", "LOX-IMVI\nDab 0.25µM\n(NS, p=0.18)", "#d97706"),
        ("Hs766T_Untreated", "Hs 766T\nUntreated\n(ref)", "#475569"),
        ("Hs766T_Binimetinib_0.25uM", "Hs 766T\nBini 0.25µM\n(NS, p=0.06)", "#dc2626"),
    ]
    x = np.arange(len(arms_v4))
    tum_v = [by_arm_t3[a] for a, _, _ in arms_v4]
    rom_v = [float(c4[(a, "3")]["eff_exh_ratio_of_means"]) for a, _, _ in arms_v4]
    cols_a = [col for _, _, col in arms_v4]

    bars = ax1.bar(x, tum_v, width=0.58, color=cols_a, edgecolor="white")
    for bar, v, r_val in zip(bars, tum_v, rom_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:+.3f}\n({r_val:.2f}×)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax1.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms_v4], fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0.0, 0.47)
    ax1.set_ylabel("Turn-3 Pure MHC-I Excl. GPNMB (Label = RoM)")
    ax1.set_title("A. Track 3 v4 PB20 Toy Loop (n = 5 pairs, df = 4; all NS)", fontweight="bold", pad=10)

    # Panel B: K562 Round 7 (512-Token vs 1536-Token Decoder-Length Shift)
    k_comp = [
        ("PTPN2 + EGFR\n(EGFR-null!)", 0.1850, 0.3992),
        ("PTPN2 + SOCS1", 0.1774, 0.3220),
        ("PTPN2 + ADAR", 0.1487, 0.2531),
        ("SOCS1 + STAT1\n(const base)", 0.0408, 0.0408),
    ]
    xk = np.arange(len(k_comp))
    w = 0.36
    b512 = ax2.bar(xk - w / 2, [c[1] for c in k_comp], width=w, color="#94a3b8", edgecolor="white", label="512-Token Cap (R3–R6, ~100% trunc)")
    b1536 = ax2.bar(xk + w / 2, [c[2] for c in k_comp], width=w, color="#047857", edgecolor="white", label="1536-Token Cap (R7, 82.5% trunc)")
    ax2.axhline(0.0408, color="#dc2626", linestyle="--", linewidth=1.1, label="k562 mean_delta_global WARS1 (+0.0408)")
    for bar in b512:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"+{h:.3f}", ha="center", va="bottom", fontsize=8.0, color="#475569", fontweight="bold")
    for bar in b1536:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"+{h:.3f}", ha="center", va="bottom", fontsize=8.3, color="#065f46", fontweight="bold")
    ax2.set_xticks(xk)
    ax2.set_xticklabels([c[0] for c in k_comp], fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0.0, 0.49)
    ax2.set_ylabel("K562 Predicted WARS1 (ln LFC; len(up/dn)-confounded)")
    ax2.set_title("B. K562 R7 (512 vs 1536 tok): Decoder-Length Scaling", fontweight="bold", pad=10)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.1)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_track3_v4_and_k562_1536tok.png", bbox_inches="tight")
    plt.close(fig)


def make_fig11():
    import json

    vm = json.loads((REPO / "scripts/verified_metrics.json").read_text(encoding="utf-8"))
    r13 = json.loads((REPO / "experiments/tahoe_drug_screen/results/round13_runaway_mitigation_results.json").read_text(encoding="utf-8"))
    gt11_rows = vm["round13_verified"]["colo205_afatinib_11gene"]

    regimes = [
        ("R0_T0.7_rp1.00", "R0 Baseline\n(T=0.7, rp=1.0)"),
        ("R1_T0.7_rp1.05", "R1\n(T=0.7, rp=1.05)"),
        ("R2_T0.7_rp1.10", "R2\n(T=0.7, rp=1.10)"),
        ("R3_T0.3_rp1.05", "R3\n(T=0.3, rp=1.05)"),
        ("R4_T0.0_rp1.05", "R4 Greedy\n(T=0.0, rp=1.05)"),
    ]
    s_map = {(r["regime"], r["cell_line"], r["label"]): r for r in r13["part1_summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # Panel A: Truncation % across all 4 tested arms (shows rp > 1.0 worsens truncation)
    x = np.arange(len(regimes))
    w = 0.20
    af_tr = [s_map[(rn, "COLO205", "Afatinib_0.5uM")]["truncation_pct"] for rn, _ in regimes]
    c_tr = [s_map[(rn, "COLO205", "Combo_Binimetinib+IFNG")]["truncation_pct"] for rn, _ in regimes]
    h_tr = [s_map[(rn, "Hs766T", "Combo_Binimetinib+IFNG")]["truncation_pct"] for rn, _ in regimes]
    s_tr = [s_map[(rn, "SNU423", "Combo_Binimetinib+IFNG")]["truncation_pct"] for rn, _ in regimes]

    b1 = ax1.bar(x - 1.5 * w, af_tr, width=w, color="#0284c7", edgecolor="white", label="COLO 205 Afatinib")
    b2 = ax1.bar(x - 0.5 * w, c_tr, width=w, color="#047857", edgecolor="white", label="COLO 205 Bini+IFN-γ")
    b3 = ax1.bar(x + 0.5 * w, h_tr, width=w, color="#d97706", edgecolor="white", label="Hs 766T Bini+IFN-γ")
    b4 = ax1.bar(x + 1.5 * w, s_tr, width=w, color="#7c3aed", edgecolor="white", label="SNU-423 Bini+IFN-γ")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 1.2, f"{hv:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("True Truncation Rate (% finish_reason = length)")
    ax1.set_title("A. repetition_penalty > 1.0 Worsens Truncation (All 4 Arms)", fontweight="bold", pad=10, fontsize=10.3)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.6, ncol=2)

    # Panel B: Full 11-Gene Plate-Averaged COLO 205 Afatinib Pearson r (4/5 improved; R2 drops)
    raw_rs = [r["raw_11gene"]["r"] for r in gt11_rows]
    ded_rs = [r["dedup_11gene"]["r"] for r in gt11_rows]

    w2 = 0.36
    br = ax2.bar(x - w2 / 2, raw_rs, width=w2, color="#94a3b8", edgecolor="white", label="Legacy Decoder (Last-Occurrence Overwrite)")
    bd = ax2.bar(x + w2 / 2, ded_rs, width=w2, color=["#047857" if d > r_ else "#dc2626" for r_, d in zip(raw_rs, ded_rs)], edgecolor="white", label="First-Occurrence Dedup (green=up, red=down)")
    for bar in br:
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")
    for bar, r_, d in zip(bd, raw_rs, ded_rs):
        hv = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.012, f"{hv:.3f}", ha="center", va="bottom", fontsize=8.0, color="#065f46" if d > r_ else "#991b1b", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0.50, 1.05)
    ax2.set_ylabel("11-Gene Pearson r vs. Tahoe-100M (COLO 205 Afatinib)")
    ax2.set_title("B. 11-Gene Dedup Check: 4/5 Up, R2 Drops (1 Drug Only)", fontweight="bold", pad=10, fontsize=10.5)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_round13_runaway_mitigation.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    make_fig11()
    print("Generated 11 figures in", FIG_DIR)
