"""T1 — Registro de números gerados. Recomputa (ou coleta dos artefatos) todo número reportável do
TCC e emite sigma/outputs/audit/thesis_numbers.json. Namespace achatado <secao>.<grupo>.<nome>.

AUDITORIA: não corrige nada; apenas recomputa a partir da coorte/artefatos canônicos.
Rodar: python -m sigma.experiments.build_numbers_registry
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from sigma import config
from sigma.experiments.sevenpair_data import SevenPairFeatureTools

OUT = config.OUTPUTS / "audit"
COH = config.OUTPUTS / "cohort" / "cohort_audit.json"
DMN = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global.json"
DMN_M = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global_motionrm.json"
DMN_W = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global_weighted.json"
DMN_S = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global_minsite10.json"
GNN = config.OUTPUTS / "confirm_structure_cc200_filt_global.json"
V2 = config.OUTPUTS / "sevenpair" / "results_v2.json"
DET = config.OUTPUTS / "determinism" / "determinism_matrix.json"

R = {}


def add(key, value, script, artifact, unit=""):
    R[key] = {"value": (None if value is None else (round(value, 6) if isinstance(value, float) else value)),
              "source_script": script, "source_artifact": artifact, "unit": unit,
              "status": "NAO_RASTREAVEL" if value is None else "OK"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feats = SevenPairFeatureTools("cc200", "filt_global").load()
    X36 = feats.features_36()
    y, fd, sites = feats.y, feats.fd, feats.sites
    coh = json.loads(COH.read_text())
    dmn = json.loads(DMN.read_text()); dmnm = json.loads(DMN_M.read_text())
    gnn = json.loads(GNN.read_text()); v2 = json.loads(V2.read_text())
    det = json.loads(DET.read_text())
    cg = "sigma/experiments/cohort_audit.py"; ca = "sigma/outputs/cohort/cohort_audit.json"

    # ---------------- §4.1 Coorte ----------------
    t = coh["totals"]
    add("4.1.cohort.n_total", t["total"], cg, ca, "participants")
    add("4.1.cohort.n_asd", t["nASD"], cg, ca, "participants")
    add("4.1.cohort.n_td", t["nTD"], cg, ca, "participants")
    add("4.1.cohort.n_sites", t["n_sites"], cg, ca, "sites")
    add("4.1.cohort.K_stouffer", t["n_sites_in_stouffer"], cg, ca, "sites")
    add("4.1.cohort.fd_mean", float(fd.mean()), "build_numbers_registry.py", ca, "mm")
    add("4.1.cohort.n_preqc", coh["pre_qc"]["total"], cg, ca, "participants")
    add("4.1.cohort.qc_fd_thresh", config.FD_THRESH, "sigma/config.py", "", "mm")
    add("4.1.cohort.qc_min_frames", 16, "sigma/experiments/roiseries.py", "", "frames")
    # FD por grupo + teste de Welch (recomputado)
    fa, ft = fd[y == 1], fd[y == 0]
    tw, pw = stats.ttest_ind(fa, ft, equal_var=False)
    add("4.1.cohort.fd_asd", float(fa.mean()), "build_numbers_registry.py", "", "mm")
    add("4.1.cohort.fd_td", float(ft.mean()), "build_numbers_registry.py", "", "mm")
    add("4.1.cohort.fd_delta", float(fa.mean() - ft.mean()), "build_numbers_registry.py", "", "mm")
    add("4.1.cohort.fd_welch_t", float(tw), "build_numbers_registry.py", "", "")
    add("4.1.cohort.fd_welch_p", float(pw), "build_numbers_registry.py", "", "")
    # min por grupo: min/mediana/max
    mins = sorted(min(v["nASD"], v["nTD"]) for v in coh["per_site"].values())
    add("4.1.cohort.min_pergroup_min", mins[0], cg, ca, "")
    add("4.1.cohort.min_pergroup_median", float(np.median(mins)), cg, ca, "")
    add("4.1.cohort.min_pergroup_max", mins[-1], cg, ca, "")
    add("4.1.cohort.n_sites_lt10", sum(m < 10 for m in mins), cg, ca, "sites")
    # por site (para a Tabela 1 gerada rastrear célula a célula)
    for site, v in coh["per_site"].items():
        s = site.replace("_", "")
        add(f"4.1.cohort.site.{s}.nASD", v["nASD"], cg, ca, "")
        add(f"4.1.cohort.site.{s}.nTD", v["nTD"], cg, ca, "")
        add(f"4.1.cohort.site.{s}.total", v["total"], cg, ca, "")
        add(f"4.1.cohort.site.{s}.fd", float(v["mean_fd"]), cg, ca, "mm")
    # baseline AUC (classificação, também citada em §4.1)
    add("4.1.clf.baseline_auc_pooled", v2["models"]["M0-fix"]["pooled"],
        "sigma/experiments/run_sevenpair_v2.py", "sigma/outputs/sevenpair/results_v2.json", "AUC")
    add("4.1.clf.baseline_auc_meanfold", v2["models"]["M0-fix"]["mean_fold"],
        "run_sevenpair_v2.py", "results_v2.json", "AUC")

    # ---------------- §4.2 Contraste primário ----------------
    dg = "sigma/experiments/run_dmn_linear_confirm.py"
    da = "sigma/outputs/dmn_linear_confirm_cc200_filt_global.json"
    add("4.2.primary.n_edges", 19900, dg, da, "edges")
    add("4.2.primary.n_pairs", 36, dg, da, "pairs")
    add("4.2.primary.n_perm", dmn["n_perm"], dg, da, "")
    add("4.2.primary.p_floor", 1.0 / (dmn["n_perm"] + 1), dg, da, "")
    add("4.2.primary.n_sig_global", sum(r["sig"] for r in dmn["pairs"]), dg, da, "pairs")
    add("4.2.primary.n_sig_motion", sum(r["sig"] for r in dmnm["pairs"]), dg,
        "dmn_linear_confirm_..._motionrm.json", "pairs")
    # Z (baseline) e q por par robusto — Z de baseline é a coluna de Tabela 2
    zbase = {(r["net_a"], r["net_b"]): r for r in dmn["pairs"]}
    zmot = {(r["net_a"], r["net_b"]): r for r in dmnm["pairs"]}
    can = feats.canonical7()
    name_map = {"Subcort/Cereb|Subcort/Cereb": "SubcortSubcort",
                "Subcort/Cereb|Somatomotor": "SubcortSomato",
                "Subcort/Cereb|Control(CEN)": "SubcortCEN", "Somatomotor|Somatomotor": "SomatoSomato",
                "VentralAttn(Sal)|VentralAttn(Sal)": "SalSal",
                "VentralAttn(Sal)|Control(CEN)": "SalCEN", "Default(DMN)|Default(DMN)": "DMNDMN"}
    for nm in can["names"]:
        a, b = nm.split("|"); key = name_map[nm]
        rr = zbase.get((a, b)) or zbase.get((b, a))
        rm = zmot.get((a, b)) or zmot.get((b, a))
        add(f"4.2.primary.Z_baseline.{key}", float(rr["asd_minus_td_Z"]), dg, da, "Z")
        add(f"4.2.primary.q_baseline.{key}", float(rr["q_bh"]), dg, da, "")
        add(f"4.2.primary.q_motion.{key}", float(rm["asd_minus_td_Z"] and rm["q_bh"]), dg,
            "..._motionrm.json", "")
    # Salience-DMN (par excluído)
    sd = zbase.get(("VentralAttn(Sal)", "Default(DMN)")) or zbase.get(("Default(DMN)", "VentralAttn(Sal)"))
    add("4.2.primary.Z_baseline.SalDMN_excluded", float(sd["asd_minus_td_Z"]), dg, da, "Z")

    # ---------------- §4.3 Robustez ----------------
    if DMN_W.exists():
        w = json.loads(DMN_W.read_text())
        add("4.3.robust.weighted_n_sig", sum(r["sig"] for r in w["pairs"]), dg,
            "..._weighted.json", "pairs")
    if DMN_S.exists():
        s = json.loads(DMN_S.read_text())
        add("4.3.robust.minsite_N", s["N"], dg, "..._minsite10.json", "participants")
        add("4.3.robust.minsite_n_sig", sum(r["sig"] for r in s["pairs"]), dg,
            "..._minsite10.json", "pairs")
    # 7 correlações r(FD, conectividade) — RECOMPUTADAS (S1)
    for i, nm in zip(can["indices"], can["names"]):
        add(f"4.3.motion.r_fd.{name_map[nm]}", float(np.corrcoef(fd, X36[:, i])[0, 1]),
            "build_numbers_registry.py", "recompute", "r")

    # ---------------- §4.4 GNN ----------------
    gg = "sigma/experiments/confirm_structure.py"; ga = "sigma/outputs/confirm_structure_cc200_filt_global.json"
    add("4.4.gnn.n_seeds", len(gnn["seeds"]), gg, ga, "seeds")
    add("4.4.gnn.split_half_r_fixed", float(gnn["seed_split_half_r"]), gg, ga, "r")
    add("4.4.gnn.split_half_median", float(gnn["seed_split_half_median"]), gg, ga, "r")
    add("4.4.gnn.split_half_ci_lo", float(gnn["seed_split_half_ci95"][0]), gg, ga, "r")
    add("4.4.gnn.split_half_ci_hi", float(gnn["seed_split_half_ci95"][1]), gg, ga, "r")
    add("4.4.gnn.n_sig_gnn", sum(r["sig"] for r in gnn["pairs"]), gg, ga, "pairs")
    # r com linear + concordância de sinal (RECOMPUTADO de obs GNN vs T_uv linear) — só existem
    # hardcoded na fig_D; aqui recomputamos para checar.
    lin = {(r["net_a"], r["net_b"]): r["asd_minus_td_Z"] for r in dmn["pairs"]}
    gpair = {(r["net_a"], r["net_b"]): r["asd_minus_td"] for r in gnn["pairs"]}
    keys = [k for k in gpair if k in lin]
    gv = np.array([gpair[k] for k in keys]); lv = np.array([lin[k] for k in keys])
    add("4.4.gnn.r_with_linear", float(np.corrcoef(gv, lv)[0, 1]), "build_numbers_registry.py",
        "recompute (fig_D hardcoded)", "r")
    add("4.4.gnn.sign_concordance", float((np.sign(gv) == np.sign(lv)).mean()),
        "build_numbers_registry.py", "recompute (fig_D hardcoded)", "fraction")
    add("4.4.gnn.sign_concordance_count", int((np.sign(gv) == np.sign(lv)).sum()),
        "build_numbers_registry.py", "recompute", "pairs")

    # ---------------- §4.5 Classificação ----------------
    va = "sigma/outputs/sevenpair/results_v2.json"; vg = "sigma/experiments/run_sevenpair_v2.py"
    for m, mm in v2["models"].items():
        add(f"4.5.clf.{m}.auc_pooled", mm["pooled"], vg, va, "AUC")
        add(f"4.5.clf.{m}.auc_meanfold", mm["mean_fold"], vg, va, "AUC")
        add(f"4.5.clf.{m}.auc_std", mm["std_fold"], vg, va, "AUC")
        add(f"4.5.clf.{m}.bal_acc", mm["bal_acc"], vg, va, "")
    st = v2["stats"]
    add("4.5.clf.M1fix_vs_M0fix.delong_p", st["M1-fix_vs_M0-fix"]["delong"]["p"], vg, va, "")
    add("4.5.clf.M1fix_vs_M0fix.nb_p", st["M1-fix_vs_M0-fix"]["nb"]["p"], vg, va, "")
    add("4.5.clf.M1cv_vs_M0cv.nb_p", st["M1-cv_vs_M0-cv"]["nb"]["p"], vg, va, "")
    add("4.5.clf.null_cv_median", v2["random_null"]["cv"]["median"], vg, va, "AUC")
    add("4.5.clf.null_cv_p95", v2["random_null"]["cv"]["p95"], vg, va, "AUC")
    add("4.5.clf.null_n_draws", v2["random_null"]["n_draws"], vg, va, "")
    add("4.5.clf.M3a_salience_dmn", v2["m3_selection"]["M3a"]["n_salience_dmn"], vg, va, "folds")
    add("4.5.clf.M3b_salience_dmn", v2["m3_selection"]["M3b"]["n_salience_dmn"], vg, va, "folds")
    add("4.5.clf.M3b_mean_overlap", v2["m3_selection"]["M3b"]["mean_overlap"], vg, va, "/7")
    add("4.5.clf.M3b_full_recovery", v2["m3_selection"]["M3b"]["full_recovery"], vg, va, "folds")

    # ---------------- §3.4.4/§4.4.1 Determinismo ----------------
    dtg = "sigma/experiments/determinism_check.py"; dta = "sigma/outputs/determinism/determinism_matrix.json"
    add("det.epochs", det["epochs"], dtg, dta, "")
    add("det.n_configs_identical", sum(c["bitwise_identical_gates"] for c in det["cells"].values()),
        dtg, dta, "configs")
    add("det.max_abs_diff", max(c["max_abs_diff_gates"] for c in det["cells"].values()), dtg, dta, "")
    add("det.strict_no_exception", det["strict_mode_no_exception"], dtg, dta, "")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thesis_numbers.json").write_text(json.dumps(R, indent=2))
    n_ok = sum(v["status"] == "OK" for v in R.values())
    print(f"[T1] {len(R)} números registrados ({n_ok} OK). Salvo em {OUT/'thesis_numbers.json'}", flush=True)
    # imprime os suspeitos-chave
    for k in ["4.3.motion.r_fd.SalCEN", "4.2.primary.Z_baseline.DMNDMN", "4.1.cohort.K_stouffer",
              "4.1.cohort.fd_mean", "4.4.gnn.r_with_linear", "4.4.gnn.sign_concordance"]:
        print(f"    {k} = {R[k]['value']}", flush=True)
    return R


if __name__ == "__main__":
    main()
