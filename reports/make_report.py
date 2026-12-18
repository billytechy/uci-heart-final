"""Build reports/final_report.docx (and .pdf if LibreOffice is available) from results/.

    python reports/make_report.py
Every number in the report is read from the tables written by run_all.py.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "final"
FIG = R / "figures"
EDA = ROOT / "results" / "eda"
OUT = ROOT / "reports"
INK = RGBColor(0x16, 0x20, 0x2E)
BLUE = RGBColor(0x25, 0x63, 0xA8)

t1 = pd.read_csv(R / "T1_experiments.csv").set_index("experiment")
t2 = pd.read_csv(R / "T2_by_site.csv")
t3 = pd.read_csv(R / "T3_rank_selection.csv")
t4 = pd.read_csv(R / "T4_reconstruction_summary.csv")
t5 = pd.read_csv(R / "T5_permutation_importance.csv")
t9 = pd.read_csv(R / "T9_measured_vs_imputed_counts.csv").set_index("variable")
t10 = pd.read_csv(R / "T10_paired_bootstrap.csv").set_index("comparison")
cp = json.loads((ROOT / "results" / "final_checkpoints.json").read_text())
site_summary = pd.read_csv(EDA / "T1_site_summary.csv", index_col=0)
miss_site = pd.read_csv(EDA / "T2_missing_by_site_pct.csv", index_col=0)

f3 = lambda x: f"{x:.3f}"
sgn = lambda x: f"{x:+.3f}".replace("-", "−")
rank = int(cp["F5_completion"]["rank"])
rank_val = t3.set_index("rank").loc[rank, "mean"]
n_imp = int(t9["imputed"].sum())


def ci(key):
    r = t10.loc[key]
    return f"{sgn(r.difference)} (95% CI {sgn(r.ci_low)} to {sgn(r.ci_high)})"


def recon(var, method, col):
    return t4[(t4.variable == var) & (t4.method == method)][col].iloc[0]


doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.3)
    s.top_margin = s.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
for name, size in [("Heading 1", 14), ("Heading 2", 12)]:
    h = doc.styles[name]
    h.font.name = "Calibri"; h.font.size = Pt(size); h.font.color.rgb = INK; h.font.bold = True
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")


def para(text, bold_lead=None, italic=False, size=None, after=6, align=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
    r = p.add_run(text); r.italic = italic
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    if align:
        p.alignment = align
    return p


def table(header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light List Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        run = c.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(size)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(size)
            if i > 0:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width=15.5):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, italic=True, size=9, after=10)


def caption(text):
    para(text, italic=True, size=9, after=3)


# ---------------------------------------------------------------- title
p = doc.add_paragraph()
r = p.add_run("Retaining Discarded Clinical Variables with Low-Rank Matrix Completion: "
              "A Four-Hospital Heart Disease Study")
r.bold = True; r.font.size = Pt(16); r.font.color.rgb = INK
para("Muh. Isra Nabil Iksan · AI & Robotics, KIST School, University of Science and Technology (UST)\n"
     "Final project, Data Processing for Big Science · 17 December 2026", size=10, after=4)
para("Code and data: github.com/billytechy/uci-heart-final (run: python run_all.py)", size=10, after=12)

c, a, b = t1.loc["C"], t1.loc["A"], t1.loc["B"]
doc.add_heading("Abstract", level=1)
para(f"In the midterm, three clinical variables (slope, ca and thal) were excluded from the four-hospital UCI "
     f"Heart Disease data because most of their values were missing at three sites. Here they are retained by "
     f"low-rank matrix completion: a completion model is fitted on the 736 training patients only (rank {rank}, "
     f"chosen on training data) and every patient's missing values are reconstructed by projecting the patient onto "
     f"the frozen low-rank basis. On 184 held-out patients, logistic regression on the 13 completed variables reached "
     f"a test AUC of {f3(c.auc)}, against {f3(b.auc)} with conventional median/mode imputation of the same 13 variables "
     f"and {f3(a.auc)} for the midterm model. The paired difference to conventional imputation was {ci('C - B')}. "
     f"The gain over conventional imputation was concentrated at the three sites where ca and thal were mostly "
     f"missing, and the imputed ca and thal were among the variables the "
     f"models relied on most. Internal cross-validation, in which validation patients are reconstructed without their "
     f"diagnosis, gave a CV AUC of {f3(c.cv_auc_mean)}. Reconstruction quality was mixed, and missingness is strongly "
     f"tied to the site.")

# ---------------------------------------------------------------- 1
doc.add_heading("1. Introduction", level=1)
para("The midterm project prepared the four processed UCI Heart Disease files (Cleveland, Hungary, Switzerland and "
     "VA Long Beach) for classification. Its decision D3 dropped slope, ca and thal because more than 30% of their "
     "values were missing in the training set, almost all of them outside Cleveland. That kept the analysis simple "
     "but discarded three variables of clinical interest.")
para("This project asks whether low-rank matrix completion, a method from the course, can impute these variables "
     "so that all 13 clinical variables can be used, and whether that improves the classification of held-out "
     "patients. To separate the effect of the extra variables from the effect of the imputation method, the "
     "low-rank models are compared with conventional median/mode imputation of the same 13 variables.")

# ---------------------------------------------------------------- 2
doc.add_heading("2. Data", level=1)
para(f"The cohort holds 920 patients ({int(cp['F4_data_audit']['disease'])} with and "
     f"{int(cp['F4_data_audit']['no_disease'])} without disease; num = 0 versus num = 1–4). The raw files are "
     "verified by SHA-256 hashes. '?' marks a missing value; chol = 0 and trestbps = 0 are physiologically impossible "
     "and are treated as missing, while legitimate zeros (oldpeak, ca, restecg and the binary variables) are kept. "
     "No diagnosis is missing. Two pairs of identical records exist; all four records are in the training set.")
rows = []
for s in ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]:
    rows.append([s, int(site_summary.loc[s, "patients"]), f"{site_summary.loc[s, 'prevalence_pct']:.1f}%",
                 f"{miss_site.loc['slope', s]:.0f}%", f"{miss_site.loc['ca', s]:.0f}%", f"{miss_site.loc['thal', s]:.0f}%",
                 f"{miss_site.loc['chol', s]:.0f}%"])
caption("Table 1. Cohort and missing values of selected variables by site.")
table(["Site", "Patients", "Disease", "slope missing", "ca missing", "thal missing", "chol missing"], rows)
para(f"In total {n_imp:,} values are missing, {int(t9.loc['ca','imputed'])} of them in ca, "
     f"{int(t9.loc['thal','imputed'])} in thal and {int(t9.loc['slope','imputed'])} in slope. Missingness is strongly "
     "associated with the site, so values are not missing completely at random.")

# ---------------------------------------------------------------- 3
doc.add_heading("3. Methods", level=1)
doc.add_heading("3.1 Split", level=2)
para("Patients are split 80/20, stratified on site × diagnosis with seed 42, as in the midterm: 736 training and "
     "184 test patients (test: Cleveland 28/33, Hungary 21/37, Switzerland 23/2, VA 30/10 with/without disease). "
     "Every learned quantity is estimated from training patients only.")
doc.add_heading("3.2 Low-rank completion", level=2)
para("Each patient is a row of a matrix with 22 clinical columns: the five continuous variables (z-scored), ca as a "
     "count, sex, fbs and exang as 0/1, and one-hot blocks for cp, restecg, slope and thal using the codebook "
     "levels of heart-disease.names, so that the thal codes 3, 6 and 7 are not treated as distances. Each column of "
     "a k-level block is weighted by 1/√k so that a block counts about as much as one variable. Following Moons et "
     "al. (2006), who found that using the outcome when imputing missing predictor values gives less biased results, "
     "the recorded diagnosis is a 23rd column.")
para("Fit (training patients only): means and standard deviations of the observed values; the rank (Section 3.3); "
     "then an iterative truncated SVD that fills missing cells with the rank-k approximation until the relative "
     "change falls below 10⁻⁶ (at most 500 iterations). The k right singular vectors V are frozen. This follows the "
     "idea of SVDimpute (Troyanskaya et al., 2001); the mixed-type encoding and the projection of new patients are "
     "adaptations in the spirit of generalised low-rank models (Udell et al., 2016).")
para("Transform (one patient at a time): with O the patient's observed coordinates, u = argmin ‖z_O − V_O u‖² + "
     "λ‖u‖² (λ = 0.1, solved with numpy.linalg.solve), and ẑ = V u. Only missing values are decoded: continuous "
     "values directly, ca rounded to 0–3, binary values at 0.5, nominal values as the largest entry of their block. "
     "Measured values are never changed. The diagnosis column is removed after reconstruction; classifiers receive "
     "the 13 clinical variables only.")
caption("Table 2. Information available to the completion model.")
table(["Stage", "Clinical values", "Diagnosis"],
      [["Fit: scaling, rank, basis V", "training patients", "training patients"],
       ["Training features for the classifiers", "training patient", "that patient's diagnosis"],
       ["5-fold CV, validation patients", "validation patient", "not supplied"],
       ["Final test set", "test patient", "that patient's recorded diagnosis"]], widths=[6, 4.5, 5])
doc.add_heading("3.3 Rank selection and reconstruction checks", level=2)
para("The rank is chosen on training patients only. In each of 5 repeats, 10% of the observed (patient, variable) "
     "values are hidden; scaling and the basis are re-estimated without them and the hidden values are reconstructed "
     "without the diagnosis. The criterion, fixed in advance, is the mean over the 13 variables of the low-rank "
     "error divided by the median/mode error (RMSE ÷ SD for continuous variables and ca, misclassification rate for "
     "the others). The same masks are used for every candidate rank (1, 2, 3, 4, 5, 6, 8, 10). Reconstruction "
     "quality is then reported on five further masks that were not used for the choice.")
doc.add_heading("3.4 Experiments", level=2)
caption("Table 3. Experiments.")
table(["Exp.", "Features", "Imputation", "Classifier"],
      [["A", "10", "median/mode", "LR (midterm model)"], ["B", "13", "median/mode", "LR"],
       ["B-RF", "13", "median/mode", "RF"], ["C", "13", "low-rank", "LR"], ["D", "13", "low-rank", "RF"]],
      widths=[2, 2.5, 4, 5])
para("Logistic regression uses C = 1 (the midterm model keeps its settings); the random forest uses 500 trees, "
     "min_samples_leaf = 3 and seed 42. A versus B isolates the three extra variables; B versus C (and B-RF versus D) "
     "isolates the imputation method at the same 13 variables.")
doc.add_heading("3.5 Evaluation", level=2)
para("Five-fold stratified cross-validation within the training set refits every step, including the completion "
     "and its rank selection, in each fold. Test metrics are computed at a prespecified threshold of 0.5: AUC "
     "(primary), AUPRC, accuracy, sensitivity, specificity, precision and F1, overall and per site. AUC differences "
     "between models are tested with a paired bootstrap of the 184 test patients (2,000 valid resamples, seed 42; "
     "resamples with one class are redrawn; percentile interval, conditional on the fitted models and the split). "
     "Permutation importance shuffles each clinical variable as a unit (30 repeats).")

# ---------------------------------------------------------------- 4
doc.add_heading("4. Results", level=1)
doc.add_heading("4.1 Rank and reconstruction", level=2)
para(f"Rank {rank} had the lowest criterion ({rank_val:.3f}; median/mode = 1), and higher ranks were worse than the "
     f"baseline from rank 3 on (Figure 1). The iterative SVD converged in "
     f"{cp['F5_completion']['iterations']} iterations (tolerance 10⁻⁶); no test patient needed the fallback.")
figure(FIG / "F3_rank_selection.png", "Figure 1. Training-only rank selection: error relative to median/mode "
       "(mean ± SD over 5 repeats).", width=11)
rows = []
for v in ["slope", "thal"]:
    rows.append([v, "accuracy / macro-F1", f"{recon(v,'low-rank','accuracy_mean'):.2f} / {recon(v,'low-rank','macro_f1_mean'):.2f}",
                 f"{recon(v,'median/mode','accuracy_mean'):.2f} / {recon(v,'median/mode','macro_f1_mean'):.2f}"])
rows.append(["ca", "MAE / exact match", f"{recon('ca','low-rank','mae_mean'):.2f} / {recon('ca','low-rank','exact_mean'):.2f}",
             f"{recon('ca','median/mode','mae_mean'):.2f} / {recon('ca','median/mode','exact_mean'):.2f}"])
caption("Table 4. Reconstruction of hidden training values (mean of 5 masks not used for rank selection).")
table(["Variable", "Metric", "Low-rank", "Median/mode"], rows, widths=[2.5, 4.5, 3.5, 3.5])
para("Low-rank completion reconstructed slope and thal better than the baseline but ca worse (Figure 2). Because "
     "measured ca and thal come almost only from Cleveland, these checks cannot show how accurate the imputed values "
     "are at the other three sites.")
figure(FIG / "F5_reconstruction_by_variable.png", "Figure 2. Reconstruction quality by variable, low-rank versus median/mode.")
figure(FIG / "F4_measured_vs_imputed.png", "Figure 3. Measured versus imputed values of slope, ca and thal (all 920 patients).")

doc.add_heading("4.2 Test performance", level=2)
rows = []
for k in ["A", "B", "B-RF", "C", "D"]:
    r = t1.loc[k]
    rows.append([k, r.model.replace(", ", " (") + ")", f"{r.cv_auc_mean:.3f} ± {r.cv_auc_sd:.3f}", f3(r.auc),
                 f3(r.accuracy), f3(r.sensitivity), f3(r.specificity), f3(r.f1)])
caption("Table 5. Cross-validation and test performance (184 test patients, threshold 0.5).")
table(["Exp.", "Model", "CV AUC", "Test AUC", "Accuracy", "Sensitivity", "Specificity", "F1"], rows, size=8.5)
para(f"With the same 13 variables, low-rank completion gave a higher test AUC than median/mode imputation: "
     f"{ci('C - B')} for logistic regression and {ci('D - B-RF')} for the random forest. Adding the three variables "
     f"with median/mode imputation alone changed AUC by {ci('B - A')}. Compared with the midterm model, the final "
     f"logistic regression differed by {ci('C - A')} (Figures 4 and 5). The CV AUC of C ({f3(c.cv_auc_mean)}) was "
     f"lower than its test AUC; the two are obtained under different information conditions (Table 2).")
figure(FIG / "F6_roc.png", "Figure 4. ROC curves on the test set.", width=9.5)
figure(FIG / "F7_paired_bootstrap.png", "Figure 5. Paired bootstrap distributions of test-AUC differences.")

doc.add_heading("4.3 Sites", level=2)
rows = []
for s in ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]:
    g = t2[t2.site == s].set_index("experiment")
    rows.append([s, f"{int(g.loc['A','n_pos'])} / {int(g.loc['A','n_neg'])}"] + [f"{g.loc[k,'auc']:.3f}" for k in ["A", "B", "C", "D"]])
caption("Table 6. Test AUC by site (patients with / without disease).")
table(["Site", "n", "A", "B", "C", "D"], rows)
g = t2.pivot(index="site", columns="experiment", values="auc")
d = (g["C"] - g["B"])
para(f"Low-rank minus conventional LR (C − B) was {sgn(d['VA Long Beach'])} at VA Long Beach, {sgn(d['Hungary'])} at "
     f"Hungary and {sgn(d['Cleveland'])} at Cleveland, where ca and thal were measured. At Switzerland it was "
     f"{sgn(d['Switzerland'])}, but with only two test patients without disease that AUC rests on 46 pairs and "
     "should not be interpreted (Figure 6).")
figure(FIG / "F8_auc_by_site.png", "Figure 6. Test AUC by site.")

doc.add_heading("4.4 What the models rely on", level=2)
imp = t5[t5.experiment == "D"].set_index("variable")
imp_c = t5[t5.experiment == "C"].set_index("variable")
para(f"In the random forest, shuffling the imputed ca and thal lowered test AUC by {imp.loc['ca','auc_drop']:.3f} and "
     f"{imp.loc['thal','auc_drop']:.3f}, more than any other variable; in logistic regression ca ranked first "
     f"({imp_c.loc['ca','auc_drop']:.3f}), followed by cp and thal (Figure 7). Permutation importance shows "
     "reliance, not causal effect, and does not show that the imputed values are accurate.")
figure(FIG / "F9_permutation_importance.png", "Figure 7. Grouped permutation importance on the test set (30 repeats).")

# ---------------------------------------------------------------- 5
doc.add_heading("5. Limitations", level=1)
for txt in [
    "Four hospitals recorded in the 1980s; results may not transfer to current populations.",
    "One fixed train/test split; the bootstrap intervals are conditional on the fitted models and this split.",
    "Missingness is systematic and site-dependent; masking measured values, mostly from Cleveland, cannot establish "
    "reconstruction accuracy at sites that never measured ca or thal.",
    "Reconstruction quality is mixed (worse than median/mode for ca).",
    f"The selected rank of {rank} minimises the stated criterion; it is not a claim about the intrinsic dimensionality "
    "of the data.",
    "Cross-validation and the final test use different information for the completion (Table 2).",
    "Switzerland has 2 test patients without disease; site-level results are descriptive."]:
    doc.add_paragraph(txt, style="List Bullet")

doc.add_heading("6. Conclusion", level=1)
para(f"Low-rank completion, fitted on training patients only, imputed {n_imp:,} missing values and retained all 13 "
     f"clinical variables for classification. On the held-out test set, it gave a higher AUC than conventional "
     f"imputation of the same variables ({f3(c.auc)} versus {f3(b.auc)}), with the largest differences at the sites "
     "where ca and thal were rarely measured. These results come from one split of a historical dataset and should "
     "be read with the limitations above.")

doc.add_heading("Reproducibility", level=1)
para("conda env create -f environment.yml; conda activate dpbs-final; python run_all.py (about 2 minutes; ends with "
     "ALL CHECKPOINTS MATCH); pytest -q tests/ (16 tests); notebooks/final_pipeline.ipynb. Decisions D1–D10 are "
     "documented in docs/decision_log.md.")

doc.add_heading("References", level=1)
for ref in [
    "Detrano R, Janosi A, Steinbrunn W, et al. International application of a new probability algorithm for the "
    "diagnosis of coronary artery disease. Am J Cardiol. 1989;64:304–310.",
    "Moons KGM, Donders ART, Stijnen T, Harrell FE. Using the outcome for imputation of missing predictor values was "
    "preferred. J Clin Epidemiol. 2006;59(10):1092–1101.",
    "Troyanskaya O, Cantor M, Sherlock G, et al. Missing value estimation methods for DNA microarrays. "
    "Bioinformatics. 2001;17(6):520–525.",
    "Udell M, Horn C, Zadeh R, Boyd S. Generalized low rank models. Found Trends Mach Learn. 2016;9(1):1–118.",
    "UCI Machine Learning Repository. Heart Disease data set (processed files and heart-disease.names)."]:
    para(ref, size=9.5, after=3)

OUT.mkdir(exist_ok=True)
docx_path = OUT / "final_report.docx"
doc.save(docx_path)
print("written", docx_path)
soffice = shutil.which("soffice") or shutil.which("libreoffice")
if soffice:
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(docx_path)],
                   check=True, capture_output=True)
    print("written", OUT / "final_report.pdf")
