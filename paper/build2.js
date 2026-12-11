const fs = require("fs");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, WidthType,
  BorderStyle, Header, PageNumber, PageBreak, TabStopType, LineRuleType, HeadingLevel, PositionalTab,
  PositionalTabAlignment, PositionalTabRelativeTo, PositionalTabLeader, VerticalAlign } = D;

const TOCPAGES = fs.existsSync("/tmp/jshs/toc.json") ? JSON.parse(fs.readFileSync("/tmp/jshs/toc.json")) : {};
const FONT = "Arial", SZ = 22, DBL = 480, SGL = 240;
const FIG = "/tmp/jshs/figs/";

// inline markup: **bold**, *italic*, _{sub}, ^{sup}
function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    else if (t.startsWith("_{")) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), superScript: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const sp = (line) => ({ line, lineRule: LineRuleType.AUTO, before: 0, after: 0 });
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: sp(DBL), indent: o.noindent ? undefined : { firstLine: 720 }, alignment: o.align });
const C = (t, o = {}) => new Paragraph({ children: runs(t, o.run || {}), spacing: sp(o.line || DBL), alignment: AlignmentType.CENTER });
const H1 = (t, pb) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, bold: true })], alignment: AlignmentType.CENTER, spacing: sp(DBL), keepNext: true, pageBreakBefore: !!pb });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, bold: true })], spacing: sp(DBL), keepNext: true });
const PB = () => new Paragraph({ children: [new PageBreak()] });
function EQ(t, n) {
  return new Paragraph({ children: [new TextRun("\t"), ...runs(t), new TextRun(`\t(${n})`)], spacing: sp(DBL),
    tabStops: [{ type: TabStopType.CENTER, position: 4680 }, { type: TabStopType.RIGHT, position: 9360 }] });
}
function FIGURE(n, title, file, wIn, note) {
  const sz = require("child_process").execSync(`python3 -c "from PIL import Image;i=Image.open('${FIG + file}');print(i.width,i.height)"`).toString().trim().split(" ").map(Number);
  const w = wIn * 96, h = w * sz[1] / sz[0];
  return [
    new Paragraph({ children: [new TextRun({ text: `Figure ${n}`, bold: true })], spacing: sp(DBL), keepNext: true }),
    new Paragraph({ children: runs(title, { italics: true }), spacing: sp(DBL), keepNext: true }),
    new Paragraph({ children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file), transformation: { width: w, height: h },
      altText: { title: `Figure ${n}`, description: title, name: file } })], alignment: AlignmentType.CENTER, keepNext: true, spacing: sp(SGL) }),
    new Paragraph({ children: [new TextRun({ text: "Note. ", italics: true }), ...runs(note)], spacing: { line: SGL, before: 120, after: 240 } }),
  ];
}
const nb = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const ln = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
function TABLE(n, title, head, rows, widths, note) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, isLast) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top: isHead ? ln : nb, bottom: isHead || isLast ? ln : nb, left: nb, right: nb },
    margins: { top: 40, bottom: 40, left: 80, right: 80 }, verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ children: runs(String(t), { size: 20, bold: false }), alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: sp(SGL) })],
  });
  const trs = [new TableRow({ tableHeader: true, children: head.map((t, i) => cell(t, i, true, false)) }),
    ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, k === rows.length - 1)) }))];
  const out = [
    new Paragraph({ children: [new TextRun({ text: `Table ${n}`, bold: true })], spacing: sp(DBL), keepNext: true }),
    new Paragraph({ children: runs(title, { italics: true }), spacing: sp(DBL), keepNext: true }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: trs }),
  ];
  out.push(new Paragraph({ children: note ? [new TextRun({ text: "Note. ", italics: true }), ...runs(note)] : [], spacing: { line: SGL, before: 120, after: 240 } }));
  return out;
}
function REF(t) { return new Paragraph({ children: runs(t), spacing: { line: SGL, before: 0, after: 80 }, indent: { left: 720, hanging: 720 } }); }
function TOCLINE(t, lvl) {
  return new Paragraph({ spacing: sp(DBL), indent: { left: lvl * 480 }, tabStops: [{ type: TabStopType.RIGHT, position: 9360, leader: "dot" }],
    children: [new TextRun(t), new TextRun("\t" + String(TOCPAGES[t] || "#"))] });
}
// ------------------------------------------------------------------ CONTENT
const TITLE = "When Can a Machine-Learning Model Be Trusted? Comparing Four Model Families for Predicting the Stability of Ti_{3}(A1,A2)C_{2} MAX Phases From Small Data";
const body = [];
const add = (...x) => x.flat().forEach((e) => body.push(e));

// Title page
add(C(""), C(""), C(""), C(TITLE, { run: { bold: true } }), C(""),
  C("[Student Full Name]"), C("[School Name]"), C("[School Street Address, City, State ZIP]"), C(""),
  C("Junior Science and Humanities Symposium, [Region] Regional Symposium"), C("[Submission Date]"));

// Acknowledgements + statement
add(H1("Acknowledgements", true),
  P("I thank [Mentor Name, Title, Institution] for guidance on this project. The density functional theory (DFT) data for 505 Ti_{3}(A1,A2)C_{2} structures, the 50 descriptors and the list of 2,020 uncomputed structures were produced by [Research Group, Institution] before this project began; I did not run any DFT calculations. The Gaussian process regression settings follow Park et al. (2024). I ran all model training and analyses on the University of North Carolina at Chapel Hill Longleaf computing cluster. I wrote the comparison and analysis code with help from an AI coding assistant (Claude, Anthropic) and checked every reported number against the output files. [Add any other help received.]"),
  H1("Research Involving Human or Vertebrate Animal Subjects"),
  P("Not applicable. This project was entirely computational and involved no human subjects or non-human vertebrate animals."));

// TOC
const TOC = [["Introduction", 0], ["MAX Phases, MXenes and Thermodynamic Stability", 1], ["Machine Learning for Materials Stability", 1], ["Research Question and Hypotheses", 1],
  ["Materials and Methods", 0], ["Data Set and Descriptors", 1], ["The Four Model Families", 1], ["Accuracy Metrics", 1], ["Stress Tests", 1], ["Screening the 2,020 Uncomputed Phases", 1],
  ["Results", 0], ["Accuracy on the Fixed Test Set", 1], ["Learning Curves", 1], ["Grouped Cross-Validation and Formula Leakage", 1], ["Extrapolation to Unseen A Elements", 1],
  ["Feature Importance and Smoothness", 1], ["Can the Uncertainty Be Trusted?", 1], ["Screening Results", 1],
  ["Discussion and Conclusions", 0], ["Limitations and Future Work", 1], ["Conclusions", 1], ["References", 0]];
add(H1("Table of Contents", true), ...TOC.map(([t, l]) => TOCLINE(t, l)));

// ---------------- INTRODUCTION
add(new Paragraph({ children: runs(TITLE, { bold: true }), alignment: AlignmentType.CENTER, spacing: sp(DBL), pageBreakBefore: true }), H1("Introduction"));
add(H2("MAX Phases, MXenes and Thermodynamic Stability"),
  P("MAX phases are layered ceramics with the formula M_{n+1}AX_{n}, where M is an early transition metal, A is usually a main-group element and X is carbon or nitrogen (Barsoum, 2000). Thick, strongly bonded M–X slabs alternate with single atomic layers of the A element. This gives them a rare mix of metal-like properties (they conduct electricity and can be machined) and ceramic-like ones (they are stiff and resist heat and oxidation). More than 150 MAX phases are known, and the family keeps growing as researchers place two different elements on the same site (Sokol et al., 2019)."),
  P("MAX phases became even more important in 2011, when Naguib et al. (2011) etched the aluminum layer out of Ti_{3}AlC_{2} and obtained two-dimensional Ti_{3}C_{2} sheets. These sheets, called MXenes, are now studied for batteries, supercapacitors, catalysis and water purification (Anasori et al., 2017). Almost every MXene is made from a MAX-phase parent, so asking which new MAX phases can exist is also asking which new MXenes can be made (Frey et al., 2019). Mixing two A elements in the A layer, as in Ti_{3}(A1,A2)C_{2}, is one route to new parents, and ordered mixtures of this kind have already been synthesized (Tao et al., 2017)."),
  P("The first test of whether a compound can be made is its thermodynamic stability. Density functional theory (DFT) solves an approximate form of the quantum-mechanical equations for the electrons in a crystal and returns its energy (Kohn & Sham, 1965). From that energy one computes the formation energy per atom, Δ*H*_{f}, and compares it with the lowest energy that any mixture of competing compounds can reach at the same composition. That lowest-energy surface is the convex hull, and the distance above it is the energy above the hull:"),
  EQ("*E*_{hull} = Δ*H*_{f}(MAX) − Δ*H*_{f,hull}", 1),
  P("A compound with *E*_{hull} ≤ 0 lies on the hull and is predicted to be stable. Compounds slightly above the hull can often still be made, because most known materials sit within a few tens of meV/atom of it (Sun et al., 2016). Following the research group that produced the data, this paper counts a structure as stable or metastable when *E*_{hull} ≤ 50 meV/atom. Competing phases come from the Materials Project database (Jain et al., 2013), and DFT studies of this kind have mapped stability trends across the MAX family (Dahlqvist et al., 2010)."),
  H2("Machine Learning for Materials Stability"),
  P("The problem is scale. With 29 possible A elements, several mixing fractions and several atomic arrangements, there are tens of thousands of Ti_{3}(A1,A2)C_{2} candidates, and one DFT calculation of a large mixed cell can take hours to days of supercomputer time. Machine learning (ML) offers a shortcut: train a model on a few hundred DFT results, then predict *E*_{hull} for the rest in seconds (Schmidt et al., 2019). Park et al. (2024) showed this works for MXenes. They described each material by principal components of elemental properties plus one-hot codes for its elements, trained a Gaussian process regression (GPR) model, and used the model's own uncertainty to choose the next material to compute. This active-learning loop found 126 stable MXenes with only 480 DFT calculations. The research group that produced my data applies the same idea to Ti_{3}(A1,A2)C_{2} MAX phases."),
  P("Three known problems in materials ML apply here. First, data sets are small, and the best model type is not obvious: tree ensembles often beat neural networks on tabular data (Grinsztajn et al., 2022), while kernel methods such as GPR are often preferred for small data (Zhang & Ling, 2018). Second, random train/test splits can flatter a model. If near-copies of a test material are in the training set, the test measures interpolation, not discovery (Meredig et al., 2018; Roberts et al., 2017). Third, active learning and screening rely on the model's uncertainty, but error bars are often badly calibrated and rarely checked (Kuleshov et al., 2018; Tran et al., 2020). Bartel et al. (2020) also showed that small energy errors can flip the stable/unstable decision, which is the decision that matters."),
  H2("Research Question and Hypotheses"),
  P("This project asks: **when and why do different model families succeed or fail at predicting MAX-phase stability from small data, and can their uncertainty be trusted?** I compared four families that learn in very different ways: GPR (a smooth kernel method with built-in uncertainty), a deep ensemble of neural networks (NN), XGBoost (boosted decision trees) and a random forest (RF, averaged decision trees). I then used all four together to screen 2,020 structures that have never been computed."),
  P("I tested four hypotheses. **H1:** Smooth models (GPR and NN) will beat tree models when enough data are available, because *E*_{hull} varies smoothly with composition while trees predict in steps. **H2:** Random splits will overstate accuracy, because the same formula appears many times with different arrangements. **H3:** All models will do much worse on an A element they have never seen, and the model ranking may change. **H4:** GPR's uncertainty will be better calibrated than that of the tree and network ensembles. My contribution is not the data set or the GPR method, but the controlled comparison, the stress tests, the uncertainty checks and the four-model screen."));

// ---------------- METHODS
add(H1("Materials and Methods"));
add(...FIGURE(1, "Overview of the Project Workflow", "fig1_workflow.png", 6.3, "All models used the same data, inputs and fixed test set. PCs = principal components of elemental properties."));
add(H2("Data Set and Descriptors"),
  P("The research group started from 29 A elements (Mg, Sc, Y, Al, Si, Ga, Ge, In, Sn, As, Sb, Bi, Tl, Pb, Zn, Cd, Cu, Ag, Au, Rh, Pd, Ir, Pt, V, Cr, Mn, Fe, Co and Ni) and built 2,525 Ti_{3}(A1,A2)C_{2} structures in 2×1 and 2×2 supercells. They computed *E*_{hull} with DFT for a random 20% (505 structures), split into 465 training structures and a fixed test set of 40. The other 2,020 structures have no DFT value and form the screening set. Training values range from −76.8 to 178.5 meV/atom (mean 45.2), and 59% are stable or metastable."),
  P("Each structure is described by 50 numbers: 17 principal components (PCs) of the A elements' properties, following Park et al. (2024); 29 one-hot codes that are 1 if an A element is present; and 4 arrangement features (cell size, how unevenly the two A elements are split between layers, and the number of unlike neighbors within and between layers). Because one formula can be arranged in several ways, the 505 structures contain only 376 distinct formulas, which matters for H2."),
  H2("The Four Model Families"),
  P("**Gaussian process regression.** GPR assumes that structures with similar descriptors have similar energies; the kernel *k* sets how similar. I used the kernel of Park et al. (2024, Table 1): a constant times a Matérn kernel (ν = 1.5) with a separate length scale ℓ_{d} for each of the 50 inputs, plus white noise:"),
  EQ("*k*(**x**, **x**′) = σ_{f}^{2} (1 + √3 *r*) exp(−√3 *r*) + σ_{n}^{2} δ(**x**, **x**′),   *r* = [Σ_{d} (*x*_{d} − *x*′_{d})^{2} / ℓ_{d}^{2}]^{1/2}", 2),
  P("Predictions are a weighted sum of training energies, with weights set by kernel similarity, and the model also returns a standard deviation σ (Rasmussen & Williams, 2006). Far from all training data the prediction relaxes to the prior mean, which is 0 meV/atom here because the target was not normalized, as in the original paper. Hyperparameters were fit by maximum marginal likelihood with 40 restarts in scikit-learn (Pedregosa et al., 2011). The fitted signal scale was σ_{f} = 31.6 meV/atom and the noise 0.95 meV/atom."),
  P("**Neural-network ensemble.** A PyTorch network (Paszke et al., 2019) was tuned with 150 Optuna trials (Akiba et al., 2019) under 5-fold cross-validation: 4 hidden layers (207 neurons, shrinking by 0.75 per layer), GELU activations, dropout 0.11, AdamW (learning rate 1.05 × 10^{−3}), Huber loss and 131 epochs. Ten copies trained from different random starts form a deep ensemble (Lakshminarayanan et al., 2017); σ is their standard deviation."),
  P("**XGBoost and random forest.** XGBoost adds small decision trees one after another, each correcting the last (Chen & Guestrin, 2016). A 200-configuration search chose learning rate 0.0081, depth 3 and 5,000 trees; I later raised the cap to 20,000 with early stopping to check that the cap was not limiting accuracy. XGBoost gives no σ. The random forest averages 1,000 deep trees trained on bootstrap samples (Breiman, 2001), using 50% of features per split; σ is the spread across trees."),
  H2("Accuracy Metrics"),
  P("For *n* structures with DFT values *y*_{i} and predictions ŷ_{i}:"),
  EQ("MAE = (1/*n*) Σ |*y*_{i} − ŷ_{i}|,   RMSE = [(1/*n*) Σ (*y*_{i} − ŷ_{i})^{2}]^{1/2},   *R*^{2} = 1 − Σ (*y*_{i} − ŷ_{i})^{2} / Σ (*y*_{i} − ȳ)^{2}", 3),
  P("I also counted correct classifications (stable/metastable vs. unstable at 50 meV/atom). MAE, in meV/atom, is the main metric."),
  H2("Stress Tests"),
  P("Stress tests pooled the 505 DFT structures and kept the hyperparameters fixed, so differences come from the model family rather than extra tuning. **Learning curves:** in 3 repeats of 5-fold cross-validation, each model was trained on nested random subsets of 25 to 404 structures and scored on the same held-out fold. Fitting MAE ∝ *n*^{−b} gives a learning rate *b*. **Grouped cross-validation:** four splits from easiest to hardest: random 5-fold; grouped by formula (all arrangements of a formula held out together); grouped by A-element pair; and leave one A element out (29 folds, so that element's one-hot code is never 1 in training). The inflation factor is MAE_{grouped}/MAE_{random}. I also split the 40 test structures by whether their formula appears in training."),
  P("**Feature importance** used permutation importance (the rise in held-out error when an input is shuffled; Breiman, 2001) and SHAP values (Lundberg & Lee, 2017). **Smoothness:** for 300 pairs of training structures with the same A-element pair, I predicted *E*_{hull} at 101 points along the line between them and computed the total variation ratio (total up-and-down change divided by net change; 1.0 means smooth). I also binned errors by the steepness of the GPR surface."),
  P("**Uncertainty quality.** With standardized error *z* = (μ − *y*)/σ, an honest σ puts about 68% of |*z*| ≤ 1 and 95% ≤ 2, with root-mean-square (rms) *z* ≈ 1. The Spearman correlation ρ between σ and |error| asks whether larger σ marks larger errors. A recalibration factor was fit on random cross-validation only:"),
  EQ("*s* = [(1/*n*) Σ *z*_{i}^{2}]^{1/2},   σ_{recal} = *s* σ", 4),
  H2("Screening the 2,020 Uncomputed Phases"),
  P("Each model, trained on all 465 training structures, predicted the 2,020 uncomputed structures. For GPR, NN and RF the probability of being stable or metastable is"),
  EQ("*P*_{stable} = Φ[(50 − μ) / (*s* σ)]", 5),
  P("where Φ is the standard normal cumulative distribution. The confident shortlist required all four models to predict *E*_{hull} ≤ 50 meV/atom and the lowest *P*_{stable} to be at least 0.95. Agreement between models used Cohen's kappa, κ = (*p*_{o} − *p*_{e})/(1 − *p*_{e}), where *p*_{o} is observed and *p*_{e} chance agreement."));

// ---------------- RESULTS
add(H1("Results"));
add(H2("Accuracy on the Fixed Test Set"),
  P("On the 40 test structures, GPR and the NN ensemble were nearly tied and clearly ahead of the tree models (Table 1, Figure 2). My GPR reproduced the research group's baseline (MAE 5.1 meV/atom) within 0.2 meV/atom and classified all 40 structures correctly. The random forest was least accurate and the only model to call an unstable structure stable."));
add(...TABLE(1, "Accuracy on the Fixed 40-Structure Test Set", ["Model", "MAE (meV/atom)", "RMSE (meV/atom)", "R²", "Correct class (of 40)"],
  [["GPR", "4.97", "8.64", "0.952", "40"], ["NN ensemble", "5.31", "8.01", "0.959", "39"], ["XGBoost", "8.43", "12.17", "0.905", "39"], ["Random forest", "11.07", "15.63", "0.843", "37"]],
  [2400, 1740, 1740, 1200, 2280], "The test set holds 24 stable/metastable and 16 unstable structures."));
add(...FIGURE(2, "Predicted Versus DFT Energy Above the Hull on the Fixed Test Set", "fig2_parity.png", 4.3, "Dashed line = perfect prediction. Dotted lines mark the 50 meV/atom cutoff."));
add(H2("Learning Curves"),
  P("The best model depended on the amount of data (Figure 3). With 25 training structures GPR was the worst model (MAE 31.1 meV/atom) and the NN ensemble the best (25.0). GPR improved fastest, passing the random forest between 50 and 75 structures, XGBoost between 100 and 150, and the NN ensemble only between 300 and 404. For GPR, *b* = ln(31.1/6.93)/ln(404/25) = 1.50/2.78 = 0.54; the same calculation gives 0.44 (NN), 0.40 (XGBoost) and 0.31 (random forest)."));
add(...FIGURE(3, "Held-Out Error Versus Training-Set Size", "fig3_learning.png", 4.6, "Mean of 3 repeats × 5 folds; logarithmic x-axis. At 404 structures MAE = 6.9 (GPR), 7.4 (NN), 9.4 (XGBoost) and 12.2 (RF) meV/atom."));
add(H2("Grouped Cross-Validation and Formula Leakage"),
  P("In random folds, 40% of held-out structures had a sibling arrangement of the same formula in training. Holding out whole formulas raised every model's error by 20% to 30% (Table 2); for GPR the inflation is 8.46/6.99 = 1.21. The fixed test set shows the effect more strongly: 17 of its 40 structures share a formula with training. GPR's MAE was 2.61 meV/atom on those 17 but 6.72 on the 23 unseen formulas; likewise NN 3.13 vs. 6.92, XGBoost 4.96 vs. 11.00 and random forest 5.20 vs. 15.41. Raising the XGBoost cap to 20,000 trees changed nothing meaningful (early stopping fired at 6,381 and 8,383 trees)."));
add(...TABLE(2, "Random Versus Formula-Grouped Cross-Validation (3 Repeats × 5 Folds)", ["Model", "Random MAE", "Grouped MAE", "Inflation", "Grouped correct class"],
  [["GPR", "6.99 ± 1.14", "8.46 ± 1.18", "1.21×", "96%"], ["NN ensemble", "7.43 ± 0.83", "8.93 ± 1.47", "1.20×", "93%"], ["XGBoost", "9.51 ± 1.34", "12.29 ± 1.56", "1.29×", "92%"], ["XGBoost (retuned, 20,000-tree cap)", "9.40 ± 1.15", "12.33 ± 1.52", "1.31×", "92%"], ["Random forest", "12.28 ± 1.55", "14.98 ± 1.53", "1.22×", "89%"]],
  [3000, 1600, 1600, 1200, 1960], "MAE in meV/atom, mean ± standard deviation over folds."));
add(H2("Extrapolation to Unseen A Elements"),
  P("Harder splits hurt every model, but not equally (Figure 4). With whole A-element pairs held out, the NN ensemble (11.4 meV/atom) and GPR (11.8) were still best. With a whole A element held out, the ranking flipped: GPR became the worst model (MAE 25.5, 3.7 times its random-split error), XGBoost and the NN ensemble were best (19.2 each) and the random forest was in between (21.3). GPR was the worst model for 14 of the 29 elements and the best for only 4."));
add(...FIGURE(4, "Held-Out Error for Four Increasingly Difficult Splits", "fig4_grouped.png", 4.6, "Leave-one-A-element-out has 29 folds and 1,005 predictions (each mixed structure is held out twice)."));
add(P("Figure 5 shows why. GPR's error was small for elements whose structures are mostly stable (Ga 6.6, In 8.5 meV/atom) and very large for mostly unstable ones (Y 66.2, Cr 56.7, Fe 53.2). For yttrium the true average *E*_{hull} is 97.3 meV/atom, but GPR predicted 31.0. Across elements, the correlation between average |*E*_{hull}| and GPR error was *r* = 0.84: for an unseen element, GPR's predictions shrink toward its prior mean of 0. Equation 2 explains the mechanism. A one-hot code that is always 0 in training teaches the model nothing about its length scale; when it becomes 1 at test time, the new structure looks far from all training data. With ℓ = 1, one unit of distance multiplies the kernel by (1 + √3)e^{−√3} = 0.48, roughly halving the pull of the training data. The result is a bias of −17.0 meV/atom for GPR versus −0.1 for the NN ensemble. GPR therefore wrongly called 256 of 1,005 held-out structures stable, compared with 89 to 106 for the other models, and its class accuracy fell to 73% (others 81% to 85%)."));
add(...FIGURE(5, "Leave-One-A-Element-Out Results", "fig5_loeo.png", 5.6, "(a) MAE for each held-out element, sorted by GPR error. (b) Average true vs. predicted *E*_{hull} per held-out element; GPR falls far below the diagonal for high-energy elements."));
add(H2("Feature Importance and Smoothness"),
  P("Permutation importance and SHAP agreed: in all four models the top inputs were PC1, PC3 and PC4. Shuffling all 29 one-hot codes together raised the error by 4.4 to 19.1 meV/atom, but shuffling the 4 arrangement features raised it by only 0.1 to 1.0, so composition matters far more than arrangement, which explains why seen formulas were easy. Built-in importances were misleading: GPR's inverse length scales ranked the Bi code first only because its length scale hit the fitting bound, and they correlated with permutation rankings at only ρ = 0.19 to 0.28."),
  P("Along the interpolation paths, GPR and the NN gave smooth curves (total variation ratio 1.00, largest single step 1.2% of the change), while the random forest and XGBoost gave staircases (ratios 1.22 and 1.57, largest step 11%). But errors were not concentrated where the surface is steep: every model's largest errors were in the flattest quarter of structures (GPR 9.3, RF 14.4 meV/atom) and its smallest in the steepest (GPR 4.7, RF 9.4), and the RF–GPR gap was similar (4.7 to 7.2 meV/atom) in every quarter. The smoothness evidence is therefore real but modest."),
  H2("Can the Uncertainty Be Trusted?"),
  P("Only GPR's σ was roughly calibrated (Table 3, Figure 6). In random cross-validation its 1σ and 2σ intervals covered 73.5% and 93.1% of true values (ideal 68% and 95%). The NN ensemble was badly overconfident (33.7% within 1σ, rms *z* 4.37), and the random forest was underconfident (90.3% within 1σ, rms *z* 0.63)."));
add(...TABLE(3, "Uncertainty Quality Before Recalibration", ["Model and split", "MAE", "Mean σ", "Within 1σ (ideal 68%)", "Within 2σ (ideal 95%)", "rms z (ideal 1)", "ρ(σ, |error|)"],
  [["GPR, random CV", "6.4", "7.8", "73.5%", "93.1%", "1.28", "0.52"], ["NN, random CV", "7.2", "3.0", "33.7%", "53.3%", "4.37", "0.20"], ["RF, random CV", "12.0", "23.1", "90.3%", "99.2%", "0.63", "0.55"],
   ["GPR, leave-one-A-out", "25.5", "27.4", "64.8%", "87.1%", "1.28", "0.24"], ["NN, leave-one-A-out", "19.2", "3.5", "12.8%", "25.4%", "11.66", "0.10"], ["RF, leave-one-A-out", "21.3", "29.5", "75.8%", "96.5%", "0.93", "0.32"]],
  [2280, 760, 900, 1380, 1380, 1180, 1480], "MAE and σ in meV/atom. XGBoost gives no σ. On the fixed test set GPR covered 85.0% within 1σ and the NN 45.0%."));
add(P("Recalibration (Equation 4) fixed the scale but not the ranking. The factors were *s* = 1.31 (GPR), 4.41 (NN) and 0.63 (RF), and after recalibration every model's rms *z* on random cross-validation was 0.97 to 1.01. On held-out elements, however, the recalibrated NN still covered only 50.8% within 1σ, because its errors grew far more than its σ. GPR's σ stayed honest on average (64.8% within 1σ) but stopped ranking errors (ρ = 0.24): for every held-out element its σ sat near 27 meV/atom, close to its prior scale of 31.6. GPR knew that it did not know, but not which guesses were worst."));
add(...FIGURE(6, "Calibration Curves for Models That Report Uncertainty", "fig6_calibration.png", 5.0, "A calibrated model follows the diagonal; curves below it are overconfident. Raw σ."));
add(H2("Screening Results"),
  P("On the 2,020 uncomputed structures the models agreed closely: each called 1,152 (GPR) to 1,164 (NN) stable or metastable, and pairs agreed on the class for 91.7% to 96.8% of structures (κ = 0.83 to 0.94). For example, GPR called 57.0% stable and the NN 57.6%, so *p*_{e} = 0.570 × 0.576 + 0.430 × 0.424 = 0.511, and with *p*_{o} = 0.968, κ = (0.968 − 0.511)/(1 − 0.511) = 0.935. All four models agreed on 1,073 stable structures, and 738 of these (247 formulas) passed *P*_{stable} ≥ 0.95 to form the confident shortlist (Table 4, Figure 7); 224 have a consensus *E*_{hull} ≤ 0."),
  P("For the top candidate, Ti_{3}Zn_{0.5}Bi_{0.5}C_{2}, the NN predicts μ = −64.8 meV/atom with raw σ = 13.3, giving *z* = (50 + 64.8)/13.3 = 8.66 and *P*_{stable} ≈ 1.000. With σ_{recal} = 4.41 × 13.3 = 58.5, *z* = 1.96 and *P*_{stable} = 0.975, a more honest statement."));
add(...TABLE(4, "Top 10 Formulas on the Confident Shortlist", ["Formula", "GPR", "RF", "XGB", "NN", "Consensus", "Spread", "Min *P*_{stable}"],
  [["Ti_{3}Zn_{0.5}Bi_{0.5}C_{2}", "−75.9", "−65.5", "−73.3", "−64.8", "−69.9", "5.6", "0.98"], ["Ti_{3}Zn_{0.75}Bi_{0.25}C_{2}", "−69.9", "−37.0", "−47.6", "−67.1", "−55.4", "15.8", "0.97"],
   ["Ti_{3}Zn_{0.25}Bi_{0.75}C_{2}", "−43.3", "−37.1", "−46.6", "−44.2", "−42.8", "4.0", "0.97"], ["Ti_{3}Mg_{0.5}Bi_{0.5}C_{2}", "−24.3", "−19.1", "−24.0", "−39.6", "−26.8", "8.9", "0.99"],
   ["Ti_{3}Sb_{0.25}Au_{0.75}C_{2}", "−28.8", "−18.6", "−27.9", "−25.1", "−25.1", "4.6", "1.00"], ["Ti_{3}Pb_{0.75}Au_{0.25}C_{2}", "−26.2", "−20.8", "−24.9", "−23.3", "−23.8", "2.3", "1.00"],
   ["Ti_{3}Pb_{0.5}Au_{0.5}C_{2}", "−25.4", "−21.7", "−23.1", "−24.7", "−23.7", "1.6", "1.00"], ["Ti_{3}Mg_{0.5}Pb_{0.5}C_{2}", "−26.7", "−3.3", "−21.9", "−30.6", "−20.6", "12.1", "0.99"],
   ["Ti_{3}Mg_{0.25}Pb_{0.75}C_{2}", "−27.9", "−0.8", "−28.1", "−24.7", "−20.4", "13.2", "1.00"], ["Ti_{3}Zn_{0.5}As_{0.5}C_{2}", "−21.2", "−3.2", "−27.2", "−26.6", "−19.6", "11.2", "0.99"]],
  [2400, 900, 900, 900, 900, 1200, 900, 1160], "Predicted *E*_{hull} (meV/atom) for the lowest-energy arrangement of each formula. Spread = standard deviation of the four predictions."));
add(...FIGURE(7, "Four-Model Consensus Screen of 2,020 Uncomputed Structures", "fig7_screen.png", 4.6, "Dashed line = 50 meV/atom cutoff. Orange = models disagree; outlined = confident shortlist."));
add(P("The models disagreed on 200 structures, and 146 of these (73%) contain one of the eight hardest-to-extrapolate elements (Y, Cr, Fe, Co, Mn, V, Sc, As), although these elements appear in 53% of all screened structures and only 9% of the shortlist. The models' own σ tracked this disagreement only partly (ρ = 0.47 to 0.69)."));

// ---------------- DISCUSSION
add(H1("Discussion and Conclusions"),
  P("**H1 was supported, with a condition.** With the full training set, GPR and the NN ensemble were 30% to 55% more accurate than the tree models on every interpolation test and gave smooth predictions where trees gave steps. But below about 300 structures the NN beat GPR, and below about 75 even the random forest did. GPR must learn 50 length scales from the data, so it needs a few hundred examples before its fast learning rate (*b* = 0.54) pays off. Active learning that starts from a few dozen DFT results may do better with an NN ensemble first and GPR later. The smoothness explanation is only modestly supported."),
  P("**H2 was supported.** Random splits let models find a sibling arrangement 40% of the time, and grouping by formula raised errors by 20% to 30%; on the fixed test set, unseen formulas had 2 to 3 times the error of seen ones. Because arrangement barely changes the energy, fair reports should use grouped splits."),
  P("**H3 was supported, and the ranking flipped.** Every model's error at least doubled for an unseen A element, and the best interpolator, GPR, became the worst extrapolator. With an unnormalized target, GPR falls back toward 0 meV/atom far from its data, which makes unstable elements look stable. Normalizing the target (so the prior mean is the training mean, about 45 meV/atom) or adding element descriptors that vary smoothly between elements should reduce the problem."),
  P("**H4 was mostly supported.** Only GPR's σ was calibrated without correction. The NN deep ensemble was overconfident by about 4.4 times, likely because ten networks trained on the same data make similar mistakes. One scale factor fixed calibration for familiar chemistry but not for new elements, where every σ lost most of its ability to rank errors. Choosing the next DFT calculation by highest σ, as in Park et al. (2024), is therefore reliable inside the known chemical space but can mislead outside it. Disagreement between model families is a simple extra safeguard, because it was highest exactly where extrapolation was hardest."),
  H2("Limitations and Future Work"),
  P("The data set is small, so differences of about 1 meV/atom are within fold-to-fold noise; DFT values carry their own errors; and PCs mix several elemental properties, so they cannot be read as single physical causes. Most importantly, none of the 2,020 screening predictions has been checked with DFT, so the shortlist is a set of predictions, not discoveries. The next step is to close the loop: I prepared, but have not used, a list of 40 structures (17 formulas) where the models disagree most, with predictions frozen before any new DFT values exist. Computing them would show which model is right in the hardest cases. Retraining GPR with a normalized target is another clear next step."),
  H2("Conclusions"),
  P("No model family was best everywhere. GPR was the most accurate and best calibrated for interpolation once a few hundred structures were available, but the worst for unseen A elements. The NN ensemble learned fastest and extrapolated best, but was about four times too confident. Used together, the four models produced a confident shortlist of 738 structures (247 formulas) and a list of disputed structures for the next DFT calculations. In small-data materials discovery, how a model is tested and whether its uncertainty is honest matter as much as its headline accuracy."));

// ---------------- REFERENCES
add(H1("References", true));
[
  "Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701",
  "Anasori, B., Lukatskaya, M. R., & Gogotsi, Y. (2017). 2D metal carbides and nitrides (MXenes) for energy storage. *Nature Reviews Materials, 2*(2), Article 16098. https://doi.org/10.1038/natrevmats.2016.98",
  "Barsoum, M. W. (2000). The M_{N+1}AX_{N} phases: A new class of solids; thermodynamically stable nanolaminates. *Progress in Solid State Chemistry, 28*(1–4), 201–281. https://doi.org/10.1016/S0079-6786(00)00006-6",
  "Bartel, C. J., Trewartha, A., Wang, Q., Dunn, A., Jain, A., & Ceder, G. (2020). A critical examination of compound stability predictions from machine-learned formation energies. *npj Computational Materials, 6*, Article 97. https://doi.org/10.1038/s41524-020-00362-y",
  "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324",
  "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785",
  "Dahlqvist, M., Alling, B., & Rosén, J. (2010). Stability trends of MAX phases from first principles. *Physical Review B, 81*(22), Article 220102. https://doi.org/10.1103/PhysRevB.81.220102",
  "Frey, N. C., Wang, J., Vega Bellido, G. I., Anasori, B., Gogotsi, Y., & Shenoy, V. B. (2019). Prediction of synthesis of 2D metal carbides and nitrides (MXenes) and their precursors with positive and unlabeled machine learning. *ACS Nano, 13*(3), 3031–3041. https://doi.org/10.1021/acsnano.8b08014",
  "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems, 35*, 507–520.",
  "Jain, A., Ong, S. P., Hautier, G., Chen, W., Richards, W. D., Dacek, S., Cholia, S., Gunter, D., Skinner, D., Ceder, G., & Persson, K. A. (2013). Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Materials, 1*(1), Article 011002. https://doi.org/10.1063/1.4812323",
  "Kohn, W., & Sham, L. J. (1965). Self-consistent equations including exchange and correlation effects. *Physical Review, 140*(4A), A1133–A1138. https://doi.org/10.1103/PhysRev.140.A1133",
  "Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. In *Proceedings of the 35th International Conference on Machine Learning* (pp. 2796–2804). PMLR.",
  "Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *Advances in Neural Information Processing Systems, 30*, 6402–6413.",
  "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774.",
  "Meredig, B., Antono, E., Church, C., Hutchinson, M., Ling, J., Paradiso, S., Blaiszik, B., Foster, I., Gibbons, B., Hattrick-Simpers, J., Mehta, A., & Ward, L. (2018). Can machine learning identify the next high-temperature superconductor? Examining extrapolation performance for materials discovery. *Molecular Systems Design & Engineering, 3*(5), 819–825. https://doi.org/10.1039/C8ME00012C",
  "Naguib, M., Kurtoglu, M., Presser, V., Lu, J., Niu, J., Heon, M., Hultman, L., Gogotsi, Y., & Barsoum, M. W. (2011). Two-dimensional nanocrystals produced by exfoliation of Ti_{3}AlC_{2}. *Advanced Materials, 23*(37), 4248–4253. https://doi.org/10.1002/adma.201102306",
  "Park, J., Lee, J., Lee, J., Min, K., Park, H., & Lee, S. (2024). Active learning framework for expediting the search of thermodynamically stable MXenes in the extensive chemical space. *ACS Nano, 18*(43), 29678–29688. https://doi.org/10.1021/acsnano.4c08621",
  "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., . . . Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*, 8024–8035.",
  "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.",
  "Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian processes for machine learning*. MIT Press.",
  "Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881",
  "Schmidt, J., Marques, M. R. G., Botti, S., & Marques, M. A. L. (2019). Recent advances and applications of machine learning in solid-state materials science. *npj Computational Materials, 5*, Article 83. https://doi.org/10.1038/s41524-019-0221-0",
  "Sokol, M., Natu, V., Kota, S., & Barsoum, M. W. (2019). On the chemical diversity of the MAX phases. *Trends in Chemistry, 1*(2), 210–223. https://doi.org/10.1016/j.trechm.2019.02.016",
  "Sun, W., Dacek, S. T., Ong, S. P., Hautier, G., Jain, A., Richards, W. D., Gamst, A. C., Persson, K. A., & Ceder, G. (2016). The thermodynamic scale of inorganic crystalline metastability. *Science Advances, 2*(11), Article e1600225. https://doi.org/10.1126/sciadv.1600225",
  "Tao, Q., Dahlqvist, M., Lu, J., Kota, S., Meshkian, R., Halim, J., Palisaitis, J., Hultman, L., Barsoum, M. W., Persson, P. O. Å., & Rosen, J. (2017). Two-dimensional Mo_{1.33}C MXene with divacancy ordering prepared from parent 3D laminate with in-plane chemical ordering. *Nature Communications, 8*, Article 14949. https://doi.org/10.1038/ncomms14949",
  "Tran, K., Neiswanger, W., Yoon, J., Zhang, Q., Xing, E., & Ulissi, Z. W. (2020). Methods for comparing uncertainty quantifications for material property predictions. *Machine Learning: Science and Technology, 1*(2), Article 025006. https://doi.org/10.1088/2632-2153/ab7e1a",
  "Zhang, Y., & Ling, C. (2018). A strategy to apply machine learning to small datasets in materials science. *npj Computational Materials, 4*, Article 25. https://doi.org/10.1038/s41524-018-0081-z",
].forEach((r) => add(REF(r)));

// ------------------------------------------------------------------ DOCUMENT
const doc = new Document({
  creator: "Student", title: "JSHS Research Paper",
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: SZ, bold: true, color: "000000" }, paragraph: { spacing: { before: 0, after: 0, line: DBL }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: SZ, bold: true, color: "000000" }, paragraph: { spacing: { before: 0, after: 0, line: DBL }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 720 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SZ })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("/tmp/jshs/JSHS_Research_Paper.docx", b); console.log("written"); });
