from fpdf import FPDF

class Report(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 9)
        self.cell(0, 7, 'Part B Report: Locally Linear SVM  |  230087', align='C', new_x="LMARGIN", new_y="NEXT")
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)
    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', align='C')
    def section_title(self, title):
        self.set_font('Helvetica', 'B', 12)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
    def subsection_title(self, title):
        self.set_font('Helvetica', 'B', 10)
        self.cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
    def body(self, text):
        self.set_font('Helvetica', '', 9.5)
        self.multi_cell(0, 4.5, text)
        self.ln(2)
    def table_row(self, cols, bold=False, widths=None):
        if widths is None:
            widths = [190 / len(cols)] * len(cols)
        style = 'B' if bold else ''
        self.set_font('Helvetica', style, 9)
        for i, col in enumerate(cols):
            self.cell(widths[i], 5.5, str(col), border=1, align='C')
        self.ln()

pdf = Report()
pdf.set_auto_page_break(auto=True, margin=18)

# ============ TITLE ============
pdf.add_page()
pdf.set_font('Helvetica', 'B', 15)
pdf.cell(0, 10, 'Part B Report: Locally Linear Support Vector Machines', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.set_font('Helvetica', '', 10)
pdf.cell(0, 6, 'Ladicky & Torr, ICML 2011  |  Roll No: 230087', align='C', new_x="LMARGIN", new_y="NEXT")
pdf.ln(6)

# ============ 1. PAPER SUMMARY ============
pdf.section_title("1. Paper Summary")
pdf.body(
    "The binary classification problem is central to machine learning. Linear SVMs solve it efficiently "
    "using stochastic gradient descent (SGD) in the primal, converging in one or a few passes. However, "
    "many problems are not linearly separable -- on MNIST, a linear SVM reaches only 12% error (Table 1). "
    "Kernel SVMs (e.g. RBF) overcome this by mapping data into a high-dimensional feature space, but at a "
    "steep cost: their solution is expressed in terms of support vectors, whose count grows linearly with "
    "training data. This makes training super-linear (LibSVM: 17,500 s on MNIST) and prediction expensive "
    "(46 ms per sample)."
)
pdf.body(
    "Locally Linear SVM (LL-SVM) bridges this gap by combining manifold learning with max-margin "
    "classification. The key insight is that if data lies on a lower-dimensional manifold, any smooth "
    "decision boundary can be approximated by local linear classifiers centered at anchor points. The "
    "method: (1) uses k-means to obtain m anchor points (Section 2), (2) computes a sparse local coding "
    "gamma(x) for each point based on inverse Euclidean distances to k nearest anchors, with sum(gamma)=1 "
    "(Eq. 1), and (3) defines a classifier H(x) = gamma(x)^T W x + gamma(x)^T b, where W is m x n and "
    "b is m-dimensional (Eq. 8). Each row of W is the weight vector for one anchor's local linear SVM; the "
    "local coding blends these into a smooth nonlinear boundary."
)
pdf.body(
    "Training uses SGD in the primal (Algorithm 1, Eq. 11-13), with convergence guarantees identical to "
    "linear SVM. Because gamma(x) is sparse (k non-zeros), each update touches only k rows of W. On MNIST, "
    "LL-SVM achieves 1.85% error -- close to RBF kernel SVM's 1.36% -- while training 50-3000x faster "
    "(81.7 s vs 17,500 s) and predicting ~100x faster (470 us vs 46 ms per point)."
)

# ============ 2. REPRODUCTION SETUP ============
pdf.section_title("2. Reproduction Setup")
pdf.subsection_title("Dataset")
pdf.body(
    "We selected sklearn.datasets.make_moons (600 samples, 2 features, noise=0.20), split 75/25 into 450 "
    "train and 150 test with stratified sampling. This dataset mirrors the 'banana function' from the "
    "paper's Figure 1 -- two interleaving crescents that are clearly not linearly separable. Labels were "
    "converted to {-1, +1} (Eq. 4). Features were standardized with StandardScaler, since the local coding "
    "uses Euclidean distances to anchors."
)
pdf.subsection_title("Implementation")
pdf.body(
    "We implemented the full LL-SVM pipeline in NumPy: (1) 15 anchor points via KMeans (Section 2), "
    "(2) inverse-distance local coding with k=5 nearest anchors, normalized to sum=1 (Eq. 1), "
    "(3) classifier H(x) = gamma^T W x + gamma^T b with W in R^{15x2}, b in R^{15} (Eq. 8), "
    "(4) SGD training with learning rate eta_t = 1/(lambda*(t+t0)), lambda=0.001, t0=10 (Eq. 11-12), "
    "regularization W *= (1 - skip/(t+t0)) every 100 steps (Eq. 13), 20 epochs total. "
    "Two baselines: LinearSVC and SVC(kernel='rbf'). All seeds fixed to 42."
)

# ============ 3. RESULT VS PAPER ============
pdf.section_title("3. Reproduction Result vs Paper")
pdf.subsection_title("Achieved results (make_moons, 150 test samples)")
w = [60, 45, 45]
pdf.table_row(['Method', 'Test Accuracy', 'Test Error'], bold=True, widths=w)
pdf.table_row(['Linear SVM', '86.67%', '13.33%'], widths=w)
pdf.table_row(['LL-SVM (ours)', '96.00%', '4.00%'], widths=w)
pdf.table_row(['RBF Kernel SVM', '94.67%', '5.33%'], widths=w)
pdf.ln(2)
pdf.body(
    "LL-SVM outperforms the linear SVM by +9.33 percentage points and slightly outperforms the RBF SVM. "
    "Per-class metrics are balanced: precision 0.97/0.95, recall 0.95/0.97 for class -1/+1 (macro F1=0.96)."
)

pdf.subsection_title("Paper results (MNIST, Table 1)")
w2 = [80, 40]
pdf.table_row(['Method', 'Test Error'], bold=True, widths=w2)
pdf.table_row(['Linear SVM', '12.00%'], widths=w2)
pdf.table_row(['LL-SVM (100 anchors)', '1.85%'], widths=w2)
pdf.table_row(['LibSVM RBF', '1.36%'], widths=w2)
pdf.ln(2)

pdf.subsection_title("Why results differ")
pdf.body(
    "The absolute numbers are not directly comparable because we use 2D toy moons (450 train) vs 784-d "
    "MNIST (40,000 train). However, the relative ordering matches the paper: linear SVM worst, LL-SVM "
    "dramatically improves, RBF SVM in the same ballpark. Our dataset is simpler so fewer anchors (15 vs "
    "100) suffice. The decision boundary visualization closely resembles Figure 1 of the paper, with a "
    "smooth nonlinear curve separating the crescents and anchor points (black stars) distributed throughout "
    "the data. The fact that LL-SVM slightly beats RBF SVM on our data suggests the locally-linear "
    "inductive bias is well matched to smooth manifold-like boundaries."
)

# ============ 4. ABLATION ============
pdf.section_title("4. Ablation Findings")
pdf.subsection_title("Component 1: Number of anchor points (m)")
pdf.body(
    "With m=1 the local coding gamma(x)=[1] for all points, reducing LL-SVM to a standard linear SVM "
    "(Section 3.1). We swept m in {1, 3, 5, 10, 15, 25, 40}:"
)
w3 = [190/7]*7
pdf.table_row(['m=1','m=3','m=5','m=10','m=15','m=25','m=40'], bold=True, widths=w3)
pdf.table_row(['86.7%','90.0%','93.3%','96.7%','96.0%','95.3%','96.7%'], widths=w3)
pdf.ln(2)
pdf.body(
    "At m=1, accuracy is exactly 86.7% -- identical to linear SVM, confirming equivalence. Performance "
    "rises sharply with more anchors, peaking around m=10-15, then plateaus. This directly mirrors the "
    "paper's Figure 2 (MNIST saturating at ~100 anchors). Saturation happens earlier on our data (m~10) "
    "because the 2D manifold is far simpler. A slight dip at m=25 suggests mild overfitting, though it "
    "recovers at m=40."
)

pdf.subsection_title("Component 2: Local coding scheme")
pdf.body(
    "The paper uses inverse Euclidean distance weighting (Section 2). We compared to uniform weighting "
    "(all k nearest anchors get weight 1/k), holding m=15 and all else constant:"
)
w4 = [70, 50]
pdf.table_row(['Coding Scheme', 'Test Accuracy'], bold=True, widths=w4)
pdf.table_row(['Inverse-distance', '96.0%'], widths=w4)
pdf.table_row(['Uniform', '92.7%'], widths=w4)
pdf.ln(2)
pdf.body(
    "Inverse-distance coding outperforms uniform by 3.3 points. It concentrates weight on the nearest "
    "anchor, so the decision is dominated by the most relevant local model, producing smoother transitions. "
    "Uniform coding blurs all k anchors equally, mixing conflicting local classifiers in equidistant "
    "regions. On higher-dimensional data with complex geometry, this gap would likely be larger."
)

# ============ 5. FAILURE MODE ============
pdf.section_title("5. Failure Mode")
pdf.subsection_title("Scenario: small noisy dataset")
pdf.body(
    "We created a failure dataset: 80 samples from make_moons with noise=0.45 (vs 600 samples, noise=0.20 "
    "in the normal case), trained with 25 anchors (~1 anchor per 2 training points)."
)
w5 = [55, 40, 40, 40]
pdf.table_row(['Dataset', 'Linear SVM', 'LL-SVM', 'RBF SVM'], bold=True, widths=w5)
pdf.table_row(['Normal (600, n=0.20)', '86.7%', '96.0%', '94.7%'], widths=w5)
pdf.table_row(['Failure (80, n=0.45)', '83.3%', '75.0%', '79.2%'], widths=w5)
pdf.ln(2)

pdf.subsection_title("Connection to assumptions")
pdf.body(
    "LL-SVM drops to 75.0% -- a 21-point drop and 8.3 points worse than linear SVM. This violates three "
    "assumptions from Task 1.2: (1) Manifold structure (Assumption 1): noise=0.45 destroys the crescent "
    "structure, making local codings unreliable since x ~ sum(gamma_v * v) no longer holds. "
    "(2) Smooth boundary (Assumption 2): heavy class overlap makes the true boundary irregular and "
    "ill-defined, so smooth local-linear pieces cannot fit it. "
    "(3) Sufficient data (Assumption 3): 25 anchors with ~56 training points means ~2 points per anchor, "
    "badly underdetermining the 25x2=50 parameters in W. The linear SVM with only 3 parameters is far more "
    "parsimonious. The paper acknowledges this: Table 2 notes LL-SVM 'requires more data to compete'."
)
pdf.body(
    "Suggested fix: adaptively select m based on training set size (e.g. m <= sqrt(n)) and use "
    "cross-validation to jointly tune m, k, and lambda."
)

# ============ 6. REFLECTION ============
pdf.section_title("6. Reflection")
pdf.subsection_title("What was difficult")
pdf.body(
    "Getting the SGD update dimensions correct was the trickiest detail. The gradient of gamma^T W x with "
    "respect to W is the outer product gamma * x^T, shape m x n. Initially using np.outer(x, gamma) gave "
    "shape n x m -- silently wrong due to NumPy broadcasting. Debugging required rederiving the gradient "
    "from Eq. 8. Tuning hyperparameters (lambda, t0, skip) for a 2D toy problem was also non-trivial since "
    "the paper's values are calibrated for MNIST-scale data."
)
pdf.subsection_title("What surprised me")
pdf.body(
    "The anchor count ablation was the most illuminating result. Going from m=1 (86.7%) to m=10 (96.7%) -- "
    "a 10-point jump driven entirely by adding local structure -- makes the mechanism viscerally clear. The "
    "2D decision boundary plots show this transition in a way the paper's error tables cannot. It also "
    "surprised me that LL-SVM slightly beat RBF SVM (96.0% vs 94.7%), suggesting the locally-linear "
    "inductive bias is well matched to smooth boundaries. The failure mode was equally striking: LL-SVM "
    "(75.0%) falling below linear SVM (83.3%) on tiny noisy data highlights sensitivity to its assumptions."
)
pdf.subsection_title("What I would do with more time")
pdf.body(
    "First, run on MNIST with 100 anchors and 8 neighbors to compare directly with Table 1 (1.85% error). "
    "Second, implement the finite-kernel extension from Section 3.2: replacing W*x with W*Phi(x) for an "
    "explicit kernel map, which improved Caltech-101 from 66.9% to 70.1%. Third, explore LLE-style or "
    "locality-constrained codings (Roweis & Saul, Wang et al.) beyond inverse-distance. Finally, plot "
    "training time vs dataset size to verify the paper's linear complexity claim."
)

pdf.output('report.pdf')
print("report.pdf generated successfully")
