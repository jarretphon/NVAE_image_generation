"""Insert verified evaluation results into the team's report draft."""
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
summary=ROOT/"evaluation/results/summary"
rows=list(csv.DictReader((summary/"metrics.csv").open()))
if len(rows)!=32:
    raise ValueError("Expected all 32 scored settings before updating the report")
report=ROOT/"report"
for name in ["samples_grid.png","crop_comparison.png"]:
    shutil.copyfile(summary/name,report/"figures"/name)
shutil.copyfile(summary/"metrics_rows.tex",report/"metrics_rows.tex")
p=report/"report.tex"
s=p.read_text()
a=s.index("Table\\ref") if "Table\\ref" in s else s.index("Table~\\ref{tab:metrics} reports")
b=s.index("\\begin{figure}[H]",a)
s=s[:a]+r"""Table~\ref{tab:metrics} reports all checkpoint and temperature settings.
Each row uses 1,000 generated samples and 155 matching test images.
The KID spread is the standard deviation across subsets and the IS spread
is the standard deviation across splits.

\begin{longtable}{lrrrrr}
\caption{Unconditional generation. KID is multiplied by $10^3$.}\label{tab:metrics}\\
\toprule
Run & $T$ & $N$ & FID $\downarrow$ & KID $\downarrow$ & IS $\uparrow$ \\
\midrule
\endfirsthead
\toprule
Run & $T$ & $N$ & FID $\downarrow$ & KID $\downarrow$ & IS $\uparrow$ \\
\midrule
\endhead
\input{metrics_rows.tex}
\bottomrule
\end{longtable}

"""+s[b:]
if r"\usepackage{longtable}" not in s:
    s=s.replace(r"\usepackage{booktabs}",r"\usepackage{booktabs}"+"\n"+r"\usepackage{longtable}")
# Expand generated rows before TeX alignment processing.
s=s.replace(r"\input{metrics_rows.tex}", (summary/"metrics_rows.tex").read_text())
a=s.index("Figure~\\ref{fig:samples} shows")
b=s.index("\\begin{figure}[H]",a)
s=s[:a]+r"""Figure~\ref{fig:samples} shows the first 20 generated draws from the
crop-augmented large model at $T=0.7$, using the fixed sampling seed.
Many objects have vehicle-like outlines, while their category identity is
often ambiguous.

"""+s[b:]
s=s.replace(r"Unconditional NVAE samples on SYSU-Shape at $t=\fillin{}$."+"\n  "+r"\fillin{Random, not cherry-picked.}",
            r"First 20 draws from large\_edge\_aug at $T=0.7$.")
# Keep the crop effect descriptive because there is one trained model per condition.
pairs=[]
for t in [.6,.7,.8,1.]:
    x=next(r for r in rows if r["run"]=="large_edge" and float(r["temperature"])==t)
    y=next(r for r in rows if r["run"]=="large_edge_aug" and float(r["temperature"])==t)
    pairs.append((t,1000*float(x["kid_mean"]),1000*float(y["kid_mean"])))
text="The matched crop comparison gives KID ($\\times10^3$) of "
text+=", ".join(f"{x:.2f} versus {y:.2f} at $T={t:g}$" for t,x,y in pairs)
text+=" for the original and augmented checkpoints, respectively. "
text+="These are descriptive differences from one trained checkpoint per condition and one sampling seed. "
text+="The small test reference and subset variability limit fine rankings.\n\n"
text+=r"""\textbf{Effect of temperature and model capacity.} For the two edge-padded
large checkpoints, $T=0.7$ gives the lowest observed FID and KID among the
four temperatures tested. Increasing the temperature to 1.0 raises both
distances. IS varies less consistently, so the three metrics should be
interpreted together. At $T=0.7$, increasing capacity from the two-scale
edge model to the three-scale edge model reduces FID from 194.96 to 176.76
and KID ($\times10^3$) from 138.45 to 99.53. The corresponding comparison
under constant padding also favors the larger model.

\textbf{Reference checks and comparisons.} Real-versus-real checks use
disjoint validation and test identities. For edge padding at $64\times64$,
FID is 105.09 and KID ($\times10^3$) is $-0.26\pm1.10$.
The small negative KID is possible for its unbiased estimator.
The nonzero real-versus-real FID illustrates the effect of the small
reference sets. Its value supplies context because this check uses 154
real samples, while each generated set contains 1,000 images.
Resolution and padding alter the reference distribution. We therefore
interpret the 32-pixel and differently padded results within their own
evaluation settings and emphasize comparisons sharing a reference set.
All reported temperatures were evaluated on the test set. The lowest
observed score is descriptive and would require separate validation-based
selection and a fresh test evaluation to support an unbiased claim about
a selected operating temperature.

\textbf{Evaluation limitations.} Each condition uses one trained checkpoint
and one sampling seed. The reported standard deviations describe KID
subsets or IS splits. Additional training and sampling seeds would be
needed to estimate the variability of the crop effect across repetitions.
Inception predictions use ImageNet classes, so IS alone cannot establish
coverage of the five SYSU categories. Category coverage and memorization
are addressed by the separate analysis in Section~\ref{sec:coverage}.

"""

start=s.find("The matched crop comparison gives KID")
if start >= 0:
    end=s.index(r"\subsection{Qualitative Results}", start)
    s=s[:start]+s[end:]
s=s.replace(r"\subsection{Qualitative Results}",text+r"\subsection{Qualitative Results}")
p.write_text(s)
# Compile into a temporary build directory, preserving ancillary tracked files.
with tempfile.TemporaryDirectory(prefix="nvae-report-") as tmp:
    for _ in range(2):
        built = subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error",
                                "-output-directory",tmp,"report.tex"],cwd=report,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (ROOT/"evaluation/results/logs/latex.log").write_bytes(built.stdout)
        built.check_returncode()
    shutil.copyfile(Path(tmp)/"report.pdf",report/"report.pdf")
