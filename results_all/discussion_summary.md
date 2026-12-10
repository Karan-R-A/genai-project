### Discussion



EDL does **not** improve mean OOD AUROC over the baseline in this run (nan vs nan).

Removing the KL term does not hurt OOD separation here, so the regulariser's benefit is not evidenced by AUROC alone. (nan vs nan).

EDL is not better calibrated than the baseline on average; the evidential score p = α/Σα is not automatically calibrated. (mean ΔECE = +0.039).

Uncertainty-based rejection removes more false positives for EDL than the confidence-based rejection of the baseline at equal TP retention (mean difference +0.8 pp).

Interpretation should account for the single-seed protocol and the limitations listed below; report mean ± std over several seeds before drawing conclusions for the paper.