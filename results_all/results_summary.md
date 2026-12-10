### Results

**Detection (clear-day ID).** mAP50 0.359 → 0.331 (-0.028 (worse)); mAP50-95 0.213 → 0.199.

**Calibration.** BDD Clear-Day (ID): ECE 0.110 → 0.148 (+0.039 (worse)), NLL 0.491 → 0.528.

**OOD detection (AUROC, baseline → EDL).** .

**Reliability / selective prediction.** FP reduction at 95 % TP retention (baseline → EDL): BDD Clear-Day (ID): 25.6% → 26.5%. AURC on BDD Clear-Day (ID): 0.113 → 0.116.

**Latency (batch 1, 640², FP32 incl. NMS).** Baseline 9.32 ms (107.3 FPS) vs EDL 10.03 ms (99.7 FPS); parameters 3.01 M vs 3.01 M.

**Ablation.** Mean AUROC: baseline nan, EDL nan, EDL w/o KL nan; mean ECE (ID/Night): 0.110/nan, 0.148/nan, 0.129/nan.

**Evaluation coverage (this run).** id_test (clear-day, held out): run (3277 images); night OOD (BDD timeofday=night): NOT run (unsupported: reliable timeofday metadata missing); rain OOD (BDD weather=rainy): NOT run (unsupported: reliable weather metadata missing); ACDC-Fog OOD (image-level only, no boxes): NOT run (skipped: ACDC not attached); COCO semantic OOD (image-level only): NOT run (skipped: COCO val2017 not attached).
**Data.** Kaggle: aayusmaanjain/bdd100k-for-self-driving-cars (YOLO txt labels, class names from ALPHABETICAL BDD100K ids (verified by frequency match + crops, see verify_class_map.py)), 22001 usable images; splits {train: 9000, val_sel: 600, id_test: 3277, night: 0, rain: 0}; mode: FULL.