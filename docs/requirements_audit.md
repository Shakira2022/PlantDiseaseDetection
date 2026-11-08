# ITRI626 requirements audit

Evidence refresh: 25 October 2026. The demo evidence and crop-selection limitation are discussed in the body of `ITRI626_Requirements_Report_Demo_Evidence.docx`, `.html`, and `.pdf`, with app-only screenshots placed in the discussion and crop-selection illustration beside the limitation. The underlying benchmark analysis and exact class tables remain in the Final report.

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Problem, classes, practical value | Met | 38 crop-condition classes; stated in report and notebooks. |
| Topic approved before implementation | Pending evidence | Approval record not located; attach or confirm with lecturer. |
| Group of three | Partial | Two members appear in supplied theory report; confirm third member or approved exception. |
| Dataset source/licence | Partial — blocker | Authors’ repository and paper cited; local archive URL/version/licence not preserved. Confirm before redistribution. |
| Cleaning, counts, labels, imbalance, examples | Met with label limitation | Counts/exclusions audited; class imbalance handled; representative montage included; no expert relabelling. |
| Split/leakage control | Met | Seed 42, group-aware approximate 70/15/15, 0 crossing groups. |
| Three model families / transfer learning | Met | Custom CNN, ResNet-18, MobileNetV3 Small; two pretrained. |
| Fair comparison and reproducibility | Met | Same splits and documented settings; model-specific LR differences disclosed. |
| Required metrics, curves, errors, discussion | Met | Nine test runs, class reports, confusion matrices, curves, and error examples/analysis. |
| Notebook outputs | Met | Split figures are in Notebook 1, curves in 3, per-class metrics/low-F1 plots in 4, and final test metrics/confusion matrices in 5; no identical PNG output repeats across notebooks. |
| Report and presentation | Partial pending identifiers | Updated editable Word/PDF reports use notebook-produced figures and open in LibreOffice; add confirmed group names and topic-approval evidence; presentation name line remains to confirm. |
