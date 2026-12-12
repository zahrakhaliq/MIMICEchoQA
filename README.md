# MIMICEchoQA: does visual input help vision-language models answer echocardiography questions?

Code for the manuscript on MIMICEchoQA (622 echocardiogram-video questions from 582 patients).
Models: Qwen2.5-VL-7B-Instruct (conditions A-D) and LLaVA-OneVision-7B (conditions A-C).

Conditions: A = text only; B = middle frame (f4 of 8); C = eight evenly spaced frames; D = eight frames from a different patient (Qwen only).

## Data access
The data are from MIMIC-IV-Echo / MIMICEchoQA and require PhysioNet credentialed access and a signed data use agreement.
No echocardiogram frames, videos, record-level data or review forms are included in this repository.

## Scripts (run in numeric order)
- 01_prepare_data.py: prepares the question table
- 02_extract_frames.py: extracts eight frames per clip at positions round(j/8 × (n−1)) for j = 0..7 (the midpoint frame is j = 4); writes sampling_manifest.csv with the chosen frame indices
- 03_run_inference.py: runs Qwen2.5-VL-7B and LLaVA-OneVision-7B under conditions A-C
- 03a_make_mismatch_*.py: builds the different-patient donor pairs (condition D)
- 03c_make_permuted_indexes.py, 03d_run_permutations.py: answer-option orders (24 / 6 / 2) and inference
- 04_evaluate.py: scoring
- 07_review_helper.py, 08_open_case.py: manual review of 70 cases (local use only)
- 09_check_perm_out*.py, 11_check_image_deli*.py, check_predictions.py: output and input checks
- 10_analyze_perm.py: order-averaged accuracy, patient-clustered bootstrap, sign-flip tests, Holm correction, and answer-transition tables (outputs in results/analysis_outputs/)
- make_figures_2_4_5.py: redraws Figures 2, 4 and 5 from the CSVs in results/analysis_outputs/. Run: python make_figures_2_4_5.py results/analysis_outputs <output folder>
- 12_link_review_to_results.py: links review ratings to accuracy (aggregate output only)
- 13_patient_multiplicity*.py: patients with more than one record
- 15_positive_control.py: color Doppler positive control (outputs in results/analysis_outputs/)
- 16_answer_content_analysis.py: answer-text by position, majority-answer baseline and ordinal-order analyses (outputs in results/analysis_outputs/)
- 17_extra_analyses.py: additional analyses (independent-shuffling simulation, yes/no sensitivity and specificity, higher-resolution check; outputs in results/analysis_outputs/)
- 18_majority_split.py: splits the recurring questions by whether the majority answer from other patients matched the reference answer, and compares the change from text only to eight frames in each group (outputs in results/analysis_outputs/)
- 19_donor_shuffle.py: each question's frames replaced by other patients' frames with the identical prompt (Supplementary Table 17)
- 20_logprob_rerun.py: log-probability rerun with cyclic rotations (conditions A, C, G; Qwen2.5-VL, LLaVA-OneVision, Qwen3-VL, MedGemma)
- 21_logprob_analysis.py: analysis of the log-probability outputs (Supplementary Tables 18 to 20)
- 22_grayscale_view_task.py: grayscale A4C vs PLAX view-recognition task on clips without colour (outputs in results/analysis_outputs/)


## Settings
- Prompt: "Select the best answer to the following echocardiography question." + question + the existing options + "Return only one letter: A or B." (letters adapt to the number of options)
- Greedy decoding (do_sample=False), max_new_tokens=16, standalone letter parsed
- Qwen2.5-VL-7B-Instruct revision cc594898137f460bfe9f0759e9844b3ce807cfb5, float16, max_pixels 200704, min_pixels 50176
- llava-hf/llava-onevision-qwen2-7b-ov-hf revision 0d50680527681998e456c7b78950205bedd8a068, float16, default preprocessing
- Hardware and software: Kaggle 2x Tesla T4, torch 2.11.0, transformers 5.22.2

## Statistics
- Primary measure: order-averaged question-level accuracy
- 95% CIs: patient-clustered bootstrap (582 patients, 10,000 resamples, seed 20261102)
- P values: patient-level sign-flip test (20,000 flips); Holm correction within families

## Different-patient control (condition D)
- Donor rule: exact view; else same view group and imaging mode; else same view group; else view family
- Seed 20261012; donor file frozen, SHA-256 E8A10476137C337E0B0EBC0EAC90768648C6DF8FE7E6CB1CDA88F32006C2E427
- 617 exact-view donors, 5 same-group same-mode, 0 unmatched, 0 same-patient donors, 414 distinct donors

## Contact
Zahra Khaliq
