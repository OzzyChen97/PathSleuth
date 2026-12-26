# PathSleuth

PathSleuth trains an eight-slot visual interface for whole-slide pathology question answering. Its analysis tools trace how tissue patches, visual slots and reader layers contribute to an answer.

## Setup

Use Python 3.10 and a CUDA-enabled PyTorch installation. Install the packages pinned in `requirements.txt` in a compatible CUDA environment. Run the commands below from the repository root. Datasets, features and pretrained weights are supplied locally.

## Inputs

Place the local Qwen2.5-7B-Instruct model and tokenizer in
inputs/models/Qwen2.5-7B-Instruct. Each slide requires an N by 512 CONCH v1
feature array in inputs/feats/TCGA/<slide_id>.npy. The filename stem must
match the Slide column in the benchmark CSV. Stage 1 reads the SlideInstruct
caption JSON. Stage 2 reads the 130,837-example instruction JSON and the
per-slide attribute labels. The two config files list the expected paths.
Each training example contains an image path and a conversation. The locator
uses one row of tissue probabilities per feature row, in the same order.
Use precomputed maps in inputs/tissue/TCGA_v2 or run
```bash
python research/analysis/tissue_maps_v2.py with the CONCH Python package,
```
the local CONCH weights in inputs/models/CONCH/pytorch_model.bin and the
per-project manifest files in inputs/feats. Provide the tissue calibration at inputs/tissue/calib_v2.json with a bias vector in the same class order as the tissue maps.

## SlideChat data versions

The upstream [SlideChat release notes](https://github.com/uni-medical/SlideChat#release) distinguish two public TCGA VQA evaluation releases:

- **Legacy public release:** 1,494 VQA samples ([pre-deletion CSV revision](https://huggingface.co/datasets/General-Medical-AI/SlideChat/blob/00891479db0a386168d46215cf7472bc8353c9c5/SlideBench-VQA-TCGA.csv)).
- **Expanded public release:** 3,176 VQA samples ([renamed CSV revision](https://huggingface.co/datasets/General-Medical-AI/SlideChat/blob/5980bfdb1929fcfd3e7da7f1fff5223ce9013c52/SlideBench-VQA-TCGA.csv)).

These counts refer to public evaluation samples, not necessarily unique slides or the full evaluation sets in the respective papers. Upstream [deleted the legacy CSV](https://huggingface.co/datasets/General-Medical-AI/SlideChat/commit/60385833bb33b106c218720469722691da008edb) and then [renamed the expanded `-plus.csv` to `SlideBench-VQA-TCGA.csv`](https://huggingface.co/datasets/General-Medical-AI/SlideChat/commit/5980bfdb1929fcfd3e7da7f1fff5223ce9013c52). **Downloading that filename from upstream main can silently select the expanded benchmark.**

**For PathSleuth v1, SlideBench-VR is derived from the expanded public release (3,176 questions across 31 cancer types), as described in [Section 3.1 and Appendix A.1](https://arxiv.org/html/2611.39487v1#A1.SS1).** Use the [expanded CSV revision cited in the paper](https://huggingface.co/datasets/General-Medical-AI/SlideChat/blob/aa1aa40b78564b094e3c3305918ec7f7fc1ba5af/SlideBench-VQA-TCGA.csv). The 1,178-question subset uses row indices into the evaluation CSV's archived order. Do not reuse those indices with the legacy 1,494-question CSV or a reordered CSV; verify the CSV checksum and row order against the experiment archive before using `inputs/vr_questions.json`. The exact archived CSV checksum has not been verified here. Record the benchmark revision, checksum, checkpoint, and patient/slide manifest together for every run.

Keep the Stage 1 caption JSON separate from PathSleuth's **130,837-example Stage 2 instruction JSON**; the latter is a project-specific mixture, not interchangeable with either public benchmark release. See the [original CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_SlideChat_A_Large_Vision-Language_Assistant_for_Whole-Slide_Pathology_Image_Understanding_CVPR_2025_paper.pdf) and the [expanded Nature Cancer paper](https://www.nature.com/articles/s43018-026-01220-4).

## Related open-source baseline

PathSleuth uses a matched **TC-SSA-8** checkpoint as an open-source compression baseline. TC-SSA studies token compression through Semantic Slot Aggregation; PathSleuth adds visual-evidence tracing and paired, counterfactual evaluation. Keep the checkpoint, SlideChat data generation, benchmark CSV and patient/slide manifest aligned when comparing the two projects.

- [TC-SSA code](https://github.com/OzzyChen97/TC-SSA)
- [PathSleuth paper](https://arxiv.org/pdf/2611.39487v1)
- [PathSleuth project note](https://orangeblog.top/posts/pathsleuth/)

## Training

Place the tumour-type pretrained slot encoder at inputs/stage0/best_model.pth.
The classification training entry point is research/train_moe_cls.py. Provide its project-to-class index mapping in inputs/TCGA_priority/label_map.json.
Training requires
the features, reader weights, training examples and attribute labels.
The following commands use four distributed workers and the configured global batch sizes.

```bash
python train_stage.py 1 --check
python train_stage.py 2 --check
python train_stage.py 1
python train_stage.py 2
```

Stage 2 starts from runs/stage1/final. Evaluate its final output after two epochs.

## Evaluation

Place the paper-linked expanded VQA CSV (3,176 questions; see the version notes above) in inputs/SlideChat and the Evidence CSV in inputs/bench.
Run each command on one line.

```bash
python research/eval_bench.py --ckpt runs/stage2/final --num_slots 8 --bench inputs/SlideChat/SlideBench-VQA-TCGA.csv --modes real --circular
python research/eval_bench.py --ckpt runs/stage2/final --num_slots 8 --bench inputs/bench/SlideBench-Evidence-TCGA.csv --modes real
python research/analysis/table1.py --vqa runs/stage2/final/eval_SlideBench-VQA-TCGA_records.json --evidence runs/stage2/final/eval_SlideBench-Evidence-TCGA_records.json
```

Provide VR question indices in inputs/vr_questions.json as an array of integer row indices. These indices refer to the archived row order of the expanded TCGA
VQA CSV used for PathSleuth v1, not the legacy release. The scoring script reports both denominators and percentages.
Both-correct uses predictions for the original questions of paired patients.

## Visual attribution

```bash
python research/analysis/evidence_trace.py --ckpt runs/stage2/final --num_slots 8 --out runs/trace
```

This writes the captured representations, counterfactual slot replacements and
probe results. Patch deletion and attention by layer and head use slide geometry.
For each indexed slide, put index.json under inputs/geometry/<case>/.
Its fields are slide_id, case_id, index_path, feature_path, coordinate_path,
index_sha256 and source_sha256. The last field maps the feature and coordinate
paths to their SHA-256 values. The index NPZ holds feature_index, valid and
grid_xy arrays. Grid coordinates must match the feature rows. The default
capture uses the breast-subtype questions for the indexed slides. For the
comparison, put the matched TC-SSA-8 checkpoint at runs/baseline/final.
Each checkpoint's parent directory must contain its training args.json.

```bash
python research/analysis/patch_attribution.py --out runs/patch_attribution --prepare
python research/analysis/patch_attribution.py --out runs/patch_attribution --model ours
python research/analysis/attention_capture.py --out runs/attention --prepare --patch-source runs/patch_attribution
python research/analysis/attention_capture.py --out runs/attention --model ours
```

Use --model tc8 for the corresponding control. The single-layer sweep uses
the display cases specified in the prepared protocol.

## CPU checks

```bash
python -m unittest discover -s research/tests -v
```

## Joint slot deletion and restoration

First run evidence_trace.py for the two checkpoints with --num_slots 8.
Write the PathSleuth trace to runs/trace/pathsleuth and the TC-SSA-8 trace
to runs/trace/evp_tcssa_k8. Run the commands below in order.

```bash
python research/interventions/cohort.py
python research/interventions/full_pairs.py
```

For each model (ps8 and tc8), run the following three commands with its name.

```bash
python research/interventions/cache_prefix.py ps8
python research/interventions/probes.py ps8
python research/interventions/score.py ps8
```

Then run python research/interventions/curves.py to aggregate the paired
deletion and restoration curves with source-patient bootstrap intervals.

## Patient weighting and attribute-specific restoration

Run python research/analysis/sensitivity.py with --bench pointing to the
Evidence CSV and --model to the final PathSleuth Evidence records. For the figure, use attribute_curves.csv
from research/interventions/curves.py. Select restoration at m=3 and subtract
the random mean from the highest-ranked mean for each model and attribute.
