# Explainability and Generalization of an Automotive Intrusion Detection System

Code for my BSc thesis in Data Science & Artificial Intelligence at Leiden University (2026).

The project trains a convolutional intrusion detection system (IDS) on real in-vehicle CAN CC and FD traffic, measures how well it generalizes to recordings it has never seen, and uses two explainability methods, **SHAP** (local) and **Trustee** (global), to understand what the model relies on and why it fails on some attack types.

## Key results

Final model: `results/` (dilated 1D CNN, decision threshold 0.785 chosen on the validation set).

| Split | Windows | Attack precision | Attack recall | Attack F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Validation (same recordings as training) | 272,386 | 0.958 | 0.898 | **0.927** | 0.27% |
| Test (unseen recordings) | 544,671 | 0.921 | 0.769 | **0.838** | 1.00% |

On unseen recordings, attack F1 drops from 0.93 to 0.84, and the drop is very uneven across attack types:

| Attack category (test) | Attack windows | Recall | F1 |
|---|---:|---:|---:|
| DoS | 12,925 | 0.999 | 1.00 |
| UDS | 7,519 | 0.995 | 0.99 |
| Replay | 25,616 | 0.930 | 0.96 |
| Advanced | 718 | 0.912 | 0.87 |
| Fuzzing | 12,852 | 0.676 | 0.73 |
| Spoofing | 348 | 0.330 | 0.46 |
| V-mode (man-in-the-middle manipulation) | 11,399 | **0.107** | 0.18 |

V-mode alone accounts for 62% of all missed attacks on the test set. Flooding-style attacks (DoS, UDS, replay) are detected almost perfectly, while attacks that modify or imitate legitimate traffic largely go undetected. The explainability analysis below examines why.
<p align="center">
  <img src="results/figures/recall_by_category.png" alt="Test recall by attack category" width="600">
</p>

Full per-category and per-recording breakdowns are in `results/test_error_analysis/`.

## Dataset

This project uses **CarDS**, a labeled dataset of real CAN and Automotive Ethernet traffic recorded from a 2020 electric vehicle with 10 internal CAN buses:

> W. Hellemans, J. Hamborg, T. Lauser, M. M. Rabbani, B. Preneel, C. Krauß, and N. Mentens, "CarDS – Controller Area Network and Automotive Ethernet Realistic Data Set," *2025 Annual Computer Security Applications Conference (ACSAC)*, 2025. doi: [10.1109/ACSAC67867.2025.00069](https://doi.org/10.1109/ACSAC67867.2025.00069)

The data itself is **not included** in this repository. Download it from the dataset's archive ([doi.org/10.48804/PNUEOU](https://doi.org/10.48804/PNUEOU)) and arrange the CAN traces like this:

```text
thesis-data/raw/
├── CAN_train/<category>/*.log     # recordings used for training and validation
└── CAN_test/CAN/<category>/*.log  # separate recordings, used only for testing
```

Only the CAN traces are used as model input. The `ethernet` category contains no CAN attack windows, so it contributes only benign CAN traffic.

## Method

### Preprocessing (`data_preprocessing/`)

Each CAN message (candump format) is converted into an **82-dimensional feature vector**:

| Channels | Feature |
|---|---|
| 0–3 | CAN ID, as 4 normalized bytes |
| 4–67 | Payload, up to 64 normalized bytes (zero-padded) |
| 68–77 | Interface (`can0`–`can9`), one-hot |
| 78 | Protocol (Classical CAN vs CAN FD) |
| 79 | Payload length (normalized) |
| 80 | Time since previous message on the same interface |
| 81 | Time since previous message with the same ID on the same interface |

Messages are grouped into non-overlapping **windows of 64 consecutive messages**, giving inputs of shape `(82, 64)`. A window is labeled as an attack if it contains at least one attack message.

- **Train / validation split:** within each training recording, the first 80% of messages (in time order) go to training and the last 20% to validation. This avoids leakage between overlapping time ranges.
- **Test split:** windows are built from entirely separate recordings, which measures generalization to unseen driving sessions.
- **Scaling:** the two timing features are `log1p`-transformed and standardized, with the statistics fitted on the training split only.

### Model (`model_training/`)

`DilatedCAN1DCNN` is a 1D CNN that convolves over the message axis:

- three `Conv1d` layers with dilation 1, 2, and 4, which widen the receptive field across the window
- global max pooling, followed by a small MLP classifier that outputs one attack logit per window
- `BCEWithLogitsLoss` with `pos_weight` to handle class imbalance (about 7% attack windows in training), the AdamW optimizer, and early stopping on validation macro-F1

The decision threshold is chosen on the validation set by maximizing macro-F1 (`threshold_search.py`), and is then applied unchanged to the test set.

### Explainability (`xai_analysis/`)

- **SHAP (local):** `shap.GradientExplainer` attributes each prediction to the `(82, 64)` input. Attributions are summed over the time axis to rank features, and the results are visualized as beeswarm and waterfall plots.

<p align="center">
  <img src="results/figures/shap_beeswarm.png" alt="SHAP beeswarm plot for attack windows" width="600">
</p>

- **Trustee (global):** a decision-tree surrogate trained to imitate the CNN's thresholded predictions. To match the CNN's max pooling, each channel is summarized over the window by position-invariant statistics (max, mean, std, and min; only the mean for binary channels). The tree is evaluated for **fidelity** (agreement with the CNN) and **stability** (consistency across repeated fits). It is then pruned and rendered with timing thresholds converted back to physical units, such as milliseconds.

<p align="center">
  <img src="results/figures/full_tree_adapted.png" alt="Trustee surrogate decision tree" width="700">
</p>

- **SHAP–Trustee agreement:** for each root-to-leaf path of the Trustee tree, the features tested along the path are compared with the SHAP ranking computed on the windows that reach that leaf.
- **Failure analysis:** fidelity errors and the CNN's missed attacks are broken down by attack category and traced back to their source recordings.

## Repository structure

```text
.
├── data_preprocessing/   # log parsing, feature engineering, windowing, splitting, scaling
├── model_training/       # CNN model, training, threshold search, test evaluation, error analysis
├── xai_analysis/         # SHAP, Trustee, SHAP–Trustee agreement, plots
├── data_exploration/     # exploratory notebook
└── results/              # final model checkpoint, metrics, and error-analysis outputs
```

## Running the pipeline

Experiments were run on an AWS EC2 GPU instance, with processed data stored in Amazon S3. Training needs a GPU; the analysis scripts also run on CPU, but slowly.

```bash
pip install -r requirements.txt
```
Most versions are pinned from the local development environment (Python 3.12). `shap` and `trustee` were installed on the EC2 analysis environment and their exact versions were not recorded.

**1. Preprocess.** Set the raw and output paths at the bottom of `data_preprocessing/preprocessing_first80_remain20.py`, then run it and convert the output to memory-mappable `.npy` files:

```bash
python data_preprocessing/preprocessing_first80_remain20.py
python data_preprocessing/convert_npz_to_npy.py
```

**2. Train, tune the threshold, and evaluate.** Run these from `model_training/`:

```bash
cd model_training
python CNN_training.py --train_npy <data>/processed_npy/train --val_npy <data>/processed_npy/val \
    --output_dir <out> --batch_size 256
python threshold_search.py --checkpoint <out>/best_dilated_cnn.pt --val_npy <data>/processed_npy/val \
    --output_dir <out>/threshold_search
python CNN_test.py --test_npy <data>/processed_npy/test --checkpoint <out>/best_dilated_cnn.pt \
    --threshold 0.785 --output_dir <out>/test_evaluation
python analyze_test_errors.py --test_npy <data>/processed_npy/test \
    --predictions <out>/test_evaluation/test_predictions.npz --threshold 0.785 \
    --output_dir <out>/test_error_analysis
```

**3. Explain.** Run these from the repository root:

```bash
PYTHONPATH=. python xai_analysis/shap_analysis.py --test_npy <data>/processed_npy/test \
    --background_npy <data>/processed_npy/train --checkpoint <out>/best_dilated_cnn.pt \
    --output_dir <shap_out> --threshold 0.785 --background_size 200 --explain_size 500 --target attack

python -m xai_analysis.trustee_explain --feature-mode aggregated --agg-stats max,mean,std,min \
    --binary-agg-stats mean --checkpoint <out>/best_dilated_cnn.pt \
    --fit-data-dir <data>/processed_npy/train --eval-data-dir <data>/processed_npy/test \
    --output-dir <trustee_out> --threshold 0.785 --fit-samples 10000 --eval-samples 10000 \
    --num-iter 50 --num-stability-iter 10 --num-samples 3000

PYTHONPATH=. python xai_analysis/shap_trustee_path_analysis.py --trustee-output-dir <trustee_out> \
    --checkpoint <out>/best_dilated_cnn.pt --tree pruned --per-leaf-samples 300 --top-k-list 3 5 10
```

Each script accepts `--help` for the full list of options.
