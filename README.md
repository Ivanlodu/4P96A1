COSC 4P96 - Assignment 1
Student: Lodu Ivan Leju Leonardo
Student ID: 7311665

--------------------------------------------------------
SETUP
--------------------------------------------------------

Install dependencies:
    pip install -r requirements.txt

Required packages: torch, torchvision, numpy, matplotlib,
seaborn, pandas, scipy, scikit-learn, tqdm

--------------------------------------------------------
HOW TO RUN
--------------------------------------------------------

Run the stages in order. Each one depends on the previous.

    python stage1_data_preparation.py
    python stage2_supervised_baseline.py
    python stage3_regularization.py
    python stage4_semi_supervised.py
    python stage5_analysis.py

Stage 1 will automatically download Fashion-MNIST on first run.

Stage 4 takes around 60-70 minutes total (two seeds, ~30-35
minutes each) because of the dual forward passes over the
unlabeled set. The other stages are much faster.

--------------------------------------------------------
PROJECT STRUCTURE
--------------------------------------------------------

config.py                   hyperparameters and folder paths
stage1_data_preparation.py  preprocessing and augmentation
stage2_supervised_baseline.py  baseline NN, multiple seeds
stage3_regularization.py    L2 and dropout experiments
stage4_semi_supervised.py   consistency regularization
stage5_analysis.py          ablation study and final analysis

utils/
    data_utils.py           dataset classes and loaders
    model_utils.py          network architecture
    training_utils.py       trainer, early stopping, LR schedule
    visualization.py        all plots

results/                    CSV files from each stage
figures/                    saved plots
checkpoints/                saved model weights
data/                       Fashion-MNIST (auto-downloaded)

--------------------------------------------------------
RESULTS FILES
--------------------------------------------------------

results/stage2_results.csv
results/stage3_results.csv
results/stage4_results.csv
results/ablation_study.csv

--------------------------------------------------------
LIBRARY USAGE
--------------------------------------------------------

torch / torchvision   - autograd, SGD, linear layers, dataset download
numpy                 - array operations
matplotlib / seaborn  - all plots
pandas                - saving results to CSV
scipy.stats           - paired t-test in stage 5
sklearn.metrics       - confusion matrix display in stage 2
tqdm                  - progress bars

All core algorithms are written from scratch: the semi-supervised
consistency loss, early stopping, weight initialization methods,
magnitude-based pruning, and learning rate scheduling. No
pre-built semi-supervised libraries or pretrained models were used.

--------------------------------------------------------
SEEDS
--------------------------------------------------------

Stages uses seeds 1, 123, 12345.
Stages 4 and 5 use seeds 1 and 123 only. A third seed was skipped
due to runtime constraints (each run takes ~90 minutes). Variance
across the two seeds was 0.01% which suggests the results are stable.

Git:https://github.com/Ivanlodu/4P96A1
