# Budget-Aware Adaptive Profiling for ML Workload Performance Prediction

A short, self-stopping measurement that predicts an ML job's per-step time, total
runtime, and peak memory, using far less measurement than running the job to the
end, and without training a model first.

The method watches how noisy a job's early steps are and stops measuring the
moment the running average is trustworthy, when the relative standard error
(cv / sqrt(n)) drops below a target. Steady jobs settle in a handful of steps,
variable jobs are measured longer, and both runtime and peak memory are predicted
from that short burst.

This repository holds the measurement harnesses, the analysis and prediction
scripts, the collected benchmark data, and the final report and poster for my MS
capstone at the Rochester Institute of Technology.

## Repository layout

```
src/        research code (data collection on GPU, analysis on CPU)
data/       the measurements collected for the benchmark, as CSV files
figures/    the figures used in the report, regenerated from the data
docs/       the final report (PDF) and the conference poster (PDF)
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The analysis scripts run on CPU from the CSV files in `data/` and need only
numpy, pandas, scikit-learn, and matplotlib. The data-collection harnesses need
torch (and transformers for the LLM one) and a GPU. I ran them on Google Colab
GPUs (T4, L4, and A100).

## Code

Data collection (GPU / Colab):

- `profiling_harness_v7.py` collects the main 82-configuration benchmark of CNN
  and Transformer training runs, and writes `characterization_v7.csv`.
- `profiling_harness_v8.py` runs the long-reference, cross-GPU experiment on T4,
  L4, and A100, where the reference run is longer than the profiling budget.
- `profiling_harness_llm.py` applies the same method to LLM inference (distilgpt2),
  to show it is not specific to training.
- `colab_profiling.py` is a self-contained Colab runner for a quick first pass.

Analysis and prediction (CPU, from the CSV files):

- `adaptive_analysis_v4.py` is the noise-aware stopping rule and the difficulty
  classifier.
- `heldout_test.py` is the held-out prediction test. Each prediction is made from
  a short measurement without ever seeing that configuration's full-length answer,
  which is then revealed only to score the prediction. It writes
  `predicted_vs_true_82.csv`.
- `train_predictor.py` does cold, warm, and budget prediction from static features.
- `longref_analysis.py` computes the saving when the reference run is longer than
  the profiling budget.
- `make_baseline.py` compares the adaptive stopping rule against a fixed
  measurement budget and draws `baseline_tradeoff.png`.

Every script has a docstring at the top and a `--help` flag.

## Reproducing the main results

The collected data is already in `data/`, so the headline numbers reproduce on CPU
with no GPU needed:

```
# adaptive stopping vs a fixed budget, plus the trade-off figure
python src/make_baseline.py

# held-out prediction across all 82 configurations
python src/heldout_test.py
```

To collect fresh measurements, run the harnesses on a GPU, for example on Colab:

```
%run src/profiling_harness_v7.py --tag l4
```

## Results

Across the 82-configuration benchmark, predictions land within about 1.2% of the
true per-step time on average, with a worst case around 4.4%, using roughly 6.5x
less measurement than a fixed full-length pass. The method stays near 1% error
across three GPUs (T4, L4, A100) and on LLM inference, and it beats a fixed-budget
baseline. The full numbers, including a per-configuration table for all 82 configs,
are in `docs/report_full.pdf`.

## Report and poster

- `docs/report_full.pdf` is the full capstone report.
- `docs/poster.pdf` is the conference poster.

## Author

Neha Rani, MS Computer Science, Rochester Institute of Technology.
Advisor: Dr. M. Mustafa Rafique.

## License

MIT. See [LICENSE](LICENSE).
