# Few-shot adaptation on PhysioNet-MI, 0–4 s

## Protocol fixed before inspecting the new test results

Compare one SGD update of the last linear layer with one SGD update of all weights.
Keep the three validation-selected checkpoints, participant split, 0–4 s inputs,
early calibration runs and later evaluation runs from the [original one-shot experiment](../one_shot_0s4s_mps/).
The update uses the mean cross-entropy over the calibration trials. During full adaptation
dropout is disabled and batch normalization uses its checkpoint statistics. Its affine weights
can learn. Each draw and each rate start from the same checkpoint. With one SGD step all rates
share the same initial gradient.

1. Replicate the 20-draw head-only experiment, adding 0.03 and 0.1 to 0.0001, 0.001 and 0.01.
2. Compare head-only and full-model adaptation on the first five of those draws per person.
   Use the same draws for all three models. Compare all five rates on validation and select the
   highest mean participant balanced accuracy separately per checkpoint and adaptation scope,
   choosing the smaller rate for a tie. On test evaluate the full model at that fixed rate.
   Retain the head-only test curve for retrospective sensitivity analysis.
3. Treat a test gain of at least 1 percentage point with the lower paired subject-bootstrap
   bound above zero in any of the six selected comparisons as the decision threshold for stopping
   at one shot. Otherwise run both two and three distinct trials per class. Keep one-shot trials
   inside the two-shot sets and two-shot sets inside three-shot sets. Choose rates anew on
   the same 19 validation participants for each shot count.
4. Use the same later trials for baseline and adapted accuracy. Average over the five draws
   within each person and then over the 20 test participants. Percentile intervals resample
   whole people 10,000 times with seed 0, conditional on the checkpoints and draws. The decision
   threshold is exploratory and the intervals are pointwise across the multiple comparisons.

The 6-shot follow-up uses the same five draws and query trials, adding three distinct trials
per class to each 3-shot calibration set. Six is the maximum shared by all participants under
the original split. S100 has exactly six early trials per class, so its five draws contain the
same 24 trials in different orders. Every other test participant has five distinct support sets.

## Learning-rate check with one labelled trial per class

On the original 20 draws the three previously reported validation scores for each head
reproduced exactly. The table gives validation balanced accuracy (%) after one head-only update.

| Model | 0.0001 | 0.001 | 0.01 | 0.03 | 0.1 |
|---|---:|---:|---:|---:|---:|
| EEGNet-17k KD | 58.34 | 58.24 | 57.21 | 52.14 | 42.09 |
| EEGNet-4k KD | 55.12 | 55.11 | 54.21 | 50.69 | 40.96 |
| Full REVE | 59.26 | 59.11 | 58.88 | 49.54 | 35.46 |

On the five paired draws the best positive validation rate for both scopes was 0.0001 for
all three models. Full-weight validation accuracy at 0.03 and 0.1 fell to 39.89% and 29.84%
for EEGNet-17k, 31.50% and 26.99% for EEGNet-4k, and 40.90% and 30.26% for REVE.
The head-only test sensitivity check gave losses of 4.81, 4.87 and 9.27 pp at 0.03 and
16.35, 14.68 and 27.14 pp at 0.1 in that same order. Test was used to describe this
curve after validation selection. Test gains at the fixed positive rates triggered the
prespecified extension to two and three distinct labelled trials per class.

## Test results at the validation-selected rate

Each cell gives the change in mean participant balanced accuracy (percentage points), with its
paired 95% interval. The same 1,201 later trials and 20 people supply all four columns.

| Checkpoint | Updated weights | Baseline BA (%) | 1-shot | 2-shot | 3-shot | 6-shot |
|---|---|---:|---:|---:|---:|---:|
| EEGNet-17k KD | Last layer | 62.27 | +0.07 [-0.04, +0.22] | +0.03 [-0.05, +0.15] | 0.00 [-0.05, +0.05] | +0.05 [0.00, +0.15] |
| EEGNet-17k KD | All weights | 62.27 | +0.11 [-0.03, +0.26] | +0.03 [-0.09, +0.14] | +0.09 [-0.04, +0.27] | +0.03 [-0.04, +0.12] |
| EEGNet-4k KD | Last layer | 61.43 | +0.02 [-0.05, +0.11] | +0.10 [-0.34, +0.50] | +0.07 [0.00, +0.21] | +0.17 [-0.20, +0.56] |
| EEGNet-4k KD | All weights | 61.43 | -0.22 [-0.75, +0.28] | -0.16 [-0.63, +0.34] | -0.15 [-0.56, +0.28] | -0.16 [-0.59, +0.29] |
| REVE-Base | Last layer | 63.21 | +0.07 [0.00, +0.20] | +0.43 [-0.56, +1.50] | +0.52 [-0.28, +1.38] | +0.94 [+0.02, +2.04] |
| REVE-Base | All weights | 63.21 | +0.06 [0.00, +0.16] | +0.11 [0.00, +0.31] | +0.07 [0.00, +0.21] | +0.18 [-1.13, +1.60] |

At one to three shots, all nine full-network conditions selected 0.0001 on validation.
For the last layer at these shot counts, validation selected 0.0001 throughout for EEGNet-17k, 0.0001/0.001/0.0001
for EEGNet-4k and 0.0001/0.01/0.01 for REVE. On test, REVE's last layer reached 63.28%, 63.63%
and 63.72% after adaptation, from 63.21% before. The three-shot gain, +0.52 pp, has an
interval spanning zero. Updating all weights yielded changes between −0.22 and +0.11 pp.
For the EEGNet-17k one-shot head, 0.001 gained +0.27 pp on test versus +0.07 pp at the
validation-selected 0.0001. Validation identified the steep loss at high rates more reliably
than the precise ordering among the small ones.

At six shots both REVE scopes selected 0.01 on validation. Updating the last layer reached
64.15% test BA, a gain of 0.94 pp [0.02, 2.04] over the original checkpoint.
Eleven participants improved, eight declined and one had unchanged mean accuracy.
Relative to the three-shot head, the paired gain was 0.42 pp [−0.11, 0.94] across the same
20 people. These are pointwise bootstrap intervals for a follow-up on an already examined cohort.
Updating all REVE weights reached 63.38%. EEGNet-17k selected 0.0001 for both scopes;
EEGNet-4k selected 0.001 for the last layer and 0.0001 for the full model.

These observations apply to one supervised SGD step, one checkpoint per model, five matched draws
and the original window containing the cue onset. The results leave open whether another adaptation
method, training seed or later EEG window yields a benefit. Both EEGNets in this comparison use KD.

## Files and checks

- [Full sweep](sweep.csv) and [20-draw head replication](head_validation_20_draws.csv).
  Before/after BA is a fraction; gains and interval endpoints are in percentage points.
  `selected` marks the rate chosen by validation within that checkpoint, scope and shot count.
- Validation sensitivity — [PNG](validation_rates.png) and [PDF](validation_rates.pdf).
- Test gain intervals — [PNG](test_gains.png) and [PDF](test_gains.pdf).
- One-shot head validation/test comparison — [PNG](head_rate_check.png) and [PDF](head_rate_check.pdf).
- Full local predictions, episode keys and participant scores live under
  `runs/few_shot_0s4s_mps/{1,2,3,6}shot/`. See the [launch instructions](../../../README.md#adaptation-of-the-last-layer-or-the-entire-model).

All 468 checkpoint/shot/participant files (including the 117 six-shot files) were checked against the source labels, the original
query keys and baseline predictions. Every calibration set contained distinct early trials with
the requested class counts. The before/after means, selections and intervals were recomputed.
For one validation draw, independent CPU SGD updates at 0.01 and 0.1 reproduced all 12 checked
MPS query decisions per checkpoint and rate, with changes in both the head and upstream weights.
