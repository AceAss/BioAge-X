# Example validation configurations

Pass one to the command line with `bioage run DATASET --config configs/standard.json` (command-line flags override the file).
Every key is optional; the defaults are in `bioage/evaluation/protocol.py` (`ValidationConfig`).

| File | Folds x repeats | Bootstrap | Permutation runs | Stress | Ablation | Use it for |
| --- | --- | --- | --- | --- | --- | --- |
| `quick.json` | 5 x 2 | 200 | 20 | yes | no | a first look; the web app's one-click check uses the same settings |
| `standard.json` | 5 x 3 | 500 | 100 | yes | yes | the settings to report from |
| `thorough.json` | 10 x 5 | 2000 | 500 | yes | yes | a final run; expect it to take much longer, especially on methylation arrays |

Other keys: `models` (list of model ids, see `bioage models`), `seed`, `conformal_alpha` (0.10 gives 90% prediction intervals),
`group_column` (a metadata column such as a subject id; samples sharing a value never straddle train and test),
`reference_clocks` (score published clocks as references where their inputs are available), `permutation_workers` (1 to 64
processes for the permutation test; the default is the number of CPUs, at most 8; it changes how long the run takes, not its result,
and `bioage run --workers N` sets it).

With 20 permutation runs the smallest possible p-value is 1/21 = 0.048, so 20 runs can show that a model beats chance but not by how much;
use at least 100 for a number you intend to report.
