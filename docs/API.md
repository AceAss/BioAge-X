# HTTP API

`bioage serve` starts a Starlette app that serves both the web interface and a JSON API under `/api`. The interface uses nothing else,
so everything it can do, a script can do.

```bash
bioage serve                       # http://127.0.0.1:8000
bioage serve --port 8765
```

**There is no login.** The app is meant to run on your own machine. The CLI refuses to bind to anything but a loopback address unless
you pass `--allow-remote`, and if you do, put your own authentication in front of it (a reverse proxy, an SSH tunnel, a VPN). See
[Security](#security).

## Conventions

* Request and response bodies are JSON, except the two CSV uploads (multipart forms) and the downloads.
* Every error has the same shape and a matching HTTP status:

  ```json
  {"error": {"code": "invalid_run_id", "message": "Invalid run id."}}
  ```

  `code` is stable and meant for programs; `message` is meant for people. Server paths are replaced by `<runs>`, `<data>` and `<app>`,
  and a 500 says only that the details are in the server log.
* Statuses used: 200 and 201 (created) and 202 (accepted, poll for the result), 400 (bad request), 403 (cross-site request), 404,
  413 (too large), 500.
* Dataset ids and run ids are validated before they touch the file system. Run ids look like `20261124-033732-db516d`.
* `Cache-Control: no-store` on every `/api` response.

## Endpoints

### Service

| Method and path | Returns |
| --- | --- |
| `GET /api/health` | `{status, version}` |
| `GET /api/overview` | version, which optional packages are installed (`xgboost`, `shap`), number of datasets and runs |
| `GET /api/sources` | the catalogue: `id`, title, kind, modality, summary, citation, homepage, download size, whether it needs the network, and its local status |
| `GET /api/models` | the model zoo (`id`, label, family, description, `available`, `unavailable_reason`), the default models per modality, and the default configuration |
| `GET /api/clocks?dataset_id=` | status of PhenoAge, Horvath, Hannum, GrimAge and DunedinPACE: `state`, what is missing, and what to do about it. With a dataset id, whether that dataset can be scored |

### Datasets

| Method and path | Body or parameters | Returns |
| --- | --- | --- |
| `GET /api/datasets` | | local datasets with summary, provenance, fingerprint, missingness and feature groups; `outcomes` summarises follow-up when there is some and `mortality_linkable` says whether NHANES mortality can be linked; a methylation series built with clock tables also reports `n_reference_features`, the CpGs that only the clocks read |
| `GET /api/datasets/{id}` | | the summary, the first 300 feature names, the total number of features, and units |
| `POST /api/datasets/build` | `{source_id, refresh?}` | **202** and a job `{job_id, state, message, fraction, error, dataset_id}`. A second request for a source that is already building returns the same job |
| `GET /api/jobs/{job_id}` | | the same job record; `state` is `queued`, `running`, `completed` or `failed` |
| `POST /api/datasets/upload` | multipart: `file` and `name`; optional `age_column` (default `age`), `id_column`, `sex_column`, `group_column`, `modality`, `followup_column`, `event_column`, `followup_unit` (`months` or `years`) | **201** `{dataset}` |
| `POST /api/datasets/{id}/outcomes` | none, or `{refresh?}` | **202** and a job that links NCHS mortality follow-up to a downloaded NHANES data set; 400 `not_linkable` for other data |
| `DELETE /api/datasets/{id}` | | `{deleted}` |
| `POST /api/audit` | `{dataset_id}` | the pre-flight audit: `ok` and a list of findings with severities |

A dataset id is either a catalogue source (`synthetic_clinical`) or the id given to an upload. What an upload may contain is described
in [DATA.md](DATA.md).

### Runs

| Method and path | Body | Returns |
| --- | --- | --- |
| `GET /api/runs` | | up to 200 runs, newest first: `run_id`, `state`, `progress`, `stage`, `message`, times, `spec`, `artifacts`, `summary` |
| `POST /api/runs` | see below | **201** and the new run record; the run starts in the background |
| `GET /api/runs/{id}` | | one run record. A failed run adds `error` and `error_kind` |
| `POST /api/runs/{id}/cancel` | | `{cancelled}`: `true` if the run was still queued or running |
| `DELETE /api/runs/{id}` | | `{deleted}`; a run that is still running is refused with 400 `invalid_request` until it is cancelled |

`POST /api/runs` takes:

```json
{
  "dataset_id": "synthetic_clinical",
  "kind": "validation",
  "config": {"n_splits": 5, "n_repeats": 3, "seed": 0, "models": ["ridge", "elasticnet"],
             "permutation_runs": 20, "stress": true, "ablation": false, "outcome": "mortality"},
  "label": "first look"
}
```

* `kind` is `validation` (default) or `external`. An external run also needs `test_dataset_id` and may name one `model`; it fits on
  `dataset_id` and scores on the other dataset.
* `config` is the validation configuration; unknown keys and out-of-range values are rejected with the key named. `GET /api/models`
  lists the defaults and [METHODS.md](METHODS.md) explains each field. Two fields are worth knowing: `group_column` (a metadata column
  whose values are never split between train and test) and `permutation_workers` (1 to 64; the processes for the permutation test,
  default up to 8; it changes how long the run takes, not its result). `outcome: "mortality"` needs a data set with follow-up.
  `nested_selection` (default true) with `inner_splits` (default 3) repeats the choice of model inside every training fold. An
  unknown model name is refused.
* The report schema is `bioage-validation/2`: version 3.0 added `nested_selection`, `subgroups`, `outcomes` and Holm-adjusted
  p-values; external reports (`bioage-external/1`) gained `outcomes`.
* The `summary.data_kind` of a run is `real`, `synthetic`, `upload` or `mixed`. An external run whose two cohorts are not of the same
  kind is `mixed`. The report of an external run carries a list of plain-language `warnings`, among them: test ages outside the
  training range, a cohort-shift AUC of 0.70 or more, a marker whose cohort means differ by 0.5 standard deviations or more
  (named, with its sign), and, for NHANES cycles on different sides of the documented laboratory change, a note saying so.
* `label` is optional text of at most 120 characters.

A run is `queued`, `running`, `completed`, `failed` or `cancelled`. A failed run carries `error_kind`: `audit` (the data audit blocked
it; `GET /api/runs/{id}/audit` has the findings), `rejected` (the request cannot be run, for example cohorts of different modalities),
`exception`, or `interrupted` (the server stopped while it ran). Poll `GET /api/runs/{id}` until the state is final.

### Results of a run

| Method and path | Returns |
| --- | --- |
| `GET /api/runs/{id}/report` | `report.json` |
| `GET /api/runs/{id}/report.html` | the report as one self-contained page (`?download=1` sets a download file name). Served with a sandboxing Content-Security-Policy |
| `GET /api/runs/{id}/report.md` | the report as Markdown, rendered on request |
| `GET /api/runs/{id}/predictions` | out-of-fold predictions as columns, for plotting: `{n_total, n_returned, truncated, columns, data}`. Above 4,000 samples a random subset of 4,000 is returned and `truncated` is true |
| `GET /api/runs/{id}/predictions.csv` | every row, as a download |
| `GET /api/runs/{id}/explanation` | attributions for the final model, labelled with the method |
| `GET /api/runs/{id}/model` | the model's metadata (`model.json` without the checksum). 404 `no_model` for external runs |
| `GET /api/runs/{id}/audit` | the stored audit, only for runs the audit blocked |

### Applying a model

These use the final model of a completed validation run. If the model was trained on simulated or uploaded data, the response says so
in `data_note`.

| Method and path | Body | Returns |
| --- | --- | --- |
| `POST /api/runs/{id}/predict` | `{rows: [{feature: value, ...}], ages?: [..]}` with at most 5,000 rows; `ages` has one number from 0 to 120, or null, per row | `{model, warnings, data_note, predictions}` |
| `POST /api/runs/{id}/predict-csv` | multipart: `file` (at most 20 MB), optional `id_column` and `age_column` (found automatically when named `id`, `sample_id`, `SEQN` and `age`) | the same shape, plus `id_column` |
| `POST /api/runs/{id}/explain` | `{row: {feature: value, ...}}` | `{local, notes}`: the largest contributions to this one prediction, with the method used |

Each prediction has `predicted_age`, `lower` and `upper` (the interval from held-out residuals, with the level in
`model.interval_alpha`), `n_features_outside_training_range`, `n_features_missing`, `n_implausible_inputs` and
`plausible_prediction`, and `id` when the rows or the file carry one. With ages supplied it also has `acceleration_raw` and
`acceleration_residual` (null for a row without an age). `warnings` says how the file was read, how many cells were not numbers,
which values cannot be right in the model's units, which columns have a median outside the plausible adult range, and how many
missing values were replaced by training medians.

### Interface files

`GET /` serves the interface, `GET /tokens.css` the colour and type tokens shared with the standalone report.

## Limits

| Limit | Value |
| --- | --- |
| Uploaded dataset file | 100 MB |
| Rows per `predict` request | 5,000 |
| Rows per `predict-csv` file | 20,000, and 20 MB |
| Points returned by `/predictions` | 4,000 |
| Parallel runs | 1 (`BIOAGE_WORKERS` raises it) |
| Parallel dataset builds | 2 |
| Run label | 120 characters |

## Security

The threat model is a person running the app on their own machine, with other web pages open in the same browser. The app has no
accounts, so it protects against what a web page could make the browser do, not against someone who can reach the port.

| Measure | What it does |
| --- | --- |
| Host check | Requests whose `Host` is not `localhost`, `127.0.0.1`, `::1` or listed in `BIOAGE_ALLOWED_HOSTS` get 400. This stops DNS-rebinding attacks that turn a hostile site into a client of your local app |
| Origin check | A write (`POST`, `DELETE`) with an `Origin` header that differs from `Host` gets 403, which stops cross-site forms and fetches |
| Loopback binding | `bioage serve` refuses a non-loopback `--host` without `--allow-remote` |
| Content-Security-Policy | The app allows only its own scripts, styles and images, no inline script, no framing by other sites, no forms to other sites. A report is served with `default-src 'none'; sandbox`: it can run nothing |
| Other headers | `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` |
| No model uploads | No route accepts a model file. The only pickles the app loads are bundles that this installation wrote into its own run folders, and each is checked against the SHA-256 recorded next to it before it is unpickled; a bundle with no recorded checksum is refused |
| Text only | The interface inserts every string as text, never as HTML, so a dataset name, a feature name or an error message from an uploaded file cannot inject markup |
| Bounded input | Upload and request sizes, row counts and form fields are limited (above) |
| Paths | Ids are validated, files are served by fixed name, and server paths are removed from error messages |

What it does not do: authenticate anyone, encrypt traffic (use a TLS-terminating proxy if you expose it), rate-limit, or sandbox the
model code (models are scikit-learn pipelines created by this installation). To report a vulnerability, see
[SECURITY.md](../SECURITY.md).

## A short session with curl

```bash
B=http://127.0.0.1:8000
curl -s -X POST $B/api/datasets/build -H 'Content-Type: application/json' -d '{"source_id":"synthetic_clinical"}'
# {"job_id":"3f9c1a2b44de","state":"queued",...}   poll /api/jobs/<job_id> until "completed"

curl -s -X POST $B/api/runs -H 'Content-Type: application/json' \
     -d '{"dataset_id":"synthetic_clinical","config":{"n_repeats":1,"n_splits":3,"models":["ridge"]},"label":"curl"}'
# {"run_id":"20261124-033732-db516d","state":"queued",...}

curl -s $B/api/runs/20261124-033732-db516d | head -c 300
curl -s $B/api/runs/20261124-033732-db516d/report.md
curl -s -X POST $B/api/runs/20261124-033732-db516d/predict -H 'Content-Type: application/json' \
     -d '{"rows":[{"albumin_g_L":45,"creatinine_umol_L":70,"glucose_mmol_L":5,"crp_mg_dL":0.1,"lymphocyte_pct":30,"mcv_fL":90,"rdw_pct":13,"alp_U_L":60,"wbc_10e3_uL":6}],"ages":[40]}'
```

`curl` sends no `Origin` header, so the origin check does not apply to it; a browser always sends one on writes.
