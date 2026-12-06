# Click-Through Rate (CTR) Prediction Pipeline

A batch pipeline that turns 10 days of raw mobile ad logs into versioned, leakage-free training datasets, trains a TensorFlow (Keras) click model against a scikit-learn baseline, tunes it with tracked sweeps, and registers a new model only when it beats the current one on log loss. Every step runs as a task in one Airflow DAG, and the whole stack (Airflow, MLflow, Postgres, Grafana and the training job) runs locally with Docker Compose. It is a prototype built on a laptop.

## At a glance

| | |
|---|---|
| **Data** | [Avazu CTR](https://www.kaggle.com/competitions/avazu-ctr-prediction) `train.gz`: 40.4M ad impressions over 10 days (21 to 30 Oct 2014), 24 columns, each row labelled clicked or not |
| **Data preparation** | 240 hourly Parquet partitions, 8 quality checks per day, click-history features for 3 keys, 36.3M feature rows across 9 days |
| **Models** | Keras network with feature hashing and a shared embedding table, against a scikit-learn logistic regression on the same inputs |
| **Tuning** | 8-trial sweep over embedding size, hash bucket count and learning rate, with early stopping on validation log loss, all tracked in MLflow |
| **Best result** | Test AUC 0.7532 and log loss 0.3860 on all 8.05M rows of the two held-out days |
| **Orchestration** | One Airflow DAG, 7 tasks (24 task instances with the per-day ones), 30 minutes for a full run |
| **Quality** | 171 PyTest tests; a second full run reproduces the dataset version and every metric to the last digit |

## Why this is harder than fitting a model

- **Time leakage.** Click-history features are the strongest signals in CTR, and the easiest to get wrong. A feature that sees clicks from the same hour or later inflates offline scores and fails on new data. Every history feature here uses only hours strictly before the impression's hour.
- **Calibration, not only ranking.** In an ad auction the predicted CTR is multiplied by the bid, so a model that ranks well but predicts 20% too high overpays on every impression. That is why the pipeline promotes on log loss and reports predicted against actual click rate, not AUC alone.
- **Reproducibility.** A model is only worth registering if you can say exactly which data trained it. Datasets are versioned by their content, sampling is deterministic, and the registry gate compares candidate and champion on the same rows.

## Tech stack

| Tool | Role in this project |
|---|---|
| **PySpark** (local mode) | Loads the 6.3 GB CSV into hourly Parquet, runs the per-day quality checks, and builds the click-history features with window functions |
| **Parquet** | Storage for the hourly tables and per-day training sets, partitioned by date and hour so a job reads only the days it needs |
| **TensorFlow (Keras)** | The click model: hashed categorical slots, a shared embedding table and a small dense network |
| **scikit-learn** | The logistic regression baseline, and the AUC and log loss metrics |
| **MLflow** | Tracks every run, the sweep as nested runs, the drift report and calibration table as artifacts, and the model registry with a `champion` alias |
| **Evidently** | Data drift report comparing the training days with the test days, per column |
| **Airflow** (LocalExecutor) | Orchestrates the 7 tasks, maps the per-day tasks over the days, and limits Spark to one job at a time to fit 16 GB of RAM |
| **Docker Compose** | Runs Postgres, MLflow, Grafana and Airflow with the training job, so the stack starts with one command |
| **Postgres and Grafana** | Per-step run metrics, quality results and model metrics, with a dashboard and 5 alert rules |
| **PyTest** | Tests for the load, data checks, features, dataset versioning, models, registry gate, DAG and Compose files |

## How it works

```mermaid
flowchart TD
    raw[("Avazu train.csv<br/>40.4M rows")] -->|"load-hourly (PySpark)"| hourly[("Hourly Parquet tables<br/>dt=YYYY-MM-DD / hr=H")]

    subgraph dag ["Airflow DAG ctr_training"]
        direction TB
        wait["wait_for_data<br/>all 10 days present"] --> qc["quality_checks, per day<br/>schema, null rates, click rate"]
        qc --> build["build_training_set, per day<br/>click history from hours before each row"]
        build --> ds["build_dataset<br/>versioned split by day:<br/>train, validation, test"]
        ds --> exp["experiment<br/>scikit-learn baseline and a Keras sweep<br/>early stopping on validation log loss"]
        exp --> drift["drift_report<br/>Evidently, train days vs test days"]
        drift --> reg["register<br/>only if test log loss beats the champion"]
    end

    hourly --> wait
    ds --> sets[("Versioned Parquet datasets")]
    exp --> mlflow[("MLflow<br/>runs, sweeps, model registry")]
    drift --> mlflow
    reg --> mlflow
```

Each Airflow task is one command (`python -m ctr_pipeline <step>`), so every step also runs by hand without Airflow, and the DAG file holds no pipeline logic.

![Airflow graph view of a successful ctr_training run](docs/images/airflow-dag-graph.png)
*A full run in Airflow: 7 tasks, 24 task instances, all successful, 29 min 54 s.*

## The pipeline, step by step

### 1. Hourly tables (PySpark)

The raw CSV is read with an explicit schema in `FAILFAST` mode, so one malformed row stops the load instead of being dropped without a trace. Rows are written to Parquet partitioned as `dt=YYYY-MM-DD/hr=H`, which gives 240 hour folders, and the job checks that rows written equal rows read. `id` stays a string: it is an integer of up to 20 digits that would lose precision as a float. Reloading a day replaces only that day's folders.

### 2. Quality checks, one task per day

Each day is checked in a single Spark aggregation before anything reads it. A failing day stops the run.

| Check | Rule |
|---|---|
| `schema_matches_contract` | Every column has the name and type in the data contract |
| `hours_present` | All 24 hourly partitions exist |
| `min_rows_per_hour` | At least 5,000 rows in every hour |
| `min_rows_per_day` | At least 1,000,000 rows in the day |
| `required_columns_not_null` | No nulls in `id`, `click` or `hour` |
| `max_null_fraction` | At most 1% nulls in any column |
| `click_values_binary` | `click` is only 0 or 1 |
| `click_rate_in_range` | Day click rate between 0.10 and 0.25 |

### 3. Leakage-free click-history features

For each impression, the job counts earlier impressions and clicks for three keys: the app, the site and the device. For each key it writes prior impressions, prior clicks and a smoothed click rate:

```
ctr_smooth = (prior_clicks + 20 * global_prior_ctr) / (prior_impressions + 20)
```

- **The cutoff.** Counts include only hours strictly before the impression's hour. Rows in the same hour never see each other, because a live system would not have those clicks yet. A test builds a small fixture and checks that adding future rows changes no feature.
- **Smoothing.** A site seen 3 times with 1 click would otherwise get a click rate of 0.33. The prior pulls rare keys toward the global rate, and the global rate itself uses only earlier hours.
- **The device key.** Avazu's `device_id` is one placeholder value on most rows, so device history is keyed on `device_ip` plus `device_model` instead.
- **History start.** 21 Oct only provides history. Its own rows have no past, so training starts on 22 Oct.

### 4. Versioned dataset and sampling

`build_dataset` writes a manifest, not a copy: the days in each split, their row and click counts, and a content fingerprint of each day's files. The version name (`ds-77188fd09c1a`) is a hash of those fingerprints plus the feature settings, so the same data always gives the same version, and a changed row gives a new one.

Training and validation rows are sampled by a hash of each row's `id` (15% and 25%). The sample does not depend on file order, and it is uniform: clicks and non-clicks are kept at the same rate. Dropping only non-clicks would shift the model's predicted click rate and break the calibration check. Test days are scored in full.

### 5. Models

Both models read the same inputs: 20 categorical fields hashed into a fixed number of buckets (the hashing trick, so unseen IDs need no vocabulary), plus 6 numeric history features, standardised on the training rows.

- **Keras network.** All 20 hashed fields share one embedding table, which uses a twentieth of the memory of one table per field. The embeddings are concatenated with the numeric features and passed through dense layers of 64 and 32 units to a sigmoid output. The output bias starts at the logit of the training click rate, so the first predictions are already calibrated.
- **scikit-learn baseline.** Logistic regression (L2, lbfgs) on a sparse one-hot matrix of the same hashed slots plus the same numeric features.

### 6. Sweep and early stopping

The `experiment` task runs the baseline and 8 Keras trials (embedding size 8 or 16, 2^18 or 2^20 buckets, learning rate 0.001 or 0.003) as child runs of one MLflow parent run. All trials train on the same sample and are scored on the same validation rows. Each trial stops one epoch after validation log loss rises and keeps its best epoch's weights. The trial with the lowest validation log loss goes forward as the Keras candidate.

### 7. Drift report

Evidently compares 200,000 sampled rows of the training days with 200,000 rows of the test days: Wasserstein distance for numeric features and Jensen-Shannon distance for categories. The report, the per-column scores and the drifted share are logged to the same MLflow run.

### 8. Registration gate

Both candidates are scored on every test row (8.05M), and the better one is compared with the current `champion` on the same rows. It replaces the champion only if its log loss is lower by more than 0.0001, so rounding noise cannot churn the registry. The decision and its reason are written to MLflow tags and to Postgres.

![MLflow model registry showing ctr-model version 1 with the champion alias](docs/images/mlflow-registry.png)
*The registry after two runs: one version, tagged with its dataset version and test log loss, holding the `champion` alias.*

### 9. Monitoring

Every step writes its duration, status and row counts to Postgres. The quality results, per-day feature means and model metrics feed a Grafana dashboard with 5 alert rules: a slow step, a failed step, a low row count, feature drift, and predicted click rate more than 10% off the actual rate.

![Grafana dashboard after two pipeline runs](docs/images/grafana-dashboard.png)
*Grafana after two runs: step run time, rows per day, the quality checks for each day, and per-day feature means. Model panels show one point per run, because each run scores one test window.*

## Results

From one run of the `ctr_training` DAG in Docker Compose on a laptop (Apple M4, 16 GB), starting from an empty model registry, dataset version `ds-77188fd09c1a`. Every number below is read from MLflow, the dataset manifest or the Airflow task records of that run.

**Splits by day**

| Split | Days | Rows | Click rate | Rows used |
|---|---|---|---|---|
| Train | 22 to 27 Oct | 22,967,204 | 0.1754 | 3,445,314 (15% sample by id hash) |
| Validation | 28 Oct | 5,287,222 | 0.1522 | 1,323,770 (25% sample by id hash) |
| Test | 29 and 30 Oct | 8,051,546 | 0.1632 | all rows |

**Test days (29 and 30 Oct, 8,051,546 rows)**

| Model | AUC | Log loss | Mean predicted click rate | Actual click rate |
|---|---|---|---|---|
| Keras, best sweep trial | 0.7532 | 0.3860 | 0.1584 | 0.1632 |
| scikit-learn logistic regression | 0.7464 | 0.3897 | 0.1663 | 0.1632 |

The registry was empty, so the Keras trial, which had the lower test log loss of the two candidates, was registered as `ctr-model` version 1 and became the champion. The Keras model wins on log loss and AUC, but its mean prediction is 2.9% below the actual click rate, against 1.9% above for the baseline. Across 10 bins of predicted click rate, the Keras model's mean prediction and the actual click rate differ by at most 0.025, the largest gap being in the top bin (0.399 predicted, 0.424 actual).

**Sweep** (validation log loss on 28 Oct; early stopping with patience 1, at most 4 epochs)

| Trial | Embedding size | Hash buckets | Learning rate | Validation log loss | Epochs run | Best epoch |
|---|---|---|---|---|---|---|
| 0 | 8 | 2^18 | 0.001 | 0.36430 | 4 | 4 |
| 1 | 8 | 2^18 | 0.003 | 0.36382 | 3 | 2 |
| 2 | 8 | 2^20 | 0.001 | 0.36466 | 4 | 3 |
| **3** | **8** | **2^20** | **0.003** | **0.36365** | **3** | **2** |
| 4 | 16 | 2^18 | 0.001 | 0.36415 | 4 | 3 |
| 5 | 16 | 2^18 | 0.003 | 0.36381 | 2 | 1 |
| 6 | 16 | 2^20 | 0.001 | 0.36410 | 4 | 3 |
| 7 | 16 | 2^20 | 0.003 | 0.36370 | 3 | 2 |

The scikit-learn baseline scored 0.36621 on the same validation rows. A trial stops one epoch after validation loss rises and keeps its best epoch's weights; each trial's validation log loss is that of its best epoch.

**Evidently drift** (200,000 sampled rows of the train days against 200,000 of the test days): 6 of 12 columns drifted.

| Column | Test | Score | Drifted |
|---|---|---|---|
| site_prior_impr | Wasserstein distance (normed) | 1.471 | yes |
| app_prior_impr | Wasserstein distance (normed) | 1.260 | yes |
| app_ctr_smooth | Wasserstein distance (normed) | 0.193 | yes |
| device_prior_impr | Wasserstein distance (normed) | 0.159 | yes |
| site_ctr_smooth | Wasserstein distance (normed) | 0.157 | yes |
| app_category | Jensen-Shannon distance | 0.110 | yes |
| site_category | Jensen-Shannon distance | 0.067 | no |
| device_ctr_smooth | Wasserstein distance (normed) | 0.050 | no |
| device_conn_type | Jensen-Shannon distance | 0.034 | no |
| C1 | Jensen-Shannon distance | 0.016 | no |
| device_type | Jensen-Shannon distance | 0.013 | no |
| banner_pos | Jensen-Shannon distance | 0.005 | no |

The `*_prior_impr` columns count impressions since 21 Oct, so they are larger on later days by construction.

**Run time** (30 min 2 s in total)

| Task | Task instances | Time |
|---|---|---|
| wait_for_data | 1 | 1 min 38 s |
| quality_checks | 10 | 2 min 26 s |
| build_training_set | 9, one at a time | 13 min 44 s |
| build_dataset | 1 | 12 s |
| experiment | 1 | 10 min 17 s |
| drift_report | 1 | 32 s |
| register | 1 | 1 min 10 s |

**Running it again.** A second full run rebuilt every day's training set and gave the same dataset version, `ds-77188fd09c1a`, because the version hashes each day's content fingerprint and feature settings rather than when the files were written. Its validation and test metrics matched the first run to the last digit (best trial test log loss 0.386016678784144 both times), and its candidate tied the champion, so the registry still holds one version.

**Monitoring (extra).** Postgres and Grafana also keep per-run metrics with alerts. The DAG does not run the older per-day drift step, so the Grafana drift panel and its alert stay empty on pipeline runs; the drill below writes test rows to show each alert works. `make alert-drill` writes one broken monitoring row per alert, waits for Grafana, then removes the rows. Measured run:

| Alert | Fired after | Back to normal after |
|---|---|---|
| Pipeline step took too long | 50 s | 120 s |
| Pipeline step failed | 40 s | 110 s |
| Training set row count too low | 40 s | 50 s |
| Input feature drift | 40 s | 110 s |
| Predicted click rate off from actual | 40 s | 50 s |

## Design decisions

| Decision | Alternative | Why this one |
|---|---|---|
| Split by day: train 22 to 27, validate 28, test 29 and 30 Oct | Random split of all rows | A random split trains on rows from the same hours it tests on, which inflates every score |
| History from hours strictly before the impression's hour | Include the same hour | A live system has not seen those clicks yet; including them leaks the label |
| Device key `device_ip` + `device_model` | `device_id` | `device_id` is one placeholder value on most rows, so it would merge most devices into one |
| Uniform sample by id hash | Downsample non-clicks | Downsampling one class shifts predicted click rates and breaks calibration |
| Promote on log loss | Promote on AUC | Predicted CTR is multiplied by the bid, so calibration matters as much as ranking |
| Dataset version from content fingerprints | Version from build time | A rebuild of the same data must give the same version, or reruns look like new datasets |
| Hashing trick | Vocabulary per field | New `site_id` and `app_id` values keep appearing; hashing needs no vocabulary and has fixed memory |
| One shared embedding table | One table per field | 20 times less memory for the same bucket count |
| Thin DAG, one CLI command per task | Logic inside Airflow operators | Every step can be run and tested without Airflow |
| LocalExecutor, one Spark job at a time | Celery workers | Fits a 16 GB laptop; no Redis or worker containers |

## Testing

171 tests, run with `make test`. They cover:

- **Load:** a malformed row fails the load, rows in equal rows out, `id` stays a string, a rerun does not duplicate rows, and the query plan prunes partitions.
- **Quality checks:** each check fails for the right reason on a deliberately broken day.
- **Features:** no feature uses its own hour or later, rows in the same hour do not see each other, smoothing values, an identical rebuild.
- **Datasets:** disjoint, time-ordered splits, content-based versions, sampling independent of file order.
- **Models:** hashing stability, network shape and initial bias, the baseline's design matrix, metrics and calibration bins.
- **Registry gate:** the first candidate becomes champion, a worse candidate is not registered, only the better of two candidates is registered, and an identical rerun changes nothing.
- **Wiring:** the DAG's tasks and order, the Compose file, and the Grafana dashboard and alert thresholds against the config.

## Repository layout

```
dags/ctr_training.py          Airflow DAG: one CLI call per task
src/ctr_pipeline/
  hourly_load.py              CSV to hourly Parquet
  quality_checks.py           8 checks per day
  features.py                 leakage-free click history
  fingerprint.py, dataset.py  content fingerprints, versioned splits, id-hash sampling
  models/                     hashing, Keras network, scikit-learn baseline, metrics
  experiment.py               baseline and sweep as nested MLflow runs
  drift_report.py             Evidently report
  promotion.py                registration gate
  monitoring.py               Postgres metrics for Grafana
  cli.py                      python -m ctr_pipeline <step>
docker/                       Airflow and MLflow images, Grafana dashboards and alert rules
tests/                        PyTest suite
```

## Setup

Needs Docker, [uv](https://docs.astral.sh/uv/) and about 25 GB of free disk.

```bash
git clone https://github.com/DragonSonBlaze/ctr-training-pipeline.git && cd ctr-training-pipeline
make env      # creates .env; change the passwords in it
make sync     # Python 3.12 environment for the tests
```

Download `train.gz` from the competition's Data tab (needs a Kaggle account and accepting the rules), then:

```bash
mv ~/Downloads/train.gz data/raw/
make data                    # decompress to data/raw/train.csv
make up monitoring-init      # build and start Postgres, MLflow, Grafana and Airflow
make load                    # build the hourly Parquet tables
make pipeline                # trigger the Airflow DAG
```

| Service | URL |
|---|---|
| Airflow | http://localhost:8080 (no login; reachable from this machine only) |
| MLflow | http://localhost:5001 |
| Grafana | http://localhost:3000 (login from `.env`) |

Run the tests with `make test`. `make` alone lists every command.

## Limitations

- **Label timing.** In Avazu the click label sits on the impression row. In a real ad system the click arrives later and is joined to its impression within an attribution window, so labels for the latest hours stay incomplete until that window closes.
- **Batch only.** The hourly tables come from a batch load of a static file, not from a stream.
- **One machine.** Spark runs in local mode. On a cluster, hot keys such as the most common `site_id` and `app_id` values would need skew handling in the history aggregations.
- **No serving.** The pipeline ends at the registry. Nothing serves predictions.
- **Alerts.** Grafana alerts show on its Alerting page only; no notification channel is set up. The per-day drift panel is filled only by the alert drill.

## Status

Working: PySpark data preparation and quality checks, versioned datasets split by day, the scikit-learn baseline, the Keras model and its sweep in MLflow, registration only on lower test log loss, Evidently drift reports and calibration per run, the Airflow DAG in Docker Compose, and the PyTest suite.
Not yet: notifications from the Grafana alerts (they show in Grafana's Alerting page only).
