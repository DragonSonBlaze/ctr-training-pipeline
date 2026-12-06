# Click-Through Rate (CTR) Prediction Pipeline

Turns 10 days of mobile ad logs into versioned training datasets split by day, trains a TensorFlow (Keras) click model against a scikit-learn logistic regression baseline, tunes it with tracked sweeps, and registers a new model only when its log loss beats the current one. A prototype that runs locally with Docker Compose.

- **Data:** [Avazu CTR](https://www.kaggle.com/competitions/avazu-ctr-prediction) `train.gz`, 40.4M ad impressions over 10 days (21 to 30 Oct 2014), each labelled clicked or not.
- **Stack:** Python, PySpark, TensorFlow (Keras), scikit-learn, Airflow, MLflow, Evidently, Docker, PyTest.
- **Models:** a Keras network with feature hashing and embeddings, and a scikit-learn logistic regression baseline, compared on AUC and log loss. Split by day: train 22 to 27 Oct, validation 28 Oct, test 29 and 30 Oct.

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

Each Airflow task is one command (`python -m ctr_pipeline <step>`), so every step also runs by hand without Airflow. Airflow, MLflow and the training job run in Docker Compose.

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

## Status

Working: PySpark data preparation and quality checks, versioned datasets split by day, the scikit-learn baseline, the Keras model and its sweep in MLflow, registration only on lower test log loss, Evidently drift reports and calibration per run, the Airflow DAG in Docker Compose, and the PyTest suite.
Not yet: notifications from the Grafana alerts (they show in Grafana's Alerting page only).
