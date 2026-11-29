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

From one run of the `ctr_training` DAG in Docker Compose on a laptop (Apple M4, 16 GB), dataset version `ds-fdd1397b7602`. Every number below is read from MLflow, the dataset manifest or the Airflow task records of that run.

**Splits by day**

| Split | Days | Rows | Click rate | Rows used |
|---|---|---|---|---|
| Train | 22 to 27 Oct | 22,967,204 | 0.1754 | 3,445,081 (15% uniform sample) |
| Validation | 28 Oct | 5,287,222 | 0.1522 | 1,321,806 (25% uniform sample) |
| Test | 29 and 30 Oct | 8,051,546 | 0.1632 | all rows |

**Test days (29 and 30 Oct, 8,051,546 rows)**

| Model | AUC | Log loss | Mean predicted click rate | Actual click rate |
|---|---|---|---|---|
| Keras, best sweep trial | 0.7535 | 0.3856 | 0.1626 | 0.1632 |
| scikit-learn logistic regression | 0.7466 | 0.3895 | 0.1664 | 0.1632 |

There was no champion yet, so the Keras trial was registered as `ctr-model` version 1. The baseline lost on test log loss. Across 10 bins of predicted click rate (mean predictions from 0.013 to 0.403), the actual click rate of the Keras model's test rows stayed within 0.02 of the mean prediction in every bin.

**Sweep** (validation log loss on 28 Oct; early stopping with patience 1, at most 4 epochs)

| Trial | Embedding size | Hash buckets | Learning rate | Validation log loss | Epochs run | Best epoch |
|---|---|---|---|---|---|---|
| 0 | 8 | 2^18 | 0.001 | 0.36379 | 4 | 4 |
| **1** | **8** | **2^18** | **0.003** | **0.36261** | **3** | **2** |
| 2 | 8 | 2^20 | 0.001 | 0.36402 | 4 | 3 |
| 3 | 8 | 2^20 | 0.003 | 0.36337 | 3 | 2 |
| 4 | 16 | 2^18 | 0.001 | 0.36341 | 4 | 3 |
| 5 | 16 | 2^18 | 0.003 | 0.36329 | 3 | 2 |
| 6 | 16 | 2^20 | 0.001 | 0.36330 | 4 | 3 |
| 7 | 16 | 2^20 | 0.003 | 0.36340 | 3 | 2 |

The scikit-learn baseline scored 0.36576 on the same validation rows. The trials at learning rate 0.003 stopped after epoch 3, when validation loss rose, and kept their epoch 2 weights. Each trial's validation log loss is that of its best epoch.

**Evidently drift** (200,000 sampled rows of the train days against 200,000 of the test days): 6 of 12 columns drifted.

| Column | Test | Score | Drifted |
|---|---|---|---|
| site_prior_impr | Wasserstein distance (normed) | 1.476 | yes |
| app_prior_impr | Wasserstein distance (normed) | 1.261 | yes |
| app_ctr_smooth | Wasserstein distance (normed) | 0.191 | yes |
| site_ctr_smooth | Wasserstein distance (normed) | 0.158 | yes |
| device_prior_impr | Wasserstein distance (normed) | 0.157 | yes |
| app_category | Jensen-Shannon distance | 0.112 | yes |
| site_category | Jensen-Shannon distance | 0.068 | no |
| device_ctr_smooth | Wasserstein distance (normed) | 0.055 | no |
| device_conn_type | Jensen-Shannon distance | 0.034 | no |
| C1 | Jensen-Shannon distance | 0.014 | no |
| device_type | Jensen-Shannon distance | 0.012 | no |
| banner_pos | Jensen-Shannon distance | 0.006 | no |

The `*_prior_impr` columns count impressions since 21 Oct, so they are larger on later days by construction.

**Run time** of a full run (the second run below, 59.9 minutes in total)

| Task | Task instances | Time |
|---|---|---|
| wait_for_data | 1 | 2 min 2 s |
| quality_checks | 10 | 3 min 27 s |
| build_training_set | 9, one at a time | 38 min 30 s |
| build_dataset | 1 | 46 s |
| experiment | 1 | 12 min 2 s |
| drift_report | 1 | 19 s |
| register | 1 | 2 min 40 s |

In the first run the nine training-set builds took 22 min 16 s; during the second, another project's tests were running on the same laptop.

**Running it again.** A second full run produced identical metrics to the last digit (Keras test log loss 0.3856163698375701 both times). Its candidate tied the champion, so the champion was kept and the registry still holds one version. The dataset version did change (`ds-986dd6ba7fb1`): rebuilding the daily training sets writes new manifests with a new creation time, and the version hashes those manifests, although every split's row and click counts were the same.

**Monitoring (extra).** Postgres and Grafana also keep per-run metrics with alerts. `make alert-drill` writes one broken monitoring row per alert, waits for Grafana, then removes the rows. Measured run:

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
