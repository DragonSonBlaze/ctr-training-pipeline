"""Checks on docker-compose.yml that read the YAML only, so no Docker is needed."""

import re
from typing import Any
from urllib.parse import urlparse

import yaml

from ctr_pipeline import config

COMPOSE_PATH = config.REPO_ROOT / "docker-compose.yml"
AIRFLOW_SERVICES = (
    "airflow-init",
    "airflow-scheduler",
    "airflow-dag-processor",
    "airflow-api-server",
)
# Services that run the DAG's tasks and the API, so they need the same settings
RUNTIME_AIRFLOW_SERVICES = ("airflow-scheduler", "airflow-api-server")
SECRET_KEY_HINTS = ("PASSWORD", "SECRET")
USERINFO_PATTERN = re.compile(r"://([^@\s\"'/]+)@")


def _services() -> dict[str, dict[str, Any]]:
    # PyYAML resolves the x-airflow-common anchor and its merge keys, so each Airflow
    # service shows its full settings here.
    compose = yaml.safe_load(COMPOSE_PATH.read_text())
    return compose["services"]


def _env(service: str) -> dict[str, str]:
    environment = _services()[service].get("environment", {})
    assert isinstance(environment, dict), f"{service} environment must be a mapping"
    return {key: str(value) for key, value in environment.items()}


def test_airflow_services_exist() -> None:
    services = _services()
    for name in AIRFLOW_SERVICES:
        assert name in services, f"{name} is missing from docker-compose.yml"


def test_every_port_is_bound_to_localhost() -> None:
    for name, service in _services().items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} beyond localhost"


def test_airflow_uses_local_executor_and_compose_postgres() -> None:
    for name in AIRFLOW_SERVICES:
        env = _env(name)
        assert env["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor", name
        host = urlparse(env["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"]).hostname
        assert host == "postgres", f"{name} connects to {host}, expected postgres"


def test_training_job_points_at_compose_services() -> None:
    for name in RUNTIME_AIRFLOW_SERVICES:
        env = _env(name)
        assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000", name
        host = urlparse(env["CTR_MONITORING_DSN"]).hostname
        assert host == "postgres", f"{name} monitoring DSN uses {host}, expected postgres"


def test_tasks_reach_the_api_server_by_service_name() -> None:
    env = _env("airflow-scheduler")
    url = env["AIRFLOW__CORE__EXECUTION_API_SERVER_URL"]
    assert url == "http://airflow-api-server:8080/execution/"
    host = urlparse(url).hostname
    assert host in _services(), f"Execution API host {host} is not a service in docker-compose.yml"


def test_airflow_waits_for_init_and_postgres() -> None:
    services = _services()
    for name in RUNTIME_AIRFLOW_SERVICES:
        depends_on = services[name]["depends_on"]
        assert depends_on["airflow-init"]["condition"] == "service_completed_successfully", name
        assert depends_on["postgres"]["condition"] == "service_healthy", name


def test_no_secret_literals() -> None:
    text = COMPOSE_PATH.read_text()
    for name in _services():
        for key, value in _env(name).items():
            if any(hint in key.upper() for hint in SECRET_KEY_HINTS):
                assert value.startswith("${") and value.endswith("}"), f"{name} {key} is a literal"
    for match in USERINFO_PATTERN.finditer(text):
        userinfo = match.group(1)
        if ":" in userinfo:
            password = userinfo.split(":", 1)[1]
            assert password.startswith("${"), f"literal password in URL: {match.group(0)}"


def test_dockerignore_excludes_data_and_venvs() -> None:
    lines = {
        line.strip()
        for line in (config.REPO_ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    for pattern in ("data/", ".venv/", ".git/"):
        assert pattern in lines, f".dockerignore must exclude {pattern}"


def test_mlflow_accepts_the_service_name_and_localhost_only() -> None:
    command = _services()["mlflow"]["command"]
    entries = [str(item) for item in command if str(item).startswith("--allowed-hosts=")]
    assert len(entries) == 1, "mlflow must set --allowed-hosts exactly once"
    hosts = entries[0].split("=", 1)[1].split(",")
    assert "mlflow:5000" in hosts, "Airflow tasks reach MLflow as mlflow:5000"
    assert "localhost:*" in hosts, "the Mac reaches MLflow through localhost"
    assert "*" not in hosts, "--allowed-hosts must not accept every host"


def test_airflow_spark_driver_memory_fits_the_docker_vm() -> None:
    env = _env("airflow-scheduler")
    assert env["SPARK_DRIVER_MEMORY"] == "${AIRFLOW_SPARK_DRIVER_MEMORY:-4g}"
