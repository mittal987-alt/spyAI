"""
tests/test_devops_platform.py
Comprehensive verification suite for Phase 7 DevOps, Containerization,
Prometheus Telemetry, and CI/CD infrastructure.
"""
from __future__ import annotations

import pathlib
import yaml
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.telemetry import MetricsRegistry, metrics_registry


@pytest.fixture
def client():
    return TestClient(app)


def test_metrics_registry_unit():
    """Unit test for custom in-memory OpenMetrics exporter."""
    reg = MetricsRegistry()
    reg.register_counter("test_counter", "A counter for tests")
    reg.register_gauge("test_gauge", "A gauge for tests")

    reg.inc_counter("test_counter", 2.5, labels={"service": "api", "env": "test"})
    reg.set_gauge("test_gauge", 99.9, labels={"node": "worker-1"})

    exported = reg.export_openmetrics()

    assert "# HELP test_counter A counter for tests" in exported
    assert "# TYPE test_counter counter" in exported
    assert 'test_counter{env="test",service="api"} 2.5' in exported

    assert "# HELP test_gauge A gauge for tests" in exported
    assert "# TYPE test_gauge gauge" in exported
    assert 'test_gauge{node="worker-1"} 99.9' in exported
    assert exported.endswith("# EOF\n")


def test_metrics_endpoint_integration(client):
    """Test that /metrics endpoint returns standard Prometheus exposition text."""
    # First invoke an endpoint to trigger telemetry recording
    client.get("/health")

    res = client.get("/metrics")
    assert res.status_code == 200
    assert "text/plain" in res.headers["content-type"]

    body = res.text
    # Verify core registered metrics are present
    assert "modelautopsy_http_requests_total" in body
    assert "modelautopsy_http_request_latency_seconds" in body
    assert "modelautopsy_drift_detections_total" in body
    assert "modelautopsy_rca_incidents_total" in body
    assert "modelautopsy_llm_tokens_total" in body
    assert "# EOF" in body


def test_telemetry_records_requests(client):
    """Test that incoming requests are recorded by PrometheusTelemetryMiddleware."""
    # Call health check
    res = client.get("/health")
    assert res.status_code == 200

    metrics_text = client.get("/metrics").text
    assert 'modelautopsy_http_requests_total{endpoint="/health",method="GET",status="200"}' in metrics_text


def test_root_dockerfile_structure():
    """Verify backend Dockerfile follows multi-stage hardened conventions."""
    dockerfile_path = pathlib.Path("Dockerfile")
    assert dockerfile_path.exists(), "Dockerfile must exist"

    content = dockerfile_path.read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in content
    assert "FROM python:3.12-slim AS runtime" in content
    assert "useradd" in content
    assert "USER appuser" in content
    assert "HEALTHCHECK" in content
    assert "uvicorn" in content


def test_frontend_docker_and_nginx():
    """Verify frontend Dockerfile and NGINX reverse-proxy configuration."""
    fe_dockerfile = pathlib.Path("frontend/Dockerfile")
    fe_nginx = pathlib.Path("frontend/nginx.conf")

    assert fe_dockerfile.exists(), "frontend/Dockerfile must exist"
    assert fe_nginx.exists(), "frontend/nginx.conf must exist"

    fe_docker_content = fe_dockerfile.read_text(encoding="utf-8")
    assert "AS builder" in fe_docker_content
    assert "AS runtime" in fe_docker_content
    assert "nginx" in fe_docker_content

    nginx_content = fe_nginx.read_text(encoding="utf-8")
    assert "location / {" in nginx_content
    assert "location /api/ {" in nginx_content
    assert "location /metrics {" in nginx_content
    assert "proxy_pass http://api:8000" in nginx_content


def test_docker_compose_configurations():
    """Verify docker-compose.yml and docker-compose.prod.yml are valid YAML with required services."""
    compose_path = pathlib.Path("docker-compose.yml")
    prod_path = pathlib.Path("docker-compose.prod.yml")

    assert compose_path.exists(), "docker-compose.yml must exist"
    assert prod_path.exists(), "docker-compose.prod.yml must exist"

    with open(compose_path, "r", encoding="utf-8") as f:
        compose_data = yaml.safe_load(f)

    services = compose_data.get("services", {})
    required_services = ["api", "postgres", "redis", "frontend", "prometheus"]
    for svc in required_services:
        assert svc in services, f"Service {svc} must be defined in docker-compose.yml"

    # Verify healthchecks on core services
    assert "healthcheck" in services["postgres"]
    assert "healthcheck" in services["redis"]
    assert "healthcheck" in services["api"]

    with open(prod_path, "r", encoding="utf-8") as f:
        prod_data = yaml.safe_load(f)
    assert "services" in prod_data


def test_prometheus_configurations():
    """Verify Prometheus scrape and alerting YAML files."""
    prom_yml = pathlib.Path("prometheus/prometheus.yml")
    alerts_yml = pathlib.Path("prometheus/alert_rules.yml")

    assert prom_yml.exists(), "prometheus/prometheus.yml must exist"
    assert alerts_yml.exists(), "prometheus/alert_rules.yml must exist"

    with open(prom_yml, "r", encoding="utf-8") as f:
        prom_data = yaml.safe_load(f)
    assert "scrape_configs" in prom_data
    scrape_jobs = [j.get("job_name") for j in prom_data["scrape_configs"]]
    assert "modelautopsy-api" in scrape_jobs

    with open(alerts_yml, "r", encoding="utf-8") as f:
        alert_data = yaml.safe_load(f)
    assert "groups" in alert_data
    assert len(alert_data["groups"]) > 0


def test_ci_cd_workflow():
    """Verify GitHub Actions CI/CD configuration."""
    ci_yml = pathlib.Path(".github/workflows/ci.yml")
    assert ci_yml.exists(), ".github/workflows/ci.yml must exist"

    with open(ci_yml, "r", encoding="utf-8") as f:
        ci_data = yaml.safe_load(f)

    jobs = ci_data.get("jobs", {})
    assert "backend-test" in jobs
    assert "frontend-check" in jobs
    assert "container-validate" in jobs
