from __future__ import annotations

import pytest
from docker.errors import DockerException

from tests.utils import ContainerExecutor

POSTGRES_USER = "postgres"
POSTGRES_PASSWORD = "postgres"
POSTGRES_DB = "test"
POSTGRES_PORT = 5432


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=True,
        help="run integration tests",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: marks tests that require external services like Docker")


@pytest.fixture(scope="class")
def container_executor():
    try:
        yield ContainerExecutor()
    except DockerException:
        pytest.skip("Docker daemon is not available")


@pytest.fixture(scope="class")
def postgres(container_executor):
    environment = {
        "POSTGRES_USER": POSTGRES_USER,
        "POSTGRES_PASSWORD": POSTGRES_PASSWORD,
        "POSTGRES_DB": POSTGRES_DB,
    }
    volumes = {}
    with container_executor.run_wait_up(
        "postgres:15-alpine",
        name="db",
        ports={str(POSTGRES_PORT): str(POSTGRES_PORT)},
        environment=environment,
        volumes=volumes,
        healthcheck={
            "test": ["CMD-SHELL", "pg_isready -U postgres"],
            "interval": 1_000_000_000,  # 1s
            "timeout": 1_000_000_000,  # 1s
            "retries": 10,
        },
    ) as container:
        yield container
