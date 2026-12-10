"""Tests for the lab 4 MCP client factory and the cluster lookup."""

import os

import boto3
import pytest
from botocore.stub import Stubber

from workshop_common.tools import analytics

CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apgpg-cluster"
SECRET_ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    monkeypatch.setenv("AWS_REGION", "us-west-2")


def test_the_server_arguments_are_read_only_and_enforce_least_privilege():
    arguments = analytics.server_arguments(CLUSTER_ARN, SECRET_ARN, "us-east-2")

    assert arguments == [
        "--connection_method", "RDS_API",
        "--db_type", "APG",
        "--db_cluster_arn", CLUSTER_ARN,
        "--secret_arn", SECRET_ARN,
        "--database", "postgres",
        "--region", "us-east-2",
        "--privilege_check", "enforce",
    ]  # fmt: skip
    assert "--allow_write_query" not in arguments


def test_the_launch_command_runs_the_locked_project_and_never_fetches_latest():
    command = analytics.server_command(["--privilege_check", "enforce"])

    assert command[:2] == ["uv", "run"]
    assert "--locked" in command and "--project" in command
    assert str(analytics.SERVER_DIR) in command
    assert command[command.index("awslabs.postgres-mcp-server") + 1 :] == [
        "--privilege_check",
        "enforce",
    ]
    assert "uvx" not in command and not any("latest" in part for part in command)


def test_a_client_is_built_from_the_environment(configured):
    client = analytics.mcp_client()

    assert not isinstance(client, dict)
    assert type(client).__name__ == "MCPClient"


@pytest.mark.parametrize("missing", ["DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN"])
def test_a_missing_variable_returns_the_error_dict_naming_module_5_task_1(
    configured, monkeypatch, missing
):
    monkeypatch.delenv(missing)

    problem = analytics.mcp_client()

    assert missing in problem["error"]
    assert "module 5" in problem["fix"] and "task 1" in problem["fix"]


def test_a_malformed_cluster_arn_returns_the_error_dict(configured, monkeypatch):
    monkeypatch.setenv("DB_CLUSTER_ARN", "apgpg-cluster")

    problem = analytics.mcp_client()

    assert "DB_CLUSTER_ARN" in problem["error"] and "apgpg-cluster" in problem["error"]
    assert "fix" in problem


def test_the_server_region_is_the_clusters_not_the_model_region(configured):
    assert analytics.cluster_region(CLUSTER_ARN) == "us-east-2"
    assert analytics.cluster_region("arn:aws:rds:us-west-2:1:db:x") is None


def clear_aws_variables(monkeypatch):
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)


def test_only_aws_variables_reach_the_server_process(monkeypatch):
    clear_aws_variables(monkeypatch)
    monkeypatch.setenv("AWS_PROFILE", "workshop")
    monkeypatch.setenv("PGPASSWORD", "do-not-forward")

    forwarded = analytics.server_environment()

    assert forwarded["AWS_PROFILE"] == "workshop"
    assert "PGPASSWORD" not in forwarded


def test_the_server_logs_at_warning_so_the_terminal_shows_only_problems(monkeypatch):
    clear_aws_variables(monkeypatch)
    monkeypatch.setenv("AWS_PROFILE", "workshop")
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    monkeypatch.setenv("PGPASSWORD", "do-not-forward")
    monkeypatch.setenv("LOGURU_LEVEL", "DEBUG")

    forwarded = analytics.server_environment()

    assert forwarded["LOGURU_LEVEL"] == "WARNING"
    assert set(forwarded) == {"AWS_PROFILE", "AWS_REGION", "LOGURU_LEVEL"}


def stubbed_rds(response=None, error=None):
    client = boto3.client(
        "rds", region_name="us-east-2", aws_access_key_id="t", aws_secret_access_key="t"
    )
    stubber = Stubber(client)
    expected = {"DBClusterIdentifier": "apgpg-cluster"}
    if error:
        stubber.add_client_error("describe_db_clusters", error, expected_params=expected)
    else:
        stubber.add_response("describe_db_clusters", response, expected)
    stubber.activate()
    return client


def test_the_connection_details_name_the_cluster_endpoint_the_server_keys_on(configured):
    client = stubbed_rds({"DBClusters": [{"Endpoint": "apgpg-cluster.cluster-x.rds.example"}]})

    details = analytics.connection_details(rds_client=client)

    assert details == {
        "connection_method": "rdsapi",
        "cluster_identifier": "apgpg-cluster",
        "db_endpoint": "apgpg-cluster.cluster-x.rds.example",
        "database": "postgres",
    }


def test_a_cluster_that_cannot_be_described_returns_the_error_dict(configured):
    client = stubbed_rds(error="DBClusterNotFoundFault")

    problem = analytics.connection_details(rds_client=client)

    assert "apgpg-cluster" in problem["error"] and "fix" in problem


def test_the_connection_details_need_the_cluster_arn(monkeypatch):
    monkeypatch.delenv("DB_CLUSTER_ARN", raising=False)

    problem = analytics.connection_details()

    assert "DB_CLUSTER_ARN" in problem["error"] and "module 5" in problem["fix"]
