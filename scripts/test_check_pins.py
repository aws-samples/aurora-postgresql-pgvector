"""Tests for scripts/check_pins.py. Run: python3 -m pytest -q scripts/test_check_pins.py."""

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LAB = "02-agentic-rag"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_pins", REPO / "scripts" / "check_pins.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD_LAB_DIRS = load_checker().REMOVED_LAB_DIRS


@pytest.fixture
def checker(tmp_path, monkeypatch):
    module = load_checker()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "SCANNED_PATHS", (LAB,))
    return module


def write(tmp_path, relative, text):
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def notebook(*sources):
    cells = [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": source.splitlines(keepends=True)} for source in sources]
    return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def problems_for(checker, tmp_path, relative, text):
    write(tmp_path, f"{LAB}/{relative}", text)
    return checker.collect_problems()


# --- thinking ---------------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    '"thinking": {"type": "enabled"}',
    "thinking={'type': 'disabled'}",
    'additional = {"thinking": {"type": "adaptive"}}',
    "thinking = 'off'",
])
def test_any_thinking_key_is_flagged(checker, tmp_path, line):
    found = problems_for(checker, tmp_path, "a.py", line + "\n")
    assert any(p.startswith(f"{LAB}/a.py:1: thinking parameter") for p in found), found


def test_thinking_prose_without_assignment_passes(checker, tmp_path):
    assert problems_for(checker, tmp_path, "a.md", "Sonnet 5.5 does its own thinking.\n") == []


# --- notebooks --------------------------------------------------------------------------------

def test_notebook_sampling_is_found_per_cell_and_line(checker, tmp_path):
    cell = 'import json\nbody = {\n    "temperature": 0.5,\n}\n'
    found = problems_for(checker, tmp_path, "n.ipynb", notebook("x = 1\n", cell))
    assert f"{LAB}/n.ipynb:cell 1:line 3: sampling parameter on a Claude call" in found


def test_notebook_index_parsing_is_found(checker, tmp_path):
    cell = 'text = body["content"][0]["text"]\n'
    found = problems_for(checker, tmp_path, "n.ipynb", notebook(cell))
    assert f"{LAB}/n.ipynb:cell 0:line 1: index-based Claude output parsing" in found


def test_notebook_outputs_are_not_scanned(checker, tmp_path):
    nb = json.loads(notebook("x = 1\n"))
    nb["cells"][0]["outputs"] = [{"output_type": "stream", "text": ['"temperature": 0.5']}]
    assert problems_for(checker, tmp_path, "n.ipynb", json.dumps(nb)) == []


def test_invalid_notebook_json_is_a_problem(checker, tmp_path):
    found = problems_for(checker, tmp_path, "n.ipynb", "{not json")
    assert [p for p in found if p.startswith(f"{LAB}/n.ipynb: invalid notebook JSON")]


# --- sampling ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "SELECT temperature, humidity FROM weather;",
    "Lower the temperature, then rerun the cell.",
    "WHERE reading_temperature_c IS NULL",
    "the top_k, top_p knobs are not used",
])
def test_sampling_rule_ignores_prose_and_sql(checker, tmp_path, text):
    assert problems_for(checker, tmp_path, "a.sql", text + "\n") == []


@pytest.mark.parametrize("text", [
    "temperature = 0.5",
    "client.converse(temperature=0.2)",
    'cfg = {"temperature": 0.7}',
    "cfg = {'temperature' : 0.7}",
    "SELECT jsonb_build_object('temperature', 0.5, 'maxTokens', 10);",
    "SELECT json_build_object('temperature', 0.5);",
    'inferenceConfig={"maxTokens": 10, "topP": 0.9}',
    'model_kwargs = {"top_k": 5}',
    "model_kwargs=dict(top_p=0.9)",
    '"topK": 40,',
])
def test_sampling_rule_flags_assignments_and_keys(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.py", text + "\n")
    assert f"{LAB}/a.py:1: sampling parameter on a Claude call" in found


@pytest.mark.parametrize("text", [
    "BedrockModel(model_id=M, top_p=0.9)",
    "BedrockModel(model_id=M, top_k=40)",
    "BedrockModel(model_id=M, temperature=0.3)",
    "model = BedrockModel(\n    topP = 0.9,\n)",
    "BedrockModel(model_id=m, top_k=5)",
    "client.converse(inferenceConfig={'topK': 5})",
    "client.converse(inferenceConfig=dict(topK=5))",
    "temperature=0.2",
    "top_p=0.9",
    "topP=0.9",
])
def test_bare_sampling_keyword_argument_is_flagged(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.py", text + "\n")
    assert any(p.endswith(": sampling parameter on a Claude call") for p in found), found


@pytest.mark.parametrize("text", [
    "TOP_K = 5",
    "top_k = 5",
    "def search(q, top_k=5):",
    "retrieve(topK=3)",
    "search(query, top_k=5)",
    "docs = retriever.retrieve(q, topK = 3)",
    'client.retrieve(knowledgeBaseId=kb, retrievalQuery={"text": q}, retrievalConfiguration='
    '{"vectorSearchConfiguration": {"numberOfResults": 5}})',
])
def test_top_k_outside_a_model_call_is_not_sampling(checker, tmp_path, text):
    assert problems_for(checker, tmp_path, "a.py", text + "\n") == []


@pytest.mark.parametrize("text", [
    "m = BedrockModel(model_id=M, top_k=5)",
    "x = dict(inferenceConfig=dict(topK=5))",
    "kw = additional_model_request_fields=dict(top_k=5)",
    "additionalModelRequestFields = dict(topK=5)",
    "body = dict(anthropic_version=V, top_k=5)",
    "model_kwargs=dict(top_k=5)",
])
def test_top_k_in_a_model_call_line_is_sampling(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.py", text + "\n")
    assert f"{LAB}/a.py:1: sampling parameter on a Claude call" in found


def test_bare_sampling_keyword_in_notebook_cell_is_flagged(checker, tmp_path):
    found = problems_for(checker, tmp_path, "n.ipynb", notebook("x = 1", "m = Model(top_p=0.9)"))
    assert f"{LAB}/n.ipynb:cell 1:line 1: sampling parameter on a Claude call" in found


@pytest.mark.parametrize("text", [
    "SELECT * FROM top_k(q, 5);",
    "SELECT hybrid(query, top_k => 5);",
    "if top_k == 5:",
    "WHERE temperature == 1",
])
def test_sampling_rule_ignores_comparisons_and_sql_named_arguments(checker, tmp_path, text):
    assert problems_for(checker, tmp_path, "a.sql", text + "\n") == []


# --- index parsing ----------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "text = content[0]['text']",
    "text = response.content[0].text",
    'text = body["content"][0]["text"]',
    "SELECT r -> 'content' -> 0 ->> 'text' FROM t;",
    "SELECT r->'content'->0 FROM t;",
    "text = result['Content'][0]",
    "text = result.CONTENT[0]",
])
def test_index_parsing_is_flagged_in_py_and_sql(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.py", text + "\n")
    assert f"{LAB}/a.py:1: index-based Claude output parsing" in found


@pytest.mark.parametrize("text", [
    "first = page_content[0]",
    "first = document_content[0]",
    "first = doc.page_content[0]",
])
def test_content_suffix_names_are_not_index_parsing(checker, tmp_path, text):
    assert problems_for(checker, tmp_path, "a.py", text + "\n") == []


def test_content_without_index_zero_passes(checker, tmp_path):
    assert problems_for(checker, tmp_path, "a.py", "blocks = message['content']\n") == []


# --- scan roots -------------------------------------------------------------------------------

def test_missing_scan_root_is_a_problem(checker, tmp_path):
    assert checker.collect_problems() == [f"{LAB}: scan root missing"]


def test_scanned_paths_cover_python_project_files():
    module = load_checker()
    for name in ("pyproject.toml", "uv.lock", "workshop_common", "04-mcp-data-agent",
                 "06-capstone-multi-agent"):
        assert name in module.SCANNED_PATHS
    assert "06-capstone-multi-agent/" in module.SDK_BANNED_PREFIXES
    for name in ("tests", "scripts"):
        assert name not in module.SCANNED_PATHS


# --- model IDs in IAM policies ----------------------------------------------------------------

SONNET_PROFILE_ARN = (
    "arn:aws:bedrock:<Region>:<account-id>:inference-profile/global.anthropic.claude-sonnet-5-5"
)


@pytest.mark.parametrize("resource", [
    "arn:aws:bedrock:<Region>::foundation-model/anthropic.claude-sonnet-5-5",
    "arn:aws:bedrock:::foundation-model/anthropic.claude-sonnet-5-5",
    SONNET_PROFILE_ARN,
])
def test_a_pinned_global_profile_and_its_foundation_model_arn_pass(checker, tmp_path, resource):
    """IAM for a global inference profile names the model behind it as foundation-model/<id>."""
    line = f'"Resource": "{resource}"\n'

    assert problems_for(checker, tmp_path, "README.md", line) == []


@pytest.mark.parametrize(("line", "found"), [
    ('"Resource": "arn:aws:bedrock:::foundation-model/anthropic.claude-opus-5-5"\n',
     "anthropic.claude-opus-5-5"),
    ("model_id = 'anthropic.claude-sonnet-5-5'\n", "anthropic.claude-sonnet-5-5"),
    ("see foundation-model/amazon.titan-embed-text-v1\n", "amazon.titan-embed-text-v1"),
])
def test_a_foundation_model_id_outside_a_pinned_profile_arn_is_flagged(
    checker, tmp_path, line, found
):
    assert problems_for(checker, tmp_path, "README.md", line) == [
        f"{LAB}/README.md:1: model ID {found} is not allowed"]


# --- data directories -------------------------------------------------------------------------

DATA_DIRECTORY_CODE = [
    ("f.sql", "model_id := 'us.anthropic.claude-haiku-4-5-20251001-v1:0'",
     "model ID us.anthropic.claude-haiku-4-5-20251001-v1:0 is not allowed"),
    ("f.sql", "SELECT jsonb_build_object('temperature', 0.5);",
     "sampling parameter on a Claude call"),
    ("f.py", "temperature = 0.5", "sampling parameter on a Claude call"),
]


@pytest.mark.parametrize("name", ["data", "datasets"])
@pytest.mark.parametrize("case", DATA_DIRECTORY_CODE, ids="-".join)
def test_code_files_under_data_directories_are_scanned(checker, tmp_path, name, case):
    relative, text, reason = case
    found = problems_for(checker, tmp_path, f"{name}/{relative}", text + "\n")
    assert f"{LAB}/{name}/{relative}:1: {reason}" in found


def test_notebooks_under_data_directories_are_scanned(checker, tmp_path):
    found = problems_for(
        checker, tmp_path, "data/n.ipynb", notebook('m = "us.anthropic.claude-3-haiku"'))
    assert any("data/n.ipynb:cell 0:line 1: model ID" in item for item in found)


@pytest.mark.parametrize("relative", [
    "data/products.csv", "data/movies.sql.gz", "data/dump.json", "data/notes.txt",
    "data/readme.md", "data/guide.pdf", "data/image.png",
])
def test_data_files_under_data_directories_stay_skipped(checker, tmp_path, relative):
    text = "us.anthropic.claude-3-haiku temperature = 0.5\n"
    assert problems_for(checker, tmp_path, relative, text) == []


# --- Aurora version ---------------------------------------------------------------------------

def test_aurora_version_comes_from_pins(checker):
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    assert checker.AURORA_ENGINE_VERSION is pins.AURORA_ENGINE_VERSION == "18.6"


def test_aurora_prose_rule_uses_the_pinned_version(checker, tmp_path, monkeypatch):
    found = problems_for(checker, tmp_path, "a.md", "PostgreSQL 16.4 and PostgreSQL 18.6\n")
    assert found == [f"{LAB}/a.md:1: Aurora version prose"]
    monkeypatch.setattr(checker, "AURORA_ENGINE_VERSION", "18.7")
    assert problems_for(checker, tmp_path, "a.md", "PostgreSQL 18.7\n") == []


# --- README badges ----------------------------------------------------------------------------

def badge_line(path):
    return f"[![x](https://img.shields.io/badge/{path}?style=for-the-badge)](https://example.com)\n"


def badge_pins():
    """Return the version each badge name must state, read from ``workshop_common/pins.py``."""
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    def claude(model_id):
        return ".".join(model_id.rsplit("-", 2)[1:])

    return {
        "Aurora PostgreSQL": pins.AURORA_ENGINE_VERSION,
        "Claude Sonnet": claude(pins.CLAUDE_SONNET),
        "Claude Haiku": claude(pins.CLAUDE_HAIKU),
        "Amazon Bedrock Claude Sonnet": claude(pins.CLAUDE_SONNET),
        "pgvector": pins.PGVECTOR_VERSION,
        "Strands Agents": pins.STRANDS_VERSION,
    }


@pytest.mark.parametrize(("path", "name"), [
    ("Aurora_PostgreSQL-17.4-527FFF", "Aurora PostgreSQL"),
    ("Aurora_PostgreSQL-18.6.1-527FFF", "Aurora PostgreSQL"),
    ("Claude-Sonnet_5.6-D97757", "Claude Sonnet"),
    ("Claude-Haiku_4.5-D97757", "Claude Haiku"),
    ("Amazon_Bedrock-Claude_Sonnet_5.6-D97757", "Amazon Bedrock Claude Sonnet"),
    ("pgvector-0.8.1-4169E1", "pgvector"),
    ("Strands-Agents_1.47.0-232F3E", "Strands Agents"),
    ("Strands_Agents-1.47.0-232F3E", "Strands Agents"),
])
def test_a_badge_that_states_another_version_than_its_pin_is_flagged(
        checker, tmp_path, path, name):
    found = problems_for(checker, tmp_path, "README.md", badge_line(path))

    assert found == [f"{LAB}/README.md:1: {name} badge must state {badge_pins()[name]}"]


@pytest.mark.parametrize("path", [
    "Aurora_PostgreSQL-{Aurora PostgreSQL}-527FFF",
    "Claude-Sonnet_{Claude Sonnet}-D97757",
    "Amazon_Bedrock-Claude_Sonnet_{Amazon Bedrock Claude Sonnet}-D97757",
    "pgvector-{pgvector}-4169E1",
    "Strands-Agents_{Strands Agents}-232F3E",
    "pgvector-HNSW-4169E1",
    "Strands-Agents-232F3E",
    "Amazon-Bedrock-FF9900",
    "License-MIT--0-green",
])
def test_a_badge_with_its_pin_or_without_a_version_passes(checker, tmp_path, path):
    text = badge_line(path.format_map(badge_pins()))

    assert problems_for(checker, tmp_path, "README.md", text) == []


def test_the_badge_rule_reads_the_pins_when_it_runs(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "AURORA_ENGINE_VERSION", "18.7")

    assert problems_for(checker, tmp_path, "README.md", badge_line(
        "Aurora_PostgreSQL-18.7-527FFF")) == []


# --- Valkey pins ------------------------------------------------------------------------------

def test_valkey_pins_are_an_exact_bundle_tag_of_the_pinned_major():
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    image, tag = pins.VALKEY_BUNDLE_IMAGE.split(":")
    assert image == "valkey/valkey-bundle"
    assert re.fullmatch(r"\d+\.\d+\.\d+", tag)
    assert tag.split(".")[0] == pins.VALKEY_MAJOR_VERSION == "9"


def test_valkey_major_comes_from_pins(checker):
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    assert checker.VALKEY_MAJOR_VERSION is pins.VALKEY_MAJOR_VERSION


@pytest.mark.parametrize("text", [
    "aws elasticache create-serverless-cache --engine valkey --major-engine-version 8\n",
    "  --major-engine-version 7 \\\n",
    "--major-engine-version=10\n",
])
def test_a_valkey_major_other_than_the_pin_is_flagged(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.md", text)

    assert found == [f"{LAB}/a.md:1: Valkey major engine version must be 9"]


def test_the_pinned_valkey_major_passes(checker, tmp_path):
    text = "aws elasticache create-serverless-cache --engine valkey --major-engine-version 9\n"

    assert problems_for(checker, tmp_path, "a.md", text) == []


def pinned_image():
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    return pins.VALKEY_BUNDLE_IMAGE


def indented_lines(text: str):
    """Yield ``(indent, stripped line)`` for each line that is not blank or a comment."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            yield len(line) - len(line.lstrip()), stripped


def service_names(workflow: str, job: str) -> list[str]:
    """Return the keys under ``jobs.<job>.services`` (plain text, as this job has no PyYAML)."""
    in_job = in_services = False
    names = []
    for indent, text in indented_lines(workflow):
        if indent == 2:
            in_job, in_services = text == f"{job}:", False
        elif in_job and indent == 4:
            in_services = text == "services:"
        elif in_services and indent == 6 and text.endswith(":"):
            names.append(text[:-1])
    return names


def test_the_service_parser_lists_the_services_of_one_job():
    workflow = (
        "jobs:\n  unit:\n    services:\n      postgres:\n        image: x\n"
        "      valkey:\n        image: y\n    env:\n      A: 1\n"
        "  other:\n    services:\n      redis:\n        image: z\n"
    )

    assert service_names(workflow, "unit") == ["postgres", "valkey"]
    assert service_names(workflow, "other") == ["redis"]
    assert service_names(workflow, "missing") == []


def test_the_unit_job_has_no_valkey_service_container():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text()

    assert service_names(workflow, "unit") == ["postgres"]


def test_ci_starts_the_pinned_valkey_bundle_as_a_single_node_cluster():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text()

    assert f"docker run -d --name valkey -p 6379:6379 {pinned_image()} valkey-server" in workflow
    assert "--cluster-enabled yes" in workflow
    assert "cluster addslotsrange 0 16383" in workflow
    assert "cluster_state:ok" in workflow
    assert "FT._LIST" in workflow
    assert "VALKEY_HOST: localhost" in workflow
    assert "VALKEY_PORT: 6379" in workflow
    assert "valkey-bundle:latest" not in workflow


def test_ci_prints_the_valkey_log_when_the_container_never_answers_ping():
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    wait = workflow.partition("valkey-cli ping")[2].partition("addslotsrange")[0]

    assert "|| { docker logs valkey; exit 1; }" in wait


def test_the_real_repository_passes_the_ci_image_check(checker):
    assert load_checker().check_ci_workflow() == []


def test_a_ci_workflow_without_the_pinned_image_is_flagged(checker, tmp_path):
    write(tmp_path, ".github/workflows/ci.yml", "run: docker run valkey/valkey-bundle:9.0.0\n")

    found = checker.check_ci_workflow()

    assert found == [
        f".github/workflows/ci.yml:1: Valkey image must be {pinned_image()}",
        ".github/workflows/ci.yml:1: no step runs the pinned Valkey image",
    ]


def test_a_ci_workflow_that_never_runs_valkey_is_flagged(checker, tmp_path):
    write(tmp_path, ".github/workflows/ci.yml", "name: CI\n")

    assert checker.check_ci_workflow() == [
        ".github/workflows/ci.yml:1: no step runs the pinned Valkey image"
    ]


def test_a_missing_ci_workflow_is_flagged(checker):
    assert checker.check_ci_workflow() == [".github/workflows/ci.yml:1: CI workflow missing"]


@pytest.mark.parametrize("text", [
    "a `valkey/valkey-bundle:9.0.1` container\n",
    "image: valkey/valkey-bundle:latest\n",
])
def test_a_valkey_image_other_than_the_pin_is_flagged_anywhere(checker, tmp_path, text):
    found = problems_for(checker, tmp_path, "a.md", text)

    assert found == [f"{LAB}/a.md:1: Valkey image must be {pinned_image()}"]


def test_the_pinned_valkey_image_passes_wherever_it_is_written(checker, tmp_path):
    assert problems_for(checker, tmp_path, "a.md", f"a `{pinned_image()}` container\n") == []


def test_the_lab_readme_does_not_drift_from_the_pinned_image():
    checker = load_checker()
    readme = REPO / "05-valkey-cache-memory" / "README.md"

    assert [
        problem for problem in checker.check_file(readme) if "Valkey image" in problem
    ] == []


# --- Strands pin ------------------------------------------------------------------------------

@pytest.mark.parametrize("name,text", [
    ("requirements.txt", "strands-agents>=1.0\n"),
    ("requirements-dev.txt", "strands-agents\n"),
    ("requirements.txt", "strands-agents[otel]==1.47.0\n"),
    ("pyproject.toml", 'dependencies = ["strands-agents~=1.48"]\n'),
    ("uv.lock", 'name = "strands-agents"\nversion = "1.47.0"\n'),
])
def test_strands_other_than_exact_pin_is_flagged(checker, tmp_path, name, text):
    found = problems_for(checker, tmp_path, name, text)
    assert [p for p in found if "strands-agents must be pinned to ==1.48.0" in p], found


@pytest.mark.parametrize("name,text", [
    ("requirements.txt", "strands-agents==1.48.0\nboto3==1.43.121\n"),
    ("requirements.txt", "strands-agents[otel]==1.48.0\n"),
    ("pyproject.toml", 'dependencies = ["strands-agents==1.48.0"]\n'),
    ("uv.lock", 'name = "strands-agents"\nversion = "1.48.0"\n'),
    ("uv.lock", 'dependencies = [{ name = "strands-agents" }]\n'),
])
def test_strands_exact_pin_passes(checker, tmp_path, name, text):
    assert problems_for(checker, tmp_path, name, text) == []


# --- LangChain and Anthropic SDK --------------------------------------------------------------

@pytest.mark.parametrize("name,text", [
    ("a.py", "import langchain\n"),
    ("a.py", "from langchain_aws import ChatBedrock\n"),
    ("a.py", "import anthropic\n"),
    ("a.py", "from anthropic import AnthropicBedrock\n"),
    ("requirements.txt", "langchain-aws==0.2.1\n"),
    ("requirements.txt", "anthropic==0.40.0\n"),
    ("requirements.txt", "anthropic[bedrock]==0.40.0\n"),
    ("a.md", "```\npip install langchain-aws\n```\n"),
])
def test_langchain_and_anthropic_sdk_are_flagged_in_labs(checker, tmp_path, name, text):
    found = problems_for(checker, tmp_path, name, text)
    assert [p for p in found if "LangChain or Anthropic SDK" in p], found


@pytest.mark.parametrize("text", [
    '"anthropic_version": "bedrock-2023-05-31"\n',
    'MODEL = "global.anthropic.claude-sonnet-5-5"\n',
    "Anthropic's Claude is called through Bedrock.\n",
    "langchain-free retrieval\n",
])
def test_anthropic_payload_fields_and_model_ids_pass(checker, tmp_path, text):
    assert problems_for(checker, tmp_path, "a.py", text) == []


def test_langchain_is_allowed_outside_the_scoped_labs(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "SCANNED_PATHS", ("01-pgvector-fundamentals",))
    code = "from langchain_aws import BedrockEmbeddings\n"
    write(tmp_path, "01-pgvector-fundamentals/a.py", code)
    assert checker.collect_problems() == []


# --- unchanged behavior -----------------------------------------------------------------------

def test_disallowed_model_id_is_flagged(checker, tmp_path):
    found = problems_for(checker, tmp_path, "a.py", 'M = "anthropic.claude-3-sonnet-20240229"\n')
    assert any("model ID anthropic.claude-3-sonnet-20240229 is not allowed" in p for p in found)


def test_removed_lab_directory_is_flagged(checker, tmp_path):
    (tmp_path / "05-blaize-bazaar").mkdir()
    write(tmp_path, f"{LAB}/a.py", "x = 1\n")
    assert "05-blaize-bazaar: removed lab directory still present" in checker.collect_problems()


@pytest.mark.parametrize("name", OLD_LAB_DIRS)
def test_each_old_lab_directory_name_is_flagged(checker, tmp_path, name):
    (tmp_path / name).mkdir()
    write(tmp_path, f"{LAB}/a.py", "x = 1\n")
    assert f"{name}: removed lab directory still present" in checker.collect_problems()


@pytest.mark.parametrize("name", OLD_LAB_DIRS)
def test_text_naming_an_old_lab_directory_is_a_removed_lab_reference(checker, tmp_path, name):
    found = problems_for(checker, tmp_path, "a.md", f"See {name}/README.md for details.\n")
    assert f"{LAB}/a.md:1: reference to a removed lab" in found


def test_new_lab_names_are_not_removed_lab_references(checker, tmp_path):
    text = "See 03-aurora-ml/setup.sql and 02-agentic-rag and 05-valkey-cache-memory.\n"
    assert problems_for(checker, tmp_path, "a.md", text) == []


def test_scan_roots_exist_or_are_created_later():
    module = load_checker()
    created_later = {"pyproject.toml", "uv.lock"}
    missing = [name for name in module.SCANNED_PATHS
               if not (REPO / name).exists() and name not in created_later]
    assert not missing, missing


def test_no_scan_root_is_a_removed_lab_name():
    module = load_checker()
    assert not set(module.SCANNED_PATHS) & set(module.REMOVED_LAB_DIRS)


def test_no_two_scan_roots_overlap():
    roots = [Path(name) for name in load_checker().SCANNED_PATHS]
    overlaps = [(a, b) for a in roots for b in roots
                if a != b and (a == b or a in b.parents)]
    assert len(set(roots)) == len(roots)
    assert not overlaps, overlaps


def test_a_surviving_03_aurora_ml_directory_is_not_a_removed_lab(checker, tmp_path):
    (tmp_path / "03-aurora-ml").mkdir()
    write(tmp_path, f"{LAB}/a.md", "See 03-aurora-ml/setup.sql for the lab.\n")
    found = checker.collect_problems()
    assert not [p for p in found if "removed lab" in p], found


def test_no_checker_path_names_an_old_lab_directory():
    module = load_checker()
    paths = module.SDK_BANNED_PREFIXES
    stale = [p for p in paths
             if any(old.startswith(p) or p.startswith(old) for old in OLD_LAB_DIRS)]
    assert not stale, stale


def test_tests_directories_are_not_scanned(checker, tmp_path):
    write(tmp_path, f"{LAB}/tests/test_x.py", "import anthropic\n")
    write(tmp_path, f"{LAB}/a.py", "x = 1\n")
    assert checker.collect_problems() == []


def test_main_prints_summary_and_exit_code(checker, tmp_path, capsys):
    python_tree(tmp_path)
    write(tmp_path, ".github/workflows/ci.yml",
          f'permissions:\n  contents: read\nrun: docker run {pinned_image()}\n'
          f'python-version: "{python_pins()}"\n')
    write(tmp_path, f"{LAB}/a.py", "temperature = 0.5\n")
    assert checker.main() == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"{LAB}/a.py:1: sampling parameter on a Claude call"
    assert out[-1] == "check_pins: 1 problem(s)"
    write(tmp_path, f"{LAB}/a.py", "x = 1\n")
    assert checker.main() == 0


# --- workshop_common --------------------------------------------------------------------------

def test_workshop_common_init_is_empty():
    assert (REPO / "workshop_common" / "__init__.py").read_text() == ""


def test_pins_module_imports_only_the_standard_library():
    tree = ast.parse((REPO / "workshop_common" / "pins.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in pins.py"
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported


def test_pins_values():
    sys.path.insert(0, str(REPO))
    from workshop_common import pins

    assert pins.CLAUDE_SONNET == "global.anthropic.claude-sonnet-5-5"
    assert pins.CLAUDE_HAIKU == "global.anthropic.claude-haiku-5-5"
    assert pins.EMBEDDING_MODEL == "amazon.titan-embed-text-v2:0"
    assert pins.EMBEDDING_DIMENSIONS == 1024
    assert pins.ALLOWED_MODEL_IDS == {pins.CLAUDE_SONNET, pins.CLAUDE_HAIKU, pins.EMBEDDING_MODEL}
    assert (pins.STRANDS_VERSION, pins.AURORA_ENGINE_VERSION, pins.PGVECTOR_VERSION) == (
        "1.48.0", "18.6", "0.8.2")
    assert pins.POSTGRES_MCP_SERVER_VERSION == "1.2.6"
    assert pins.UV_VERSION == "0.11.21"


def test_isolated_mode_run_imports_pins_from_any_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(REPO / "scripts" / "check_pins.py")],
        cwd=tmp_path, capture_output=True, text=True, check=False)
    assert "ModuleNotFoundError" not in result.stderr, result.stderr
    assert result.stdout.splitlines()[-1].startswith("check_pins: ")


# --- Lock pre-releases ------------------------------------------------------------------------

def lock_entry(name, version):
    return f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ registry = "x" }}\n'


def prerelease_problems(checker, tmp_path, name, version):
    found = problems_for(checker, tmp_path, "uv.lock", lock_entry(name, version))
    return [p for p in found if "pre-release" in p]


def test_current_lock_has_no_disallowed_pre_release():
    module = load_checker()
    found = [p for p in module.check_file(REPO / "uv.lock") if "pre-release" in p]
    assert found == []


@pytest.mark.parametrize("name,version", [
    ("requests", "2.0.0b1"),
    ("requests", "2.0.0rc1"),
    ("requests", "2.0.0a3"),
    ("requests", "2.0.0.dev4"),
    ("opentelemetry-sdk", "1.0.0rc1"),
    ("opentelemetry-sdk", "1.40.0b2"),
])
def test_pre_release_in_lock_is_flagged(checker, tmp_path, name, version):
    found = prerelease_problems(checker, tmp_path, name, version)
    assert len(found) == 1 and f"{name} {version}" in found[0], found


@pytest.mark.parametrize("name,version", [
    ("opentelemetry-instrumentation", "0.67b1"),
    ("requests", "2.34.0"),
    ("python-dateutil", "2.9.0.post0"),
])
def test_allowed_versions_in_lock_pass(checker, tmp_path, name, version):
    assert prerelease_problems(checker, tmp_path, name, version) == []


# --- PostgreSQL MCP server project ------------------------------------------------------------

SERVER = "04-mcp-data-agent/mcp-server"
SERVER_LOCK_OK = (
    'name = "awslabs-postgres-mcp-server"\nversion = "1.2.6"\nsource = { registry = "x" }\n'
)
SERVER_PYPROJECT_OK = 'dependencies = ["awslabs.postgres-mcp-server==1.2.6"]\n'


@pytest.fixture
def server_checker(tmp_path, monkeypatch):
    module = load_checker()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "SCANNED_PATHS", ("04-mcp-data-agent",))
    write(tmp_path, f"{SERVER}/pyproject.toml", SERVER_PYPROJECT_OK)
    write(tmp_path, f"{SERVER}/uv.lock", SERVER_LOCK_OK)
    return module


def test_a_pinned_server_project_passes(server_checker):
    assert server_checker.collect_problems() == []


@pytest.mark.parametrize("spec", [
    "awslabs.postgres-mcp-server>=1.2.5",
    "awslabs.postgres-mcp-server~=1.2",
    "awslabs.postgres-mcp-server",
    "awslabs.postgres-mcp-server==1.2.5",
    "awslabs-postgres-mcp-server==1.2.4",
])
def test_a_server_requirement_that_is_not_the_exact_pin_is_flagged(server_checker, tmp_path, spec):
    write(tmp_path, f"{SERVER}/pyproject.toml", f'dependencies = ["{spec}"]\n')

    found = server_checker.collect_problems()

    assert [p for p in found if "awslabs.postgres-mcp-server must be pinned to ==1.2.6" in p], found


def test_a_server_pyproject_without_the_requirement_is_flagged(server_checker, tmp_path):
    write(tmp_path, f"{SERVER}/pyproject.toml", "dependencies = []\n")

    found = server_checker.collect_problems()

    assert [p for p in found if "awslabs.postgres-mcp-server must be pinned to ==1.2.6" in p]


@pytest.mark.parametrize("lock", [
    'name = "awslabs-postgres-mcp-server"\nversion = "1.2.5"\n',
    'name = "boto3"\nversion = "1.44.22"\n',
])
def test_a_server_lock_at_another_version_or_without_it_is_flagged(server_checker, tmp_path, lock):
    write(tmp_path, f"{SERVER}/uv.lock", lock)

    found = server_checker.collect_problems()

    assert [p for p in found if f"{SERVER}/uv.lock" in p and "==1.2.6" in p], found


def test_a_missing_server_file_is_a_problem(server_checker, tmp_path):
    (tmp_path / SERVER / "uv.lock").unlink()

    found = server_checker.collect_problems()

    assert f"{SERVER}/uv.lock: server lock missing" in found


@pytest.mark.parametrize("name,version", [
    ("requests", "2.0.0rc1"),
    ("mcp", "2.0.0b1"),
    ("opentelemetry-sdk", "1.40.0b2"),
])
def test_the_server_lock_is_scanned_for_pre_releases(server_checker, tmp_path, name, version):
    write(tmp_path, f"{SERVER}/uv.lock", SERVER_LOCK_OK + lock_entry(name, version))

    found = [p for p in server_checker.collect_problems() if "pre-release" in p]

    assert len(found) == 1 and f"{name} {version}" in found[0], found


def test_the_server_lock_allows_opentelemetry_contrib_pre_releases(server_checker, tmp_path):
    write(
        tmp_path,
        f"{SERVER}/uv.lock",
        SERVER_LOCK_OK + lock_entry("opentelemetry-instrumentation", "0.67b1"),
    )

    assert server_checker.collect_problems() == []


def test_the_current_server_lock_has_no_disallowed_pre_release():
    module = load_checker()
    found = [p for p in module.check_file(REPO / SERVER / "uv.lock") if "pre-release" in p]
    assert found == []


@pytest.mark.parametrize("text", [
    'requires-dist = [{ name = "anthropic", specifier = "==0.40.0" }]\n',
    'requires-dist = [{ name = "langchain-aws", specifier = "==0.2.1" }]\n',
])
def test_langchain_or_anthropic_as_a_direct_dependency_of_the_server_lock_is_flagged(
    server_checker, tmp_path, text
):
    write(tmp_path, f"{SERVER}/uv.lock", SERVER_LOCK_OK + text)

    found = server_checker.collect_problems()

    assert [p for p in found if "LangChain or Anthropic SDK" in p], found


def test_a_transitive_anthropic_package_in_the_server_lock_is_not_flagged(server_checker, tmp_path):
    write(tmp_path, f"{SERVER}/uv.lock", SERVER_LOCK_OK + lock_entry("anthropic", "0.40.0"))

    assert server_checker.collect_problems() == []


def test_langchain_in_the_server_pyproject_is_flagged(server_checker, tmp_path):
    write(
        tmp_path,
        f"{SERVER}/pyproject.toml",
        'dependencies = [\n    "awslabs.postgres-mcp-server==1.2.6",\n'
        '    "langchain-aws==0.2.1",\n]\n',
    )

    found = server_checker.collect_problems()

    assert [p for p in found if p.startswith(f"{SERVER}/pyproject.toml:3:") and "LangChain" in p]


# --- python version ---------------------------------------------------------------------------

SERVER_PYPROJECT_PATH = "04-mcp-data-agent/mcp-server/pyproject.toml"
CI_PATH = ".github/workflows/ci.yml"
SETUP_PYTHON = "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065 # v5.6.0"


def python_pins():
    return load_checker().PYTHON_VERSION


def python_tree(tmp_path, version=None, requires="==3.14.*", ci_versions=None):
    """Write a repository tree that satisfies the Python rule, then let a test break one part."""
    version = version or python_pins()
    write(tmp_path, ".python-version", f"{version}\n")
    write(tmp_path, "04-mcp-data-agent/mcp-server/.python-version", f"{version}\n")
    write(tmp_path, "pyproject.toml", f'[project]\nrequires-python = "{requires}"\n')
    write(tmp_path, SERVER_PYPROJECT_PATH, f'[project]\nrequires-python = "{requires}"\n')
    ci_versions = ci_versions or [version, version]
    steps = "".join(
        f'      - uses: {SETUP_PYTHON}\n        with:\n          python-version: "{v}"\n'
        for v in ci_versions)
    write(tmp_path, CI_PATH, f"jobs:\n  a:\n    steps:\n{steps}")


def test_python_version_is_a_full_patch_release_from_pins():
    assert re.fullmatch(r"3\.\d+\.\d+", python_pins())


def test_the_real_repository_passes_the_python_rule():
    assert load_checker().check_python_version() == []


def test_a_consistent_python_tree_passes(checker, tmp_path):
    python_tree(tmp_path)

    assert checker.check_python_version() == []


def test_a_missing_python_version_file_is_flagged(checker, tmp_path):
    python_tree(tmp_path)
    (tmp_path / ".python-version").unlink()

    assert checker.check_python_version() == [
        f".python-version:1: file missing, must contain {python_pins()}"]


@pytest.mark.parametrize("content", ["3.14.6\n", "3.13.18\n", "3.14\n", "\n"])
def test_a_python_version_file_other_than_the_pin_is_flagged(checker, tmp_path, content):
    python_tree(tmp_path)
    write(tmp_path, ".python-version", content)

    assert checker.check_python_version() == [
        f".python-version:1: must contain {python_pins()}"]


def test_every_python_version_copy_is_checked(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, "04-mcp-data-agent/mcp-server/.python-version", "3.13.18\n")

    assert checker.check_python_version() == [
        f"04-mcp-data-agent/mcp-server/.python-version:1: must contain {python_pins()}"]


def test_a_python_version_copy_inside_a_virtualenv_is_ignored(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, ".venv/.python-version", "3.13.18\n")

    assert checker.check_python_version() == []


@pytest.mark.parametrize("relative", ["pyproject.toml", SERVER_PYPROJECT_PATH])
@pytest.mark.parametrize("requires", ["==3.13.*", ">=3.14", "==3.14.11", "==3.15.*"])
def test_a_requires_python_other_than_the_pinned_minor_is_flagged(
        checker, tmp_path, relative, requires):
    python_tree(tmp_path)
    write(tmp_path, relative, f'[project]\nrequires-python = "{requires}"\n')

    assert checker.check_python_version() == [
        f'{relative}:2: requires-python must be "==3.14.*"']


def test_a_pyproject_without_requires_python_is_flagged(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, "pyproject.toml", "[project]\nname = 'x'\n")

    assert checker.check_python_version() == [
        'pyproject.toml:1: requires-python must be "==3.14.*"']


def test_requires_python_follows_the_pin_not_a_literal(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "PYTHON_VERSION", "3.15.2")
    python_tree(tmp_path, version="3.15.2", requires="==3.15.*")

    assert checker.check_python_version() == []


@pytest.mark.parametrize("version", ["3.13", "3.14", "3.14.6", "3.13.18"])
def test_a_ci_python_version_other_than_the_pin_is_flagged(checker, tmp_path, version):
    python_tree(tmp_path, ci_versions=[python_pins(), version, python_pins()])

    assert checker.check_python_version() == [
        f"{CI_PATH}:9: python-version must be {python_pins()}"]


def test_every_ci_python_version_is_checked(checker, tmp_path):
    python_tree(tmp_path, ci_versions=["3.13", "3.13", python_pins()])

    found = checker.check_python_version()

    assert [p.split(": ")[0] for p in found] == [f"{CI_PATH}:6", f"{CI_PATH}:9"]


def test_a_ci_workflow_without_a_python_version_is_flagged(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, CI_PATH, "name: CI\n")

    assert checker.check_python_version() == [
        f"{CI_PATH}:1: no setup-python step sets python-version {python_pins()}"]


def test_a_missing_ci_workflow_is_left_to_the_ci_check(checker, tmp_path):
    python_tree(tmp_path)
    (tmp_path / CI_PATH).unlink()

    assert checker.check_python_version() == []


def test_main_runs_the_python_rule(checker, tmp_path, capsys):
    python_tree(tmp_path)
    (tmp_path / ".python-version").unlink()

    assert checker.main() == 1
    assert ".python-version:1: file missing" in capsys.readouterr().out


# --- python version: discovered files and README mentions -------------------------------------

def test_a_new_pyproject_with_another_python_is_flagged(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, "tools/pyproject.toml", '[project]\nrequires-python = ">=3.10"\n')
    write(tmp_path, "tools/.python-version", f"{python_pins()}\n")

    assert checker.check_python_version() == [
        'tools/pyproject.toml:2: requires-python must be "==3.14.*"']


def test_a_pyproject_without_a_python_version_beside_it_is_flagged(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, "tools/pyproject.toml", '[project]\nrequires-python = "==3.14.*"\n')

    assert checker.check_python_version() == [
        f"tools/pyproject.toml:1: no {'.python-version'} beside it, uv would pick its own Python"]


def test_a_pyproject_inside_a_virtualenv_is_ignored(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, ".venv/lib/pkg/pyproject.toml", '[project]\nrequires-python = ">=3.8"\n')

    assert checker.check_python_version() == []


@pytest.mark.parametrize("relative", ["pyproject.toml", SERVER_PYPROJECT_PATH])
def test_a_required_pyproject_that_has_gone_missing_is_flagged(checker, tmp_path, relative):
    python_tree(tmp_path)
    (tmp_path / relative).unlink()

    assert checker.check_python_version() == [f"{relative}:1: file missing"]


@pytest.mark.parametrize("name", ["release.yml", "deploy.yaml"])
def test_every_workflow_python_version_is_checked(checker, tmp_path, name):
    python_tree(tmp_path)
    write(tmp_path, f".github/workflows/{name}", '  python-version: "3.12"\n')

    assert checker.check_python_version() == [
        f".github/workflows/{name}:1: python-version must be {python_pins()}"]


def test_a_workflow_that_sets_no_python_is_fine_unless_it_is_ci(checker, tmp_path):
    python_tree(tmp_path)
    write(tmp_path, ".github/workflows/release.yml", "name: release\n")

    assert checker.check_python_version() == []


def readme_problems(checker, tmp_path, relative, text):
    python_tree(tmp_path)
    write(tmp_path, relative, text)
    return checker.check_python_version()


@pytest.mark.parametrize("relative", ["README.md", "02-agentic-rag/README.md"])
@pytest.mark.parametrize("text", [
    "You need Python 3.13, uv.\n",
    "- Python 3.13+ and tools.\n",
    "Needs Python 3.14 here.\n",
    "Use Python 3.14.6 only.\n",
])
def test_a_readme_python_version_other_than_the_pin_is_flagged(
        checker, tmp_path, relative, text):
    found = readme_problems(checker, tmp_path, relative, text)

    assert found == [f"{relative}:1: Python version must be {python_pins()}"]


def test_a_readme_badge_and_table_row_are_held_by_the_pin(checker, tmp_path):
    text = ("[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB)](x)\n"
            "| Python | 3.13+ |\n")

    found = readme_problems(checker, tmp_path, "README.md", text)

    assert found == [f"README.md:1: Python version must be {python_pins()}",
                     f"README.md:2: Python version must be {python_pins()}"]


def test_a_readme_that_states_the_pin_passes(checker, tmp_path):
    text = (f"[![Python](https://img.shields.io/badge/Python-{python_pins()}-3776AB)](x)\n"
            f"| Python | {python_pins()} |\nYou need Python {python_pins()} and uv.\n")

    assert readme_problems(checker, tmp_path, "README.md", text) == []


@pytest.mark.parametrize("text", [
    "Install `pglast` 8.9 and psycopg 3.2.13.\n",
    "pandas 3.0.1 needs Python-free wheels.\n",
    "The Python SDK is not used. Python is great.\n",
])
def test_package_versions_in_a_readme_are_not_python_versions(checker, tmp_path, text):
    assert readme_problems(checker, tmp_path, "README.md", text) == []


def test_a_readme_inside_a_cache_directory_is_ignored(checker, tmp_path):
    assert readme_problems(checker, tmp_path, ".pytest_cache/README.md", "Python 3.9\n") == []


@pytest.mark.parametrize("version", ["3.14.10", "3.13"])
def test_an_exact_labelled_badge_with_another_version_is_flagged(checker, tmp_path, version):
    text = (f"[![Python](https://img.shields.io/badge/Python-{version}_%28exact%29-3776AB)]"
            "(#development-environment)\n")

    found = readme_problems(checker, tmp_path, "README.md", text)

    assert found == [f"README.md:1: Python version must be {python_pins()}"]


def test_an_exact_labelled_badge_with_the_pin_passes(checker, tmp_path):
    text = (f"[![Python](https://img.shields.io/badge/Python-{python_pins()}_%28exact%29-3776AB)]"
            "(#development-environment)\n")

    assert readme_problems(checker, tmp_path, "README.md", text) == []


# --- python version: sentence ends, escape hatch wording -------------------------------------

@pytest.mark.parametrize("text", [
    "You need Python 3.13.\n",
    "Written for Python 3.14.6. Then more.\n",
    "Needs Python 3.13+.\n",
])
def test_a_stale_version_at_the_end_of_a_sentence_is_flagged(checker, tmp_path, text):
    found = readme_problems(checker, tmp_path, "README.md", text)

    assert found == [f"README.md:1: Python version must be {python_pins()}"]


def test_the_pinned_version_at_the_end_of_a_sentence_passes(checker, tmp_path):
    text = f"You need Python {python_pins()}.\nUse Python {python_pins()}. Then go.\n"

    assert readme_problems(checker, tmp_path, "README.md", text) == []


@pytest.mark.parametrize("text", ["Python 3.14.11.2 is not a release.\n",
                                  "Python 3.14.1.2 is not a release.\n"])
def test_a_longer_dotted_number_is_not_read_as_a_partial_python_version(
        checker, tmp_path, text):
    assert readme_problems(checker, tmp_path, "README.md", text) == []


ESCAPE_HATCH = (
    "Option for a laptop only: if you cannot install 3.14.11, run `export UV_PYTHON=3.14` to "
    "make uv use any 3.14.x interpreter. Results may differ from CI and the hosted environment, "
    "which run 3.14.11. `UV_PYTHON` affects every uv project in that shell, so run "
    "`unset UV_PYTHON` when you are done."
)


LOCAL_SETUP = "docs/local-setup.md"


def readme_texts():
    """Return each README's and docs page's text with its whitespace collapsed, by path."""
    pages = [REPO / "README.md", *sorted(REPO.glob("0*/README.md"))]
    pages += sorted(REPO.glob("docs/*.md"))
    return {
        path.relative_to(REPO).as_posix(): " ".join(path.read_text(encoding="utf-8").split())
        for path in pages
    }


def test_the_local_setup_page_states_the_uv_python_escape_hatch():
    assert ESCAPE_HATCH in readme_texts()[LOCAL_SETUP]


def test_every_readme_that_mentions_uv_python_states_the_same_escape_hatch():
    for relative, text in readme_texts().items():
        if "UV_PYTHON" in text:
            assert ESCAPE_HATCH in text, relative


# --- python version: the root README's badge -------------------------------------------------

PYTHON_BADGE = re.compile(r"\[!\[Python\]\(([^)]*)\)\]\(#([^)]+)\)")


def root_readme():
    return (REPO / "README.md").read_text(encoding="utf-8")


def github_slug(heading):
    kept = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return kept.replace(" ", "-")


def readme_badge_fragment(text):
    badge = PYTHON_BADGE.search(text)
    assert badge, "the Python badge must link to a section of the README"
    return badge.group(2)


def readme_heading_slugs(text):
    return {github_slug(m.group(1)) for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", text, re.M)}


def test_the_python_badge_links_to_a_heading_of_the_root_readme():
    text = root_readme()

    assert readme_badge_fragment(text) in readme_heading_slugs(text)


def test_the_badge_anchor_check_fails_when_the_heading_is_renamed():
    text = root_readme()
    renamed = text.replace("## Set up once", "## Set up")

    assert renamed != text
    assert readme_badge_fragment(renamed) not in readme_heading_slugs(renamed)


def test_the_python_badge_reads_the_exact_pin_and_leads_to_the_laptop_option():
    text = root_readme()
    image, fragment = PYTHON_BADGE.search(text).groups()
    section = text.split("\n## Set up once\n", 1)[1].split("\n## ", 1)[0]

    assert f"img.shields.io/badge/Python-{python_pins()}_%28exact%29-" in image
    assert fragment == "set-up-once"
    assert f"]({LOCAL_SETUP}#" in section
    assert ESCAPE_HATCH in readme_texts()[LOCAL_SETUP]


def test_check_pins_flags_the_root_readme_badge_when_its_version_drifts(checker, tmp_path):
    text = root_readme()
    drifted = text.replace(f"badge/Python-{python_pins()}_", "badge/Python-3.14.10_")
    number = text.count("\n", 0, text.index("[![Python]")) + 1

    assert drifted != text
    assert readme_problems(checker, tmp_path, "README.md", drifted) == [
        f"README.md:{number}: Python version must be {python_pins()}"
    ]


# --- workflow pip installs --------------------------------------------------------------------

LOCK_FOR_PIP = lock_entry("pytest", "9.2.0") + lock_entry("nbformat", "5.11.1")


def pip_workflow(tmp_path, *run_lines, name="ci.yml"):
    body = "".join(f"        run: {line}\n" for line in run_lines)
    write(tmp_path, f".github/workflows/{name}",
          f"jobs:\n  a:\n    steps:\n      - name: x\n{body}")
    write(tmp_path, "uv.lock", LOCK_FOR_PIP)
    write(tmp_path, SERVER_LOCK_PATH, lock_entry("uvicorn", "0.56.0"))


SERVER_LOCK_PATH = "04-mcp-data-agent/mcp-server/uv.lock"


@pytest.mark.parametrize("line", [
    'python3 -m pip install "pytest==9.2.0"',
    "python3 -m pip install uv==0.11.21",
    "pip install nbformat==5.11.1",
    "pip3 install --upgrade pytest==9.2.0 uv==0.11.21",
    "pip install -r requirements.lock --require-hashes",
    "echo no installs here",
])
def test_pinned_workflow_pip_installs_pass(checker, tmp_path, line):
    pip_workflow(tmp_path, line)

    assert checker.check_workflow_pip_installs() == []


@pytest.mark.parametrize("line, package", [
    ("pip install nbformat", "nbformat"),
    ("python3 -m pip install pytest", "pytest"),
    ("pip install pytest>=9", "pytest>=9"),
    ("pip install 'nbformat~=5.11'", "nbformat~=5.11"),
    ("pip install nbformat==5.11.1 nbconvert", "nbconvert"),
    ("pip install -U nbformat", "nbformat"),
])
def test_an_unpinned_workflow_pip_install_is_flagged(checker, tmp_path, line, package):
    pip_workflow(tmp_path, line)

    assert checker.check_workflow_pip_installs() == [
        f".github/workflows/ci.yml:5: pip install {package} must name an exact == version"]


def test_a_pip_install_that_differs_from_the_lock_is_flagged(checker, tmp_path):
    pip_workflow(tmp_path, 'python3 -m pip install "pytest==9.1.0"')

    assert checker.check_workflow_pip_installs() == [
        ".github/workflows/ci.yml:5: pip install pytest==9.1.0 differs from uv.lock 9.2.0"]


def test_a_pinned_package_missing_from_the_lock_passes(checker, tmp_path):
    pip_workflow(tmp_path, "pip install uv==0.11.21")

    assert checker.check_workflow_pip_installs() == []


def test_the_server_lock_also_counts(checker, tmp_path):
    pip_workflow(tmp_path, "pip install uvicorn==0.55.0")

    assert checker.check_workflow_pip_installs() == [
        ".github/workflows/ci.yml:5: pip install uvicorn==0.55.0 differs from "
        "04-mcp-data-agent/mcp-server/uv.lock 0.56.0"]


def test_every_workflow_file_is_scanned_for_pip_installs(checker, tmp_path):
    pip_workflow(tmp_path, "pip install nbformat", name="release.yaml")

    assert checker.check_workflow_pip_installs() == [
        ".github/workflows/release.yaml:5: pip install nbformat must name an exact == version"]


def test_the_real_workflows_pass_the_pip_install_rule():
    assert load_checker().check_workflow_pip_installs() == []


def test_main_runs_the_pip_install_rule(checker, tmp_path, capsys):
    python_tree(tmp_path)
    write(tmp_path, ".github/workflows/ci.yml",
          f'python-version: "{python_pins()}"\nrun: pip install nbformat\n')

    assert checker.main() == 1
    assert "pip install nbformat must name an exact" in capsys.readouterr().out


# --- workflow permissions ---------------------------------------------------------------------

WORKFLOW_JOBS = "jobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo hi\n"
NO_PERMISSIONS = (
    "no top-level permissions block; add one that grants contents: read, and widen it only in "
    "a job that needs more"
)


@pytest.mark.parametrize("permissions", ["permissions:\n  contents: read\n", "permissions: {}\n"])
def test_a_workflow_with_a_top_level_permissions_block_passes(checker, tmp_path, permissions):
    write(tmp_path, ".github/workflows/ci.yml", f"name: CI\n{permissions}{WORKFLOW_JOBS}")

    assert checker.check_workflow_permissions() == []


@pytest.mark.parametrize("name", ["ci.yml", "release.yaml"])
def test_a_workflow_without_a_top_level_permissions_block_is_flagged(checker, tmp_path, name):
    write(tmp_path, f".github/workflows/{name}", f"name: CI\n{WORKFLOW_JOBS}")

    assert checker.check_workflow_permissions() == [f".github/workflows/{name}:1: {NO_PERMISSIONS}"]


def test_permissions_set_only_inside_a_job_do_not_count(checker, tmp_path):
    job_permissions = "    permissions:\n      contents: read\n    steps:"
    job_only = WORKFLOW_JOBS.replace("    steps:", job_permissions)
    write(tmp_path, ".github/workflows/ci.yml", f"name: CI\n{job_only}")

    assert checker.check_workflow_permissions() == [f".github/workflows/ci.yml:1: {NO_PERMISSIONS}"]


def test_the_real_workflows_pass_the_permissions_rule():
    assert load_checker().check_workflow_permissions() == []


def test_main_runs_the_permissions_rule(checker, tmp_path, capsys):
    python_tree(tmp_path)

    assert checker.main() == 1
    assert f".github/workflows/ci.yml:1: {NO_PERMISSIONS}" in capsys.readouterr().out


# --- root project requirements ----------------------------------------------------------------

PROJECT_LOCK = lock_entry("boto3", "1.43.121") + lock_entry("ruff", "0.17.6")


def project_tree(tmp_path, *, dependencies='"boto3==1.43.121"', dev='"ruff==0.17.6"'):
    """Write a root pyproject (dependencies on line 3, the dev group on line 6) and its lock."""
    write(tmp_path, "pyproject.toml",
          f'[project]\nname = "x"\ndependencies = [{dependencies}]\n\n'
          f'[dependency-groups]\ndev = [{dev}]\n')
    write(tmp_path, "uv.lock", PROJECT_LOCK)


def test_exact_and_locked_project_requirements_pass(checker, tmp_path):
    project_tree(tmp_path)

    assert checker.check_project_requirements() == []


@pytest.mark.parametrize("spec", ["ruff", "ruff>=0.17.6", "ruff~=0.17.6", "ruff>=0.17,<0.18"])
def test_a_dev_group_requirement_that_is_not_exact_is_flagged(checker, tmp_path, spec):
    project_tree(tmp_path, dev=f'"{spec}"')

    assert checker.check_project_requirements() == [
        f"pyproject.toml:6: {spec} must name an exact == version"]


def test_a_runtime_requirement_that_is_not_exact_is_flagged(checker, tmp_path):
    project_tree(tmp_path, dependencies='"boto3>=1.43"')

    assert checker.check_project_requirements() == [
        "pyproject.toml:3: boto3>=1.43 must name an exact == version"]


def test_a_requirement_that_differs_from_the_lock_is_flagged(checker, tmp_path):
    project_tree(tmp_path, dev='"ruff==0.17.5"')

    assert checker.check_project_requirements() == [
        "pyproject.toml:6: ruff==0.17.5 differs from uv.lock 0.17.6; run uv lock"]


def test_a_requirement_missing_from_the_lock_is_flagged(checker, tmp_path):
    project_tree(tmp_path, dev='"ruff==0.17.6", "pytest==9.2.0"')

    assert checker.check_project_requirements() == [
        "pyproject.toml:6: pytest==9.2.0 is not in uv.lock; run uv lock"]


def test_every_dependency_group_is_held(checker, tmp_path):
    project_tree(tmp_path)
    with (tmp_path / "pyproject.toml").open("a", encoding="utf-8") as pyproject:
        pyproject.write('lint = ["ruff"]\nall = [{include-group = "dev"}]\n')

    assert checker.check_project_requirements() == [
        "pyproject.toml:7: ruff must name an exact == version"]


def test_requirement_names_match_the_lock_after_normalizing(checker, tmp_path):
    project_tree(tmp_path, dependencies='"Boto3==1.43.121"')

    assert checker.check_project_requirements() == []


def test_a_pyproject_that_is_not_valid_toml_is_reported(checker, tmp_path):
    write(tmp_path, "pyproject.toml", '[project]\ndependencies = ["ruff==0.17.6"\n')

    found = checker.check_project_requirements()

    assert len(found) == 1 and found[0].startswith("pyproject.toml:1: not valid TOML ("), found


def test_a_missing_root_pyproject_is_left_to_the_python_rule(checker):
    assert checker.check_project_requirements() == []


def test_the_real_project_requirements_are_exact_and_locked():
    assert load_checker().check_project_requirements() == []


def test_the_real_dev_group_holds_ruff():
    assert re.search(r'"ruff==\d+\.\d+\.\d+"', (REPO / "pyproject.toml").read_text())


def test_main_runs_the_project_requirements_rule(checker, tmp_path, capsys):
    python_tree(tmp_path)
    write(tmp_path, CI_PATH, f'permissions:\n  contents: read\npython-version: "{python_pins()}"\n')
    with (tmp_path / "pyproject.toml").open("a", encoding="utf-8") as pyproject:
        pyproject.write('dependencies = ["ruff"]\n')

    assert checker.main() == 1
    assert "pyproject.toml:3: ruff must name an exact == version" in capsys.readouterr().out


# --- versions stated in the workflows and READMEs ---------------------------------------------

def collected(checker, tmp_path):
    """Run ``collect_problems`` on ``tmp_path`` with its one scan root present."""
    (tmp_path / LAB).mkdir(exist_ok=True)
    return checker.collect_problems()


def test_the_pgvector_image_is_the_pinned_pgvector_on_the_aurora_major(checker):
    assert checker.pgvector_image() == "pgvector/pgvector:0.8.2-pg18"


def test_the_real_ci_database_service_runs_the_pinned_pgvector_image():
    workflow = (REPO / CI_PATH).read_text(encoding="utf-8")

    assert f"image: {load_checker().pgvector_image()}\n" in workflow


@pytest.mark.parametrize("image", [
    "pgvector/pgvector:0.8.1-pg18",
    "pgvector/pgvector:0.8.2-pg17",
    "pgvector/pgvector:pg18",
    "pgvector/pgvector:latest",
])
def test_a_ci_pgvector_image_other_than_the_pin_is_flagged(checker, tmp_path, image):
    write(tmp_path, CI_PATH, f"services:\n  postgres:\n    image: {image}\n")

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:3: pgvector image must be pgvector/pgvector:0.8.2-pg18"]


def test_the_pgvector_image_follows_the_pins(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "PGVECTOR_VERSION", "0.8.3")
    monkeypatch.setattr(checker, "AURORA_ENGINE_VERSION", "19.1")
    write(tmp_path, CI_PATH, "image: pgvector/pgvector:0.8.2-pg18\n")

    assert f"{CI_PATH}:1: pgvector image must be pgvector/pgvector:0.8.3-pg19" in (
        collected(checker, tmp_path))


def test_a_pgvector_image_in_a_lab_file_is_held_too(checker, tmp_path):
    found = problems_for(checker, tmp_path, "a.md", "CI runs `pgvector/pgvector:0.8.1-pg18`.\n")

    assert found == [f"{LAB}/a.md:1: pgvector image must be pgvector/pgvector:0.8.2-pg18"]


@pytest.mark.parametrize("line", [
    "run: python3 -m pip install uv==0.11.20",
    "run: pip install pytest==9.2.0 uv==0.12.0",
])
def test_a_workflow_uv_other_than_the_pin_is_flagged(checker, tmp_path, line):
    write(tmp_path, CI_PATH, f"steps:\n  - {line}\n")

    assert f"{CI_PATH}:2: uv must be 0.11.21" in collected(checker, tmp_path)


def test_every_workflow_file_is_held_to_the_uv_pin(checker, tmp_path):
    write(tmp_path, ".github/workflows/release.yaml", "run: pip install uv==0.11.20\n")

    assert collected(checker, tmp_path) == [".github/workflows/release.yaml:1: uv must be 0.11.21"]


def test_the_real_workflows_install_the_pinned_uv():
    workflow = (REPO / CI_PATH).read_text(encoding="utf-8")

    assert "pip install uv==0.11.21" in workflow
    assert load_checker().check_workflow_pins() == []


@pytest.mark.parametrize("text", [
    "- For your own machine: Python 3.14.11, [uv](https://docs.astral.sh/uv/) 0.11.20, Git,\n",
    "   uv 0.11.20 cannot download this patch release.\n",
    "2. Install uv 0.11.21, for example with `python3 -m pip install uv==0.11.20`.\n",
    "Install `uv` 0.12.0 first.\n",
])
@pytest.mark.parametrize("relative", ["README.md", f"{LAB}/README.md"])
def test_a_readme_uv_version_other_than_the_pin_is_flagged(checker, tmp_path, relative, text):
    write(tmp_path, relative, text)

    assert collected(checker, tmp_path) == [f"{relative}:1: uv must be 0.11.21"]


@pytest.mark.parametrize("text", [
    "Install uv 0.11.21, for example with `python3 -m pip install uv==0.11.21`.\n",
    "Run `uv run python -m workshop_common.check 1` and `uv sync --locked`.\n",
    "uv finds the interpreter through `.python-version` and uv.lock 3.14.11.\n",
    "See https://docs.astral.sh/uv/ 0.11.20 for the notes.\n",
])
def test_uv_commands_and_the_pinned_uv_pass_in_a_readme(checker, tmp_path, text):
    write(tmp_path, "README.md", text)

    assert collected(checker, tmp_path) == []


@pytest.mark.parametrize("relative", ["README.md", "04-mcp-data-agent/README.md"])
@pytest.mark.parametrize("version", ["1.2.5", "1.3.0"])
def test_a_readme_mcp_server_version_other_than_the_pin_is_flagged(
        checker, tmp_path, relative, version):
    write(tmp_path, relative, f"| `mcp-server/` | `awslabs.postgres-mcp-server=={version}` |\n")

    assert collected(checker, tmp_path) == [
        f"{relative}:1: awslabs.postgres-mcp-server must be pinned to ==1.2.6"]


def test_the_real_readmes_state_the_pinned_uv_and_mcp_server():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    lab_4 = (REPO / "04-mcp-data-agent" / "README.md").read_text(encoding="utf-8")

    assert load_checker().check_readme_versions() == []
    assert "Install uv 0.11.21" in readme
    assert "awslabs.postgres-mcp-server==1.2.6" in lab_4


VERSIONS_TABLE = """# Title

## Versions

| Component | Version |
| --- | --- |
| Python | 3.14.11 |
| uv | 0.11.21 |
| Amazon Aurora PostgreSQL | 18.6, with automatic minor version upgrades turned off |
| pgvector | 0.8.2 |
| Strands Agents | 1.48.0 |
| PostgreSQL MCP server (`awslabs.postgres-mcp-server`) | 1.2.6 |
| Amazon ElastiCache for Valkey | Serverless, major engine version 9 |
| Claude Sonnet 5.5 | `global.anthropic.claude-sonnet-5-5`, a global inference profile |
| Claude Haiku 5.5 | `global.anthropic.claude-haiku-5-5`, a global inference profile |
| Amazon Titan Text Embeddings V2 | `amazon.titan-embed-text-v2:0`, 1,024 dimensions |

## How the labs are built

| pgvector | 0.1.0 |
"""


def test_a_versions_table_that_states_every_pin_passes(checker, tmp_path):
    write(tmp_path, "README.md", VERSIONS_TABLE)

    assert collected(checker, tmp_path) == []


@pytest.mark.parametrize(("row", "drifted", "expected"), [
    ("| uv | 0.11.21 |", "| uv | 0.11.20 |", "uv must state 0.11.21"),
    ("| Amazon Aurora PostgreSQL | 18.6,", "| Amazon Aurora PostgreSQL | 18.5,",
     "Amazon Aurora PostgreSQL must state 18.6"),
    ("| pgvector | 0.8.2 |", "| pgvector | 0.8.1 |", "pgvector must state 0.8.2"),
    ("| pgvector | 0.8.2 |", "| pgvector | 0.8.2 or 0.8.1 |", "pgvector must state 0.8.2"),
    ("| Strands Agents | 1.48.0 |", "| Strands Agents | 1.47.0 |",
     "Strands Agents must state 1.48.0"),
    ("server`) | 1.2.6 |", "server`) | 1.2.5 |", "PostgreSQL MCP server must state 1.2.6"),
    ("major engine version 9", "major engine version 8",
     "Amazon ElastiCache for Valkey must state major engine version 9"),
    ("| `global.anthropic.claude-sonnet-5-5`", "| `global.anthropic.claude-haiku-5-5`",
     "Claude Sonnet must state `global.anthropic.claude-sonnet-5-5`"),
    ("1,024 dimensions", "512 dimensions",
     "Amazon Titan Text Embeddings V2 must state `amazon.titan-embed-text-v2:0`, 1,024 dimensions"),
])
def test_a_versions_table_row_that_drifts_from_its_pin_is_flagged(
        checker, tmp_path, row, drifted, expected):
    text = VERSIONS_TABLE.replace(row, drifted, 1)
    number = next(n for n, line in enumerate(text.splitlines(), 1) if drifted in line)
    write(tmp_path, "README.md", text)

    assert text != VERSIONS_TABLE
    assert collected(checker, tmp_path) == [f"README.md:{number}: Versions table row {expected}"]


def test_the_real_versions_table_has_a_row_for_every_pin_and_states_it():
    checker = load_checker()
    rows = checker.versions_table_rows((REPO / "README.md").read_text(encoding="utf-8"))
    names = [name for _, name, _ in rows]

    assert checker.check_versions_table() == []
    for prefix, _ in checker.versions_table_pins():
        assert any(name == prefix or name.startswith(f"{prefix} ") for name in names), prefix


# --- GitHub Actions are pinned to commits -----------------------------------------------------

@pytest.mark.parametrize("reference", [
    "actions/checkout@v4",
    "actions/setup-python@v5.6.0",
    "actions/checkout@main",
    "actions/checkout@11d5960",
    "'actions/checkout@v4'",
])
def test_an_action_used_by_tag_or_branch_is_flagged(checker, tmp_path, reference):
    write(tmp_path, CI_PATH, f"jobs:\n  a:\n    steps:\n      - uses: {reference}\n")
    name, ref = reference.strip("'").split("@")

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:4: {name}@{ref} must be pinned to a full commit SHA, with the tag in a "
        "comment"]


@pytest.mark.parametrize("line", [
    "      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4.4.0",
    f"        uses: {SETUP_PYTHON}",
    "      - uses: ./.github/actions/local",
    "      - run: echo uses: actions/checkout@v4",
])
def test_an_action_pinned_to_a_commit_or_a_local_action_passes(checker, tmp_path, line):
    write(tmp_path, CI_PATH, f"jobs:\n  a:\n    steps:\n{line}\n")

    assert collected(checker, tmp_path) == []


def test_the_real_workflows_pin_every_action_to_a_commit_with_its_release_tag():
    lines = [
        line.strip()
        for path in load_checker().workflow_files()
        for line in path.read_text(encoding="utf-8").splitlines()
        if re.match(r"\s*(?:-\s+)?uses:", line)
    ]

    assert lines
    assert all(re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", line) for line in lines), lines
    assert load_checker().check_workflow_pins() == []


CHECKOUT_SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
OLD_CHECKOUT_SHA = "11d5960a326750d5838078e36cf38b85af677262"


def jobs_on(*runners: str, checkout: tuple[str, ...] = ()) -> str:
    """Return a workflow with one job per runner, each checking out with its SHA, if given."""
    jobs = []
    for number, runner in enumerate(runners):
        steps = f"      - uses: actions/checkout@{checkout[number]} # v7.0.1\n" if checkout else ""
        jobs.append(f"  job{number}:\n    runs-on: {runner}\n    steps:\n{steps}"
                    "      - run: echo hi\n")
    return "jobs:\n" + "".join(jobs)


def test_jobs_on_the_runner_image_pass(checker, tmp_path):
    write(tmp_path, CI_PATH, jobs_on(checker.RUNNER_IMAGE, checker.RUNNER_IMAGE))

    assert collected(checker, tmp_path) == []


@pytest.mark.parametrize("runner", ["ubuntu-latest", "ubuntu-24.04", "'ubuntu-latest'"])
def test_a_job_reverted_to_another_runner_is_flagged(checker, tmp_path, runner):
    write(tmp_path, CI_PATH, jobs_on(checker.RUNNER_IMAGE, runner))

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:7: runs-on must be {checker.RUNNER_IMAGE}, not {runner.strip(chr(39))}"]


@pytest.mark.parametrize("value", ["\n      - ubuntu-24.04", "\n      group: larger-runners"])
def test_a_runs_on_whose_value_is_on_the_next_lines_is_flagged(checker, tmp_path, value):
    write(tmp_path, CI_PATH, jobs_on(checker.RUNNER_IMAGE).replace(
        f" {checker.RUNNER_IMAGE}\n", f"{value}\n"))

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:3: runs-on must be {checker.RUNNER_IMAGE}, not a value on the next lines"]


@pytest.mark.parametrize("label", ["ubuntu-latest", "macos-latest", "windows-latest"])
def test_a_latest_runner_label_anywhere_in_a_workflow_is_flagged(checker, tmp_path, label):
    matrix = f"    strategy:\n      matrix:\n        os: [{label}]\n"
    workflow = jobs_on(checker.RUNNER_IMAGE).replace("    steps:", f"{matrix}    steps:")
    write(tmp_path, CI_PATH, workflow)

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:6: {label} moves to a new runner image without notice; "
        f"run on {checker.RUNNER_IMAGE}"]


def test_an_action_pinned_to_two_shas_across_jobs_is_flagged(checker, tmp_path):
    runner = checker.RUNNER_IMAGE
    write(tmp_path, CI_PATH, jobs_on(runner, runner, checkout=(CHECKOUT_SHA, OLD_CHECKOUT_SHA)))

    assert collected(checker, tmp_path) == [
        f"{CI_PATH}:10: actions/checkout@{OLD_CHECKOUT_SHA} differs from {CI_PATH}:5, which "
        f"uses {CHECKOUT_SHA}; use one SHA per action"]


def test_an_action_pinned_to_two_shas_across_workflows_is_flagged(checker, tmp_path):
    runner = checker.RUNNER_IMAGE
    write(tmp_path, CI_PATH, jobs_on(runner, checkout=(CHECKOUT_SHA,)))
    write(tmp_path, ".github/workflows/release.yml", jobs_on(runner, checkout=(OLD_CHECKOUT_SHA,)))

    assert collected(checker, tmp_path) == [
        f".github/workflows/release.yml:5: actions/checkout@{OLD_CHECKOUT_SHA} differs from "
        f"{CI_PATH}:5, which uses {CHECKOUT_SHA}; use one SHA per action"]


def test_the_real_workflows_run_every_job_on_the_runner_image_with_one_sha_per_action():
    checker = load_checker()
    text = (REPO / CI_PATH).read_text(encoding="utf-8")
    jobs = re.findall(r"^  [\w-]+:\n", text.split("\njobs:\n", 1)[1], re.MULTILINE)
    runners = re.findall(r"^\s*runs-on:\s*(\S+)", text, re.MULTILINE)
    shas = {}
    for name, sha in re.findall(r"uses:\s*([^@\s]+)@([0-9a-f]{40})", text):
        shas.setdefault(name, set()).add(sha)

    assert len(runners) == len(jobs) > 0
    assert set(runners) == {checker.RUNNER_IMAGE}
    assert all(len(found) == 1 for found in shas.values()), shas
    assert checker.check_workflow_pins() == []


def test_dependabot_watches_the_github_actions():
    config = (REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8")

    assert "  - package-ecosystem: github-actions\n    directory: /\n" in config
