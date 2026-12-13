"""Tests for the self-paced template mirror and its README.

The template is a byte-identical copy of the workshop content repository's root template. A test
cannot read that repository, so ``genai-pgvector-labs.source.json`` records the source commit and
the copy's sha256, and these tests fail when the copy drifts from that record.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

CLOUDFORMATION = Path(__file__).resolve().parent.parent / "cloudformation"
TEMPLATE = CLOUDFORMATION / "genai-pgvector-labs.yml"
RECORD = CLOUDFORMATION / "genai-pgvector-labs.source.json"
README = CLOUDFORMATION / "README.md"
REGIONS = ("us-west-2", "us-east-1")


def record():
    return json.loads(RECORD.read_text(encoding="utf-8"))


def template_outputs():
    """Return the output names: the two-space keys under the top-level ``Outputs:``."""
    text = TEMPLATE.read_text(encoding="utf-8")
    block = text.split("\nOutputs:\n", 1)[1]
    return re.findall(r"^  ([A-Za-z0-9]+):$", block, re.MULTILINE)


def test_the_template_is_the_recorded_copy():
    digest = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()

    assert digest == record()["sha256"]


def test_the_record_names_the_source_file_and_a_full_commit():
    source = record()

    assert source["path"] == "static/genai-pgvector-labs.yml"
    assert re.fullmatch(r"[0-9a-f]{40}", source["commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"])


def test_the_template_refuses_every_region_but_the_two_supported():
    text = TEMPLATE.read_text(encoding="utf-8")

    assert "!Contains [['us-west-2', 'us-east-1'], !Ref 'AWS::Region']" in text


def readme_outputs():
    """Return the output names in the README's Outputs table."""
    text = README.read_text(encoding="utf-8")
    table = text.split("\n## Outputs\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| `([A-Za-z0-9]+)` \|", table, re.MULTILINE)


def test_the_readme_lists_exactly_the_template_outputs():
    assert "CodeEditorURL" in template_outputs()
    assert sorted(readme_outputs()) == sorted(template_outputs())


def test_the_readme_names_both_regions():
    text = README.read_text(encoding="utf-8")

    for region in REGIONS:
        assert region in text


@pytest.mark.parametrize("gone", ["CreateIDC", "Q Business", "Blaize", "incident", "SageMaker"])
def test_the_readme_drops_what_the_template_no_longer_deploys(gone):
    assert gone.lower() not in README.read_text(encoding="utf-8").lower()


def test_the_readme_asks_only_for_the_capability_the_stack_needs():
    """No template of the stack declares a Transform, so it needs CAPABILITY_NAMED_IAM alone.

    The nested templates live in the content repository; this test reads the root template.
    """
    text = README.read_text(encoding="utf-8")

    assert "Transform" not in TEMPLATE.read_text(encoding="utf-8")
    assert "--capabilities CAPABILITY_NAMED_IAM \\\n" in text
    assert "AUTO_EXPAND" not in text
    assert "transform" not in text.lower()


def test_the_readme_deploys_the_template_from_the_file():
    """CloudFormation reads a template URL only from Amazon S3 or Systems Manager, not GitHub."""
    text = README.read_text(encoding="utf-8")

    assert "raw.githubusercontent.com" not in text
    assert "--template-body file://cloudformation/genai-pgvector-labs.yml" in text
    assert "**Upload a template file**" in text
    assert TEMPLATE.stat().st_size <= 51_200
