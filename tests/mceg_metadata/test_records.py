"""Native record checks; this module never imports the numerical provider."""

from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from mceg import load_contract, mathematical_model_digest
from mceg.check import check_contract
from mceg.validator import read_document


ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "mceg/contracts"
FAMILIES = ("planck", "lte_line_opacity", "atmospheric_columns", "thermal_emission",
            "transmission", "spectral_observation", "radiative_convective_equilibrium",
            "line_mixing")
SNAPSHOT_PREFIX = "mceg/evidence/initial_review/source_snapshot/"
INITIAL_REVIEW_REVISION = "b3e1dc822b4be28f9189910305ae4bb91c666349"


@pytest.fixture(scope="module")
def historical_root(tmp_path_factory):
    """Reconstruct historical paths from Git and retained execution artifacts."""
    roots = {}

    def prepare(contract, subject_id):
        subject = next(item for item in contract.subjects if item.id == subject_id)
        revision = subject.implementation.revision
        key = (contract.model.id, subject_id, revision)
        if key not in roots:
            root = tmp_path_factory.mktemp("historical-review")
            paths = set(subject.selected_files)
            paths.update(binding.source for binding in contract.bindings)
            paths.update(artifact.source for evidence in contract.evidence
                         for artifact in evidence.artifacts)
            for source in sorted(paths):
                target = (root / source).resolve()
                target.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.startswith(SNAPSHOT_PREFIX) or source == "mceg/requirements.txt":
                    original = source.removeprefix(SNAPSHOT_PREFIX)
                    target.write_bytes(subprocess.check_output(
                        ["git", "show", f"{INITIAL_REVIEW_REVISION}:{original}"], cwd=ROOT))
                elif (source.startswith("src/") or source == "pyproject.toml"
                      or source in subject.selected_files):
                    target.write_bytes(subprocess.check_output(
                        ["git", "show", f"{revision}:{source}"], cwd=ROOT))
                else:
                    retained = (ROOT / source).resolve()
                    retained.relative_to(ROOT)
                    shutil.copyfile(retained, target)
            roots[key] = root
        return roots[key]

    return prepare


def assert_native_review_checks(report, assessment):
    """Local policy: decisive execution reviews need native source/artifact checks.

    A recorded contradiction is a judgment, not a broken record.
    """
    checks = report["checks"]
    if assessment.kind == "evidence_support":
        support = [item["status"] for item in checks if item["name"] == "recorded_support"]
        assert support == [{"supported": "PASS", "contradicted": "FAIL",
                            "unknown": "UNKNOWN"}[assessment.status]]
    failures = [item for item in checks if item["status"] == "FAIL"
                and not (item["name"] == "recorded_support"
                         and assessment.kind == "evidence_support"
                         and assessment.status == "contradicted")]
    assert not failures, failures
    if assessment.kind == "evidence_support" and assessment.status in {"supported", "contradicted"}:
        # These provider judgments require a pinned source and execution record.
        for name in ("selected_files", "artifact_hashes"):
            assert [item["status"] for item in checks if item["name"] == name] == ["PASS"]


def test_installed_mceg_matches_the_pinned_revision():
    requirement = next(line for line in (ROOT / "mceg/requirements.txt").read_text().splitlines()
                       if line.startswith("mceg[symbolic] @ git+"))
    expected = requirement.rsplit("@", 1)[1]
    direct_url = json.loads(distribution("mceg").read_text("direct_url.json") or "{}")
    assert direct_url.get("vcs_info", {}).get("commit_id") == expected


@pytest.mark.parametrize("family", FAMILIES)
def test_native_definitions_local_reviews_and_selected_sources(family, historical_root):
    path = CONTRACTS / (family + ".yaml")
    contract = load_contract(path)
    assert contract.schema_version == "0.6"
    template = read_document(ROOT / "mceg/templates" / (family + ".yaml"))
    lock = read_document(ROOT / "mceg/imports" / (family + ".lock.json"))
    for item in lock["imports"]:
        pin = item["model"]
        assert mathematical_model_digest(contract, pin["id"], pin["revision"]) == pin["sha256"]
    for collection in ("subjects", "contexts", "claims", "assessments", "bindings", "follow_ups"):
        records = getattr(contract, collection)
        original = template.get(collection, [])
        assert len(records) == len(original)
        for record, source in zip(records, original):
            assert record == type(record).model_validate(source)
            assert record.id.startswith("exojax."), (collection, record.id)
    pending = {item.target for item in contract.follow_ups if item.target_kind == "assessment"}
    for assessment in contract.assessments:
        # Only the older families use source snapshots from before the layout change.
        root = (ROOT if family == "radiative_convective_equilibrium"
                else historical_root(contract, assessment.subject))
        report = check_contract(path, {}, assessment.id, root=root)
        assert_native_review_checks(report, assessment)
        if assessment.kind == "evidence_support" and assessment.status == "unknown":
            assert assessment.id in pending, "Unknown support needs an explicit follow-up"


@pytest.mark.parametrize("name, count", [("rce_samples", 10), ("rce_admission", 54)])
def test_rce_execution_records(name, count):
    report = json.loads((ROOT / f"mceg/evidence/{name}.json").read_text())
    assert not report["failed"] and not report["skipped"]
    assert len(set(report["passed"])) == len(report["passed"]) == count
    for source, digest in report["archive"].items():
        assert sha256((ROOT / source).read_bytes()).hexdigest() == digest
    if name == "rce_admission":
        assert "test_numerical_nonconvergence_is_not_prior_exclusion" in report["passed"]
        assert "test_mixed_lax_map_guards_priors_domains_sensitivity_and_likelihood" in report["passed"]


@pytest.mark.parametrize(
    "assessment_id",
    ["exojax.normal.comparison", "exojax.orthramp.comparison",
     "exojax.orthramp.screen", "exojax.orthramp.ions", "exojax.orthramp.windows"],
)
def test_orthramp_comparison_at_recorded_revision(assessment_id, historical_root):
    path = CONTRACTS / "orthramp.yaml"
    contract = load_contract(path)
    assessment = next(item for item in contract.assessments if item.id == assessment_id)
    root = historical_root(contract, assessment.subject)
    report = check_contract(path, {}, assessment_id, root=root)
    assert_native_review_checks(report, assessment)


def test_line_mixing_has_local_reviews_and_published_outputs():
    path = CONTRACTS / "line_mixing.yaml"
    contract = load_contract(path)
    assert {a.claim for a in contract.assessments} == {c.id for c in contract.claims}
    observation = next(e for e in contract.evidence if e.id == "exojax.lm.observation")
    assert {item.source for item in observation.artifacts} == {
        "mceg/evidence/line_mixing/run.txt",
        "documents/figures/luh16a_line_mixing.png",
    }


@pytest.mark.parametrize("digest", ["0" * 64, None], ids=["changed_artifact", "removed_artifacts"])
def test_recorded_contradiction_does_not_hide_artifact_defects(tmp_path, digest, historical_root):
    path = CONTRACTS / "spectral_observation.yaml"
    contract = load_contract(path)
    assessment = next(item for item in contract.assessments
                      if item.kind == "evidence_support" and item.status == "contradicted")
    root = historical_root(contract, assessment.subject)
    report = check_contract(path, {}, assessment.id, root=root)
    assert_native_review_checks(report, assessment)
    selected = report["integrity"]["artifact_hashes"][0]
    altered = contract.model_copy(deep=True)
    if digest is None:
        for evidence in altered.evidence:
            if evidence.id in report["audited_evidence"]:
                evidence.artifacts = []
    else:
        evidence = next(item for item in altered.evidence if item.id == selected["evidence"])
        artifact = next(item for item in evidence.artifacts if item.source == selected["source"])
        artifact.sha256 = digest
    changed = tmp_path / "changed.json"
    changed.write_text(altered.model_dump_json())
    report = check_contract(changed, {}, assessment.id, root=root)
    assert next(item["status"] for item in report["checks"]
                if item["name"] == "artifact_hashes") == ("UNKNOWN" if digest is None else "FAIL")
    with pytest.raises(AssertionError):
        assert_native_review_checks(report, assessment)


@pytest.mark.parametrize("source, check", [
    ("src/exojax/postproc/response.py", "selected_files"),
    (SNAPSHOT_PREFIX + "src/exojax/signal/convolve.py", "selected_files"),
    (SNAPSHOT_PREFIX + "tests/model_contracts/test_core_models.py", "artifact_hashes"),
    ("mceg/requirements.txt", "artifact_hashes"),
    ("pyproject.toml", "artifact_hashes"),
    ("mceg/evidence/initial_review/pytest.log", "artifact_hashes"),
])
def test_historical_review_rejects_changed_bytes(tmp_path, historical_root, source, check):
    path = CONTRACTS / "spectral_observation.yaml"
    contract = load_contract(path)
    assessment = next(item for item in contract.assessments
                      if item.kind == "evidence_support" and item.status == "contradicted")
    root = tmp_path / "review"
    shutil.copytree(historical_root(contract, assessment.subject), root)
    target = root / source
    target.write_bytes(target.read_bytes() + b"\n# changed bytes\n")
    report = check_contract(path, {}, assessment.id, root=root)
    assert next(item["status"] for item in report["checks"] if item["name"] == check) == "FAIL"
    with pytest.raises(AssertionError):
        assert_native_review_checks(report, assessment)


def test_historical_review_requires_recorded_revision(historical_root):
    contract = load_contract(CONTRACTS / "spectral_observation.yaml")
    subject = contract.subjects[0]
    subject.implementation.revision = "0" * 40
    with pytest.raises(subprocess.CalledProcessError):
        historical_root(contract, subject.id)
