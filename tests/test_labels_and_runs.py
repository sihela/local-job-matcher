"""Offline tests for ranked-run persistence, DB migration, `jobmatcher label`, and compare-models label integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
import httpx
import pytest
from typer.testing import CliRunner

from src.cli import app
from src.db import SCHEMA_VERSION, Database
from src.labels import load_labels_yaml, sample_label_candidates, save_labels_yaml
from src.llm.base import BaseLLMProvider
from src.llm.compare import ModelRunStats, generate_compare_report
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult
from src.report.generator import FunnelStats, generate_markdown_report

runner = CliRunner()


def _make_job(
    idx: int,
    *,
    source: str = "greenhouse",
    emb_score: float | None = None,
    date_kind: str | None = "published",
    department: str | None = "Engineering",
) -> Job:
    now = datetime.now(timezone.utc)
    return Job(
        id=f"{source}:example_corp:{idx}",
        title=f"Backend Role {idx}",
        company="Example Corp",
        location="Remote",
        remote=True,
        description=f"SYNTHETIC_SECRET_DESCRIPTION_{idx} Python FastAPI Docker",
        url=f"https://boards.example.com/example_corp/jobs/{idx}",
        posted_at=(now - timedelta(days=2)).isoformat(),
        source=source,
        date_kind=date_kind,
        department=department,
        date_unknown=date_kind is None,
        embedding_score=emb_score,
    )


def test_ranked_run_persistence_and_retention(tmp_path: Path):
    db = Database(tmp_path / "runs.db")
    assert db.get_schema_version() == SCHEMA_VERSION

    base_ts = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    for i in range(1, 26):
        jobs = [
            _make_job(1, emb_score=0.95 - i * 0.001),
            _make_job(2, emb_score=0.80 - i * 0.001),
        ]
        rid = db.save_ranked_run(
            jobs,
            run_id=f"run-{i:02d}",
            timestamp=(base_ts + timedelta(minutes=i)).isoformat(),
            max_runs=20,
        )
        assert rid == f"run-{i:02d}"

    runs = db.list_ranked_runs(limit=30)
    assert len(runs) == 20
    # Oldest 5 (run-01 .. run-05) pruned; newest (run-25) is first
    assert runs[0]["run_id"] == "run-25"
    assert runs[-1]["run_id"] == "run-06"

    latest = db.get_ranked_run("last")
    assert len(latest) == 2
    assert latest[0]["run_id"] == "run-25"
    assert latest[0]["embedding_rank"] == 1
    assert latest[1]["embedding_rank"] == 2
    assert latest[0]["embedding_score"] > latest[1]["embedding_score"]


def test_old_db_migration_adds_job_columns_and_ranked_runs_preserving_data(tmp_path: Path):
    db_file = tmp_path / "old_schema.db"
    with sqlite3.connect(db_file) as conn:
        # Old schema without ranked_runs and without date_kind/department/date_unknown on jobs
        conn.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                company TEXT NOT NULL,
                title TEXT NOT NULL,
                location TEXT,
                remote INTEGER,
                description TEXT NOT NULL,
                url TEXT NOT NULL,
                posted_at TEXT,
                fetched_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO jobs (id, source, company, title, location, remote, description, url, posted_at, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "greenhouse:example_corp:legacy-1",
                "greenhouse",
                "Example Corp",
                "Legacy Engineer",
                "Remote",
                1,
                "Python SQL",
                "https://example.com/legacy-1",
                "2026-11-20T00:00:00Z",
                "2026-11-21T00:00:00Z",
            ),
        )
        conn.commit()

    db = Database(db_file)
    assert db.get_schema_version() == SCHEMA_VERSION

    loaded = db.get_jobs_by_ids(["greenhouse:example_corp:legacy-1"])
    assert "greenhouse:example_corp:legacy-1" in loaded
    row = loaded["greenhouse:example_corp:legacy-1"]
    assert row["title"] == "Legacy Engineer"
    assert row["date_kind"] is None
    assert row["department"] is None
    assert row["date_unknown"] is False

    # ranked_runs table works immediately after migration
    rid = db.save_ranked_run([Job.model_validate(row)])
    assert rid is not None
    assert len(db.get_ranked_run("last")) == 1


def test_dry_run_and_run_persist_ranked_list_and_reports_have_ids_without_descriptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "target_titles": ["Backend Engineer"],
                "skills": ["Python", "Docker"],
                "summary": "Backend engineer",
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "matcher.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
sources:
  greenhouse:
    companies: ["example_corp"]
paths:
  db_path: "{db_path}"
  profile_path: "{profile_path}"
""",
        encoding="utf-8",
    )

    jobs_in = [
        _make_job(101, emb_score=0.9),
        _make_job(102, emb_score=0.7),
    ]

    class FakeRanker:
        def __init__(self, config, db=None):
            pass

        def rank(self, jobs, profile):
            for idx, j in enumerate(jobs):
                j.embedding_score = 0.9 - idx * 0.2
            return jobs

    # 1. Dry run
    with patch("src.cli.fetch_filter_rank_jobs", return_value=jobs_in):
        with patch("src.cli.EmbeddingRanker", FakeRanker):
            res_dry = runner.invoke(app, ["run", "--config", str(cfg_path), "--dry-run"])
    assert res_dry.exit_code == 0, res_dry.output

    db = Database(db_path)
    runs_after_dry = db.list_ranked_runs()
    assert len(runs_after_dry) == 1
    assert runs_after_dry[0]["job_count"] == 2

    dry_reports = sorted((tmp_path / "output").glob("jobs-*.md"))
    assert len(dry_reports) == 1
    dry_text = dry_reports[0].read_text(encoding="utf-8")
    assert "(ID: `greenhouse:example_corp:101`)" in dry_text
    assert "(ID: `greenhouse:example_corp:102`)" in dry_text
    assert "SYNTHETIC_SECRET_DESCRIPTION_101" not in dry_text
    assert "SYNTHETIC_SECRET_DESCRIPTION_102" not in dry_text

    # 2. Full run (with fake LLM)
    mock_provider = MagicMock(spec=BaseLLMProvider)
    mock_provider.model_name = "test-model:3b"
    mock_provider.check_model_available.return_value = True
    mock_provider.score.return_value = ScoreResult(
        score=88,
        sub_ratings=LLMSubRatings(skills_match="high", seniority_match="medium", location_ok="high"),
        matched_skills=["Python"],
        missing_skills=[],
        reason="Strong Python match.",
    )

    with patch("src.cli.fetch_filter_rank_jobs", return_value=jobs_in):
        with patch("src.cli.EmbeddingRanker", FakeRanker):
            with patch("src.cli.get_llm_provider", return_value=mock_provider):
                res_full = runner.invoke(app, ["run", "--config", str(cfg_path)])
    assert res_full.exit_code == 0, res_full.output

    runs_after_full = db.list_ranked_runs()
    assert len(runs_after_full) == 2

    # Direct report helper check for both scored and unscored sections
    report_direct = generate_markdown_report(
        jobs=[
            jobs_in[0].model_copy(update={"llm_score": 88, "score_result": mock_provider.score.return_value}),
            jobs_in[1],
        ],
        profile=CVProfile(target_titles=["Backend Engineer"], skills=["Python"]),
        model_name="test-model:3b",
        funnel=FunnelStats(total_fetched=2, passed_filters=2, top_ranked=2, successfully_scored=1, unscored=1),
        output_dir=tmp_path / "direct_out",
    )
    direct_text = report_direct.read_text(encoding="utf-8")
    assert "(ID: `greenhouse:example_corp:101`)" in direct_text
    assert "(ID: `greenhouse:example_corp:102`)" in direct_text
    assert "SYNTHETIC_SECRET_DESCRIPTION_" not in direct_text


def test_sampling_covers_top_middle_bottom_skips_labeled_and_repeatable_with_seed():
    ordered = [_make_job(i, emb_score=1.0 - i * 0.01) for i in range(1, 31)]
    # Pre-label a few jobs across tiers
    existing = {
        "greenhouse:example_corp:1": "good",
        "greenhouse:example_corp:15": "maybe",
        "greenhouse:example_corp:30": "bad",
    }

    sample1 = sample_label_candidates(ordered, existing, count=9, seed=123)
    sample2 = sample_label_candidates(ordered, existing, count=9, seed=123)
    sample_diff_seed = sample_label_candidates(ordered, existing, count=9, seed=999)

    assert len(sample1) == 9
    # Exact repeatability with same seed
    assert [j.id for j in sample1] == [j.id for j in sample2]
    assert [j.id for j in sample1] != [j.id for j in sample_diff_seed]

    # Already-labeled jobs must be skipped
    sampled_ids = {j.id for j in sample1}
    assert sampled_ids.isdisjoint(existing.keys())

    # Unlabeled remaining = 27 jobs (9 top, 9 middle, 9 bottom); expect 3 from each bucket
    unlabeled_order = [j.id for j in ordered if j.id not in existing]
    top_bucket = set(unlabeled_order[:9])
    mid_bucket = set(unlabeled_order[9:18])
    bot_bucket = set(unlabeled_order[18:])

    assert len(sampled_ids & top_bucket) == 3
    assert len(sampled_ids & mid_bucket) == 3
    assert len(sampled_ids & bot_bucket) == 3


def test_labels_yaml_quoted_keys_and_validation_errors(tmp_path: Path):
    # Save writes quoted keys atomically
    out_file = tmp_path / "labels.yaml"
    save_labels_yaml(
        out_file,
        {
            "12345": "good",
            "greenhouse:example_corp:100": "maybe",
            "lever:example-corp:uuid-1": "bad",
        },
    )
    raw_lines = out_file.read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        assert re.match(r'^"[^"]+": (good|maybe|bad)$', line), f"Key not quoted: {line}"

    assert load_labels_yaml(out_file) == {
        "12345": "good",
        "greenhouse:example_corp:100": "maybe",
        "lever:example-corp:uuid-1": "bad",
    }

    # Unknown label value -> error names the line, does not print unrelated entries
    bad_val_file = tmp_path / "bad_val.yaml"
    bad_val_file.write_text(
        '"greenhouse:example_corp:1": good\n'
        '"greenhouse:example_corp:2": awesome\n'
        '"greenhouse:example_corp:3": bad\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_val:
        load_labels_yaml(bad_val_file)
    msg = str(exc_val.value)
    assert "line 2" in msg
    assert "greenhouse:example_corp:1" not in msg
    assert "greenhouse:example_corp:3" not in msg

    # Duplicate key -> error names line
    dup_file = tmp_path / "dup.yaml"
    dup_file.write_text(
        '"greenhouse:example_corp:1": good\n'
        '"greenhouse:example_corp:2": maybe\n'
        '"greenhouse:example_corp:1": bad\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_dup:
        load_labels_yaml(dup_file)
    assert "line 3" in str(exc_dup.value)
    assert "greenhouse:example_corp:2" not in str(exc_dup.value)

    # Non-mapping root -> error names line
    list_file = tmp_path / "list.yaml"
    list_file.write_text('- "greenhouse:example_corp:1"\n- "greenhouse:example_corp:2"\n', encoding="utf-8")
    with pytest.raises(ValueError) as exc_list:
        load_labels_yaml(list_file)
    assert "line 1" in str(exc_list.value)

    # Example labels file ships valid with 3 Example Corp entries
    example_labels = load_labels_yaml(Path("examples/labels.example.yaml"))
    assert len(example_labels) == 3
    assert all("example" in k for k in example_labels)


def test_cli_label_interactive_blind_resume_atomic_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "labels_cli.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
paths:
  db_path: "{db_path}"
""",
        encoding="utf-8",
    )
    labels_file = tmp_path / "labels.yaml"

    # 1. Missing ranked list gives exact helpful error
    res_empty = runner.invoke(app, ["label", "--config", str(cfg_path), "--file", str(labels_file)])
    assert res_empty.exit_code != 0
    assert "No ranked list found. Run `jobmatcher run --dry-run` first." in res_empty.output

    # Populate DB with jobs and a ranked run (including secret descriptions and embedding scores)
    db = Database(db_path)
    jobs = [
        _make_job(i, emb_score=0.9123 - i * 0.05, date_kind=("published" if i % 2 == 0 else "updated"), department="Platform")
        for i in range(1, 7)
    ]
    db.save_jobs([j.model_dump() for j in jobs])
    db.save_ranked_run(jobs)

    # 2. Interactive session: invalid key 'x', 'g' (good), 'b' (bad), 'q' (quit)
    # With seed=42, deterministic order picks same jobs; after 'g' and 'b', 'q' exits keeping both saved!
    res1 = runner.invoke(
        app,
        ["label", "--config", str(cfg_path), "--file", str(labels_file), "--count", "6", "--seed", "42"],
        input="x\ng\nb\nq\n",
    )
    assert res1.exit_code == 0, res1.output
    assert "Invalid key" in res1.output

    # Verify blind display: fields present, description/scores/rank absent
    assert "Title:" in res1.output
    assert "Company:    Example Corp" in res1.output
    assert "Location:   Remote" in res1.output
    assert "Remote:     Yes" in res1.output
    assert "Department: Platform" in res1.output
    assert ("published" in res1.output) or ("updated" in res1.output)
    assert "https://boards.example.com/example_corp/jobs/" in res1.output
    assert "SYNTHETIC_SECRET_DESCRIPTION_" not in res1.output
    assert "0.9123" not in res1.output
    assert "0.8623" not in res1.output
    assert "embedding" not in res1.output.lower()

    saved_after_quit = load_labels_yaml(labels_file)
    assert len(saved_after_quit) == 2
    assert set(saved_after_quit.values()) == {"good", "bad"}

    # 3. Resume: skips the 2 already-labeled jobs, labels 1 more with 'm' and skips 1 with 's', then quits
    res2 = runner.invoke(
        app,
        ["label", "--config", str(cfg_path), "--file", str(labels_file), "--count", "6", "--seed", "7"],
        input="m\ns\nq\n",
    )
    assert res2.exit_code == 0, res2.output
    assert "Blind labeling 4 job(s)" in res2.output

    saved_resumed = load_labels_yaml(labels_file)
    assert len(saved_resumed) == 3
    assert set(saved_resumed.values()) == {"good", "maybe", "bad"}

    # 4. --list prints counts, total, and <10 warning
    res_list = runner.invoke(app, ["label", "--list", "--file", str(labels_file)])
    assert res_list.exit_code == 0, res_list.output
    assert "good:  1" in res_list.output
    assert "maybe: 1" in res_list.output
    assert "bad:   1" in res_list.output
    assert "total: 3" in res_list.output
    assert "Fewer than 10" in res_list.output

    # 5. --list with single distinct label warns on both <10 and <2 distinct
    single_lbl = tmp_path / "single.yaml"
    save_labels_yaml(single_lbl, {"greenhouse:example_corp:1": "good", "greenhouse:example_corp:2": "good"})
    res_list_single = runner.invoke(app, ["label", "--list", "--file", str(single_lbl)])
    assert res_list_single.exit_code == 0
    assert "Fewer than 10" in res_list_single.output
    assert "Fewer than 2 distinct" in res_list_single.output


def test_compare_models_uses_default_labels_includes_db_jobs_reports_missing_and_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps({"target_titles": ["Backend Engineer"], "skills": ["Python"], "summary": "Dev"}),
        encoding="utf-8",
    )
    db_path = tmp_path / "compare_labels.db"
    db = Database(db_path)

    # 6 jobs in DB: j-1..j-2 from fresh ranking, j-3..j-6 loaded via labels from DB
    all_jobs = [_make_job(i, emb_score=0.95 - i * 0.05) for i in range(1, 7)]
    db.save_jobs([j.model_dump() for j in all_jobs])

    # Default labels.yaml in CWD: includes 1 in top-2, 4 only in DB, plus 1 missing id!
    labels_path = tmp_path / "labels.yaml"
    save_labels_yaml(
        labels_path,
        {
            "greenhouse:example_corp:1": "good",
            "greenhouse:example_corp:3": "good",
            "greenhouse:example_corp:4": "maybe",
            "greenhouse:example_corp:5": "bad",
            "greenhouse:example_corp:6": "bad",
            "greenhouse:example_corp:missing-999": "good",
        },
    )

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
sources:
  greenhouse:
    companies: ["example_corp"]
paths:
  db_path: "{db_path}"
  profile_path: "{profile_path}"
""",
        encoding="utf-8",
    )

    class FakeRanker:
        def __init__(self, config, db=None):
            pass

        def rank(self, jobs, profile):
            return all_jobs[:2]  # Only j-1 and j-2 come from fresh rank

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "prompt" not in body:
            return httpx.Response(200, json={"done": True})
        payload = json.dumps(
            {
                "skills_match": "high",
                "seniority_match": "medium",
                "location_ok": "high",
                "evidence": "Python matches.",
                "matched_skills": ["Python"],
                "missing_skills": [],
                "reason": f"Scored by {body['model']}.",
            }
        )
        line1 = json.dumps({"response": payload, "done": False})
        line2 = json.dumps({"response": "", "done": True})
        return httpx.Response(200, content=(line1 + "\n" + line2 + "\n").encode("utf-8"))

    transport = httpx.MockTransport(handler)

    # Fresh fetch returns only top 2 jobs, so jobs 3..6 MUST be added from DB via labels.yaml!
    with patch("src.cli.fetch_filter_rank_jobs", return_value=all_jobs[:2]):
        with patch("src.cli.EmbeddingRanker", FakeRanker):
            with patch("src.cli.check_ollama_models_available", return_value=(True, [])):
                with patch(
                    "src.llm.compare.ModelLifecycleManager",
                    side_effect=lambda *a, **kw: __import__("src.llm.lifecycle", fromlist=["ModelLifecycleManager"]).ModelLifecycleManager(transport=transport),
                ):
                    from src.llm import get_llm_provider as real_get_provider

                    with patch(
                        "src.llm.compare.get_llm_provider",
                        side_effect=lambda cfg, d, **kw: real_get_provider(
                            cfg, d, **{k: v for k, v in kw.items() if k != "transport"}, transport=transport
                        ),
                    ):
                        res = runner.invoke(
                            app,
                            [
                                "compare-models",
                                "--models",
                                "m1,m2",
                                "--jobs",
                                "2",
                                "--config",
                                str(cfg_path),
                                "--yes",
                            ],
                        )

    assert res.exit_code == 0, res.output
    # Missing ID reported explicitly
    assert "greenhouse:example_corp:missing-999" in res.output
    # Summary printed before starting: 2 from ranking + 4 labeled added = 6 total
    assert "2 from ranking + 4 labeled added = 6 total" in res.output
    assert "m1, m2" in res.output
    assert "Estimated time:" in res.output

    compare_reports = sorted((tmp_path / "output").glob("compare-*.md"))
    assert len(compare_reports) == 1
    report_text = compare_reports[0].read_text(encoding="utf-8")

    # Report has 5 valid matched labels (good: 2, maybe: 1, bad: 2) -> full label table shown
    assert "Labels used**: 5 (good: 2, maybe: 1, bad: 2)" in report_text
    assert "| Model | Avg `good` | Avg `maybe` | Avg `bad` | `good` in Top Half |" in report_text
    assert "not enough labels for a meaningful comparison" not in report_text
    assert "Labels are the only ground truth." in report_text
    assert "SYNTHETIC_SECRET_DESCRIPTION_" not in report_text


def test_compare_report_too_few_labels_and_job_ids(tmp_path: Path):
    jobs = [_make_job(i, emb_score=0.9 - i * 0.05) for i in range(1, 6)]
    profile = CVProfile(target_titles=["Backend Engineer"], skills=["Python"])

    def make_res(score: int, reason: str) -> ScoreResult:
        return ScoreResult(
            score=score,
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="medium", location_ok="high"),
            matched_skills=["Python"],
            missing_skills=[],
            reason=reason,
        )

    s1 = ModelRunStats(
        model="m1",
        results={j.id: make_res(90 - idx * 10, f"m1 reason {idx}") for idx, j in enumerate(jobs)},
    )
    s2 = ModelRunStats(
        model="m2",
        results={j.id: make_res(50 + idx * 10, f"m2 reason {idx}") for idx, j in enumerate(jobs)},
    )

    # Fewer than 5 labels -> prints warning message instead of numbers
    few_labels = {jobs[0].id: "good", jobs[1].id: "bad", jobs[2].id: "maybe"}
    rep_few = generate_compare_report(
        jobs=jobs,
        model_stats=[s1, s2],
        profile=profile,
        labels=few_labels,
        output_dir=tmp_path / "few",
    )
    few_text = rep_few.read_text(encoding="utf-8")
    assert "Labels used**: 3 (good: 1, maybe: 1, bad: 1)" in few_text
    assert "not enough labels for a meaningful comparison" in few_text
    assert "| Model | Avg `good`" not in few_text
    assert "Labels are the only ground truth." in few_text
    # Disagreements include job IDs and no descriptions
    assert f"(ID: `{jobs[0].id}`)" in few_text
    assert "SYNTHETIC_SECRET_DESCRIPTION_" not in few_text

    # 5 labels but only 1 distinct label -> also prints not enough labels message
    one_class_labels = {j.id: "good" for j in jobs}
    rep_one = generate_compare_report(
        jobs=jobs,
        model_stats=[s1, s2],
        profile=profile,
        labels=one_class_labels,
        output_dir=tmp_path / "one",
    )
    one_text = rep_one.read_text(encoding="utf-8")
    assert "not enough labels for a meaningful comparison" in one_text
    assert "| Model | Avg `good`" not in one_text
