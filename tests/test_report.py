"""Unit tests for report generation, markdown escaping, deal-breaker display, and sorting."""

from datetime import datetime, timezone
from pathlib import Path
from src.config import ReportConfig, ScoringConfig, ScoringWeightsConfig
from src.models import CVProfile, Job, LLMSubRatings, ScoreResult
from src.report.generator import (
    FunnelStats,
    escape_markdown,
    format_posted_date,
    generate_markdown_report,
    sort_jobs,
)


def test_escape_markdown():
    unsafe_title = "Senior C++ / C# Developer <script>alert(1)</script> [Remote] *urgent*"
    escaped = escape_markdown(unsafe_title)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert r"\[Remote\]" in escaped
    assert r"\*urgent\*" in escaped


def test_sort_jobs_ties_and_unscored():
    j1 = Job(
        id="1",
        title="Job 1",
        company="A",
        url="u1",
        source="s",
        posted_at="2026-11-20T00:00:00Z",
        embedding_score=0.8,
        llm_score=85,
    )
    j2 = Job(
        id="2",
        title="Job 2",
        company="B",
        url="u2",
        source="s",
        posted_at="2026-11-15T00:00:00Z",
        embedding_score=0.7,
        llm_score=90,
    )
    j3 = Job(
        id="3",
        title="Job 3",
        company="C",
        url="u3",
        source="s",
        posted_at="2026-11-10T00:00:00Z",
        embedding_score=0.9,
        llm_score=85,
    )
    j4 = Job(
        id="4",
        title="Job 4",
        company="D",
        url="u4",
        source="s",
        posted_at="2026-11-18T00:00:00Z",
        embedding_score=0.8,
        llm_score=85,
    )
    j5 = Job(
        id="5",
        title="Job 5",
        company="E",
        url="u5",
        source="s",
        embedding_score=0.95,
        llm_score=None,
    )

    scored, unscored = sort_jobs([j1, j2, j3, j4, j5])

    assert len(scored) == 4
    assert len(unscored) == 1
    assert unscored[0].id == "5"

    assert scored[0].id == "2"
    assert scored[1].id == "3"
    assert scored[2].id == "1"
    assert scored[3].id == "4"


def test_generate_markdown_report(tmp_path: Path):
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "FastAPI"],
        summary="Backend developer",
    )
    funnel = FunnelStats(
        total_fetched=50,
        passed_filters=20,
        top_ranked=10,
        successfully_scored=8,
        unscored=2,
    )

    scored_job = Job(
        id="j-1",
        title="Python Engineer <Core>",
        company="Acme Corp",
        location="Remote, Worldwide",
        remote=True,
        url="https://acme.com/job1",
        posted_at="2026-11-20T10:00:00Z",
        source="greenhouse",
        llm_score=88,
        score_result=ScoreResult(
            score=88,
            model_score=90,
            final_score=88,
            profile_skill_coverage=1.0,
            embedding_similarity_norm=0.75,
            sub_ratings=LLMSubRatings(skills_match=9.0, seniority_match=8.0),
            matched_skills=["Python", "FastAPI"],
            missing_skills=["Docker"],
            reason="Excellent alignment with API backend stack.",
        ),
    )

    unscored_job = Job(
        id="j-2",
        title="Platform Engineer",
        company="Beta Inc",
        location="San Francisco, CA",
        remote=False,
        url="https://beta.com/job2",
        source="lever",
        embedding_score=0.75,
        llm_score=None,
    )

    report_path = generate_markdown_report(
        jobs=[scored_job, unscored_job],
        profile=profile,
        model_name="qwen2.5:3b",
        funnel=funnel,
        output_dir=tmp_path,
        timestamp=datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc),
    )

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")

    # Header and Funnel
    assert "Job Matcher Report" in content
    assert "Run Date" in content
    assert "**Total Fetched**: 50" in content
    assert "**Successfully Scored**: 8" in content
    assert "**Unscored / Failed**: 2" in content

    # Scored job details, breakdown, and escaping
    assert "Score: 88/100" in content
    assert "**Score Breakdown**: final=88/100 (model=90, coverage=100%, embedding=0.75)" in content
    assert "Python Engineer &lt;Core&gt;" in content
    assert "Python, FastAPI" in content
    assert "Missing Skills**: Docker" in content
    assert "Excellent alignment with API backend stack." in content

    # Unscored section
    assert "Unscored / Failed Jobs (1)" in content
    assert "Platform Engineer" in content

    assert scored_job.description not in content or scored_job.description == ""


def test_report_deal_breaker_display_and_show_skills_min_score_and_recompute(tmp_path: Path):
    profile = CVProfile(
        target_titles=["Backend Engineer"],
        skills=["Python", "FastAPI"],
        deal_breakers=["No unpaid overtime"],
    )
    funnel = FunnelStats(total_fetched=3, passed_filters=3, top_ranked=3, successfully_scored=3, unscored=0)

    # Job A: verified deal-breaker -> stays in report, shows "Deal-breaker:", hides Matched Skills
    job_db = Job(
        id="j-db",
        title="Backend With DealBreaker",
        company="Example One",
        url="https://example.com/1",
        source="greenhouse",
        description="Use Python and FastAPI with mandatory unpaid overtime.",
        embedding_score=0.9,
        score_result=ScoreResult(
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
            matched_skills=["Python", "FastAPI"],
            missing_skills=[],
            reason="Stack fits but violates deal-breaker.",
            deal_breaker_found=True,
            deal_breaker_verified=True,
            deal_breaker_quote="mandatory unpaid overtime",
        ),
    )
    # Job B: no deal-breaker, score below show_skills_min_score=60 -> hides Matched Skills, display-only
    job_low = Job(
        id="j-low",
        title="Low Fit Role",
        company="Example Two",
        url="https://example.com/2",
        source="greenhouse",
        description="Junior Python role with limited overlap.",
        embedding_score=0.2,
        score_result=ScoreResult(
            sub_ratings=LLMSubRatings(skills_match="low", seniority_match="low", location_ok="high"),
            matched_skills=["Python"],
            missing_skills=["React"],
            reason="Low fit.",
        ),
    )
    # Job C: clean high score -> shows Matched Skills
    job_good = Job(
        id="j-good",
        title="Great Python Role",
        company="Example Three",
        url="https://example.com/3",
        source="greenhouse",
        description="Mid-level Python and FastAPI backend role.",
        embedding_score=0.8,
        score_result=ScoreResult(
            sub_ratings=LLMSubRatings(skills_match="high", seniority_match="high", location_ok="high"),
            matched_skills=["Python", "FastAPI"],
            missing_skills=[],
            reason="Great fit.",
        ),
    )

    scoring_cfg = ScoringConfig(
        deal_breaker_cap=25,
        weights=ScoringWeightsConfig(model=0.7, coverage=0.2, embedding=0.1),
    )
    report_cfg = ReportConfig(show_skills_min_score=60)

    report_path = generate_markdown_report(
        jobs=[job_db, job_low, job_good],
        profile=profile,
        model_name="qwen2.5:3b",
        funnel=funnel,
        output_dir=tmp_path,
        timestamp=datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc),
        scoring_config=scoring_cfg,
        report_config=report_cfg,
    )
    text = report_path.read_text(encoding="utf-8")

    # Sorted by recomputed final_score: Great Python Role (98) > Backend With DealBreaker (47) > Low Fit Role (36)
    pos_good = text.index("Great Python Role")
    pos_db = text.index("Backend With DealBreaker")
    pos_low = text.index("Low Fit Role")
    assert pos_good < pos_db < pos_low

    # Job A stays in report and shows verified Deal-breaker quote
    assert "- **Deal-breaker:** mandatory unpaid overtime" in text

    # Matched Skills is shown ONLY once (for Great Python Role); hidden for job_db (deal-breaker) and job_low (< 60)
    assert text.count("**Matched Skills**") == 1


def test_report_date_kind_labels(tmp_path: Path):
    now = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    profile = CVProfile(target_titles=["Dev"], skills=["Python"])
    funnel = FunnelStats()

    j_pub = Job(
        id="1",
        title="Pub Job",
        company="Co",
        url="u1",
        source="greenhouse",
        posted_at="2026-11-26T12:00:00Z",
        date_kind="published",
        llm_score=90,
    )
    j_upd = Job(
        id="2",
        title="Upd Job",
        company="Co",
        url="u2",
        source="greenhouse",
        posted_at="2026-11-26T12:00:00Z",
        date_kind="updated",
        llm_score=85,
    )
    j_unk = Job(
        id="3",
        title="Unk Job",
        company="Co",
        url="u3",
        source="greenhouse",
        posted_at=None,
        date_unknown=True,
        llm_score=80,
    )

    report_path = generate_markdown_report(
        jobs=[j_pub, j_upd, j_unk],
        profile=profile,
        model_name="test",
        funnel=funnel,
        output_dir=tmp_path,
        timestamp=now,
    )
    content = report_path.read_text(encoding="utf-8")
    assert "published 3 days ago" in content
    assert "updated 3 days ago" in content
    assert "date unknown" in content


def test_format_posted_date_all_date_kinds():
    now = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    three_days_ago = "2026-11-26T12:00:00Z"

    j_created = Job(id="1", title="T", company="C", url="u", source="lever", posted_at=three_days_ago, date_kind="created")
    j_published = Job(id="2", title="T", company="C", url="u", source="greenhouse", posted_at=three_days_ago, date_kind="published")
    j_updated = Job(id="3", title="T", company="C", url="u", source="greenhouse", posted_at=three_days_ago, date_kind="updated")
    j_none_with_date = Job(id="4", title="T", company="C", url="u", source="lever", posted_at=three_days_ago, date_kind=None)
    j_none_no_date = Job(id="5", title="T", company="C", url="u", source="lever", posted_at=None, date_kind=None)

    assert format_posted_date(j_created, now) == "created 3 days ago"
    assert format_posted_date(j_published, now) == "published 3 days ago"
    assert format_posted_date(j_updated, now) == "updated 3 days ago"
    assert format_posted_date(j_none_with_date, now) == "posted 3 days ago"
    assert format_posted_date(j_none_no_date, now) == "date unknown"
