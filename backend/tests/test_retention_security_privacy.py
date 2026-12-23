"""Issue #195 security and privacy tests for assessment data retention.

These tests exercise only interfaces the application actually exposes. The
backend currently has no HR attempt listing/details routes, no export routes,
no recording-content routes, and no new retention-specific authorization
dependency, so this module does not invent endpoints or role checks. It verifies the boundaries
that do exist: the fail-closed purge gate, the eligibility service, the
internal worker's claim fence, the candidate invitation-validation response,
diagnostic sanitization, and the storage abstraction.

All database fixtures use in-memory SQLite. No development or production
database is contacted, no ``.env`` file is read, and no real storage provider
or LLM is called. Storage is an in-memory ``ObjectStorage`` double that records
every reference it is asked to delete.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.sqlite import INTEGER
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from sqlalchemy.sql.sqltypes import BigInteger

from app.database.base import Base
from app.main import app
from app.route_registry import registered_route_paths
from app.models import (
    AssessmentAttempt,
    AssessmentRetentionProcessing,
    AttemptEvent,
    AttemptEventType,
    AttemptQuestionOrder,
    AttemptStatus,
    Candidate,
    CandidateAnswer,
    CandidateConsent,
    Exam,
    ExamInvitation,
    ExamQuestion,
    ExamQuestionOption,
    ExamStatus,
    HRDecision,
    User,
    InvitationStatus,
    RecordingMetadata,
    RetentionProcessingStatus,
)
from app.models.recording_metadata import RecordingStatus
from app.schemas.invitation_validation import InvitationValidationOutcome
from app.services import retention_processing as rp
from app.services import retention_purge as purge_service
from app.services.candidate_identity import anonymize_candidate, is_anonymized_candidate
from app.services.invitation_token import (
    generate_invitation_token,
    hash_invitation_token,
)
from app.services.retention_eligibility import (
    DEFAULT_RETENTION_DAYS,
    classify_retention_eligibility,
    load_retention_days,
)
from app.services.retention_purge import (
    PURGE_ENABLED_ENV,
    PURGE_POLICY_APPROVED_ENV,
    PURGE_STAGES,
    PurgeStatus,
    load_purge_policy,
    purge_exam_data,
    resolve_stage_selection,
)
from app.storage.storage_interface import (
    ObjectStorage,
    StorageDeleteOutcome,
    StorageDeleteResult,
    StorageUnavailableError,
)
from app.worker.config import RetentionWorkerConfig, load_worker_config
from app.worker.retention_worker import RetentionWorker

NOW = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)
DEADLINE = NOW - DEFAULT_RETENTION_DAYS * DAY
PURGE_ENV = {PURGE_ENABLED_ENV: "true", PURGE_POLICY_APPROVED_ENV: "true"}
ENDPOINT = "/api/v1/candidates/invitations/validate"

PII = ("Sara", "Ahmadi", "sara.ahmadi@example.com", "+989121234567")
SECRETS = (
    "Bearer abcdef123456",
    "eyJhbGciOiJIUzI1NiJ9.payload.signature",
    "session-secret-value",
    "storage-password-value",
)


@compiles(JSONB, "sqlite")
def _jsonb_as_sqlite(type_, compiler, **kwargs):
    return "JSON"


@compiles(BigInteger, "sqlite")
def _bigint_as_sqlite(type_, compiler, **kwargs):
    return compiler.visit_INTEGER(INTEGER(), **kwargs)


@pytest.fixture
def db_engine():
    """Fresh in-memory database per test; no external database is contacted."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    column = AttemptEvent.__table__.c.event_metadata
    original_default = column.server_default
    option_index = next(
        (
            index
            for index in ExamQuestionOption.__table__.indexes
            if index.name == "uq_exam_question_options_one_correct"
        ),
        None,
    )
    column.server_default = None
    if option_index is not None:
        ExamQuestionOption.__table__.indexes.discard(option_index)
    try:
        Base.metadata.create_all(engine)
    finally:
        column.server_default = original_default
        if option_index is not None:
            ExamQuestionOption.__table__.indexes.add(option_index)
    yield engine
    engine.dispose()


@pytest.fixture
def db(db_engine):
    with Session(db_engine) as session:
        yield session


class ControlledStorage:
    """In-memory ObjectStorage that records real mutations and can fail on demand."""

    def __init__(self, objects=(), failing=()):
        self.objects = set(objects)
        self.failing = set(failing)
        self.calls: list[str] = []
        self.outcomes: list[StorageDeleteOutcome] = []

    def delete_object(self, reference: str) -> StorageDeleteResult:
        self.calls.append(reference)
        if reference in self.failing:
            raise StorageUnavailableError("storage temporarily unavailable")
        if reference in self.objects:
            self.objects.discard(reference)
            outcome = StorageDeleteOutcome.DELETED
        else:
            outcome = StorageDeleteOutcome.ALREADY_ABSENT
        self.outcomes.append(outcome)
        return StorageDeleteResult(reference, outcome)


def make_worker(db_engine, *, storage=None, environ=None, config=None):
    return RetentionWorker(
        config=config
        or RetentionWorkerConfig(
            enabled=True,
            poll_interval_seconds=1.0,
            batch_size=10,
            lease_seconds=300,
        ),
        storage=storage or ControlledStorage(),
        session_factory=lambda: Session(db_engine),
        environ=PURGE_ENV if environ is None else environ,
        sleep=lambda _seconds: None,
    )


def seed_exam(
    db,
    *,
    exam_id=1,
    available_until=None,
    storage_ref=None,
    question_text="Question text must never be logged",
    image_reference="images/reusable-question.png",
    official_score=None,
    max_score=None,
    hr_decision=HRDecision.UNSET,
    decided_by_id=None,
):
    """Seed one fully populated expired exam with sensitive markers."""

    hr = User(
        id=exam_id,
        username=f"hr{exam_id}",
        password_hash="hash",
        first_name="Hr",
        last_name="User",
        position="Manager",
    )
    db.add(hr)
    db.flush()
    exam = Exam(
        id=exam_id,
        name=f"Exam {exam_id}",
        status=ExamStatus.PUBLISHED,
        duration_minutes=25,
        available_from=(available_until or DEADLINE) - 200 * DAY,
        available_until=available_until or DEADLINE,
        created_by_hr_user_id=hr.id,
    )
    db.add(exam)
    db.flush()
    candidate = Candidate(
        id=exam_id,
        first_name="Sara",
        last_name="Ahmadi",
        email="sara.ahmadi@example.com",
        phone="+989121234567",
    )
    db.add(candidate)
    db.flush()
    invitation = ExamInvitation(
        id=exam_id,
        exam_id=exam_id,
        candidate_id=candidate.id,
        status=InvitationStatus.ACCEPTED,
        token_hash=f"{exam_id:064x}",
        created_at=NOW - 200 * DAY,
        # Invitation expiry and attempt deadline are deliberately unrelated to
        # the retention deadline.
        expires_at=NOW - 180 * DAY,
    )
    db.add(invitation)
    db.flush()
    attempt = AssessmentAttempt(
        id=exam_id,
        exam_id=exam_id,
        candidate_id=candidate.id,
        exam_invitation_id=invitation.id,
        status=AttemptStatus.SUBMITTED,
        deadline_at=NOW - 189 * DAY,
        official_score=official_score,
        max_score=max_score,
        hr_decision=hr_decision,
        hr_decided_by_id=decided_by_id,
        hr_decision_updated_at=NOW - 148 * DAY if decided_by_id else None,
    )
    db.add(attempt)
    db.flush()
    question = ExamQuestion(
        id=exam_id,
        exam_invitation_id=invitation.id,
        text=question_text,
        score=10,
        image_reference=image_reference,
    )
    db.add(question)
    db.flush()
    option = ExamQuestionOption(
        id=exam_id,
        exam_invitation_id=invitation.id,
        exam_question_id=question.id,
        text="Secret answer option",
        is_correct=True,
        position=1,
    )
    db.add(option)
    db.flush()
    db.add(
        AttemptQuestionOrder(
            id=exam_id,
            attempt_id=attempt.id,
            exam_invitation_id=invitation.id,
            exam_question_id=question.id,
            position=1,
        )
    )
    db.flush()
    db.add(
        CandidateAnswer(
            id=exam_id,
            attempt_id=attempt.id,
            exam_question_id=question.id,
            selected_option_id=option.id,
            submitted_at=NOW - 189 * DAY,
        )
    )
    db.add(
        AttemptEvent(
            id=exam_id,
            attempt_id=attempt.id,
            event_type=AttemptEventType.TAB_HIDDEN,
            occurred_at=NOW - 189 * DAY,
            event_metadata={},
        )
    )
    if storage_ref:
        db.add(
            RecordingMetadata(
                id=exam_id,
                attempt_id=attempt.id,
                source="webcam",
                status=RecordingStatus.COMPLETED,
                storage_reference=storage_ref,
                media_type="video/webm",
                file_size_bytes=1024,
            )
        )
    db.add(
        CandidateConsent(
            id=exam_id,
            exam_invitation_id=invitation.id,
            accepted_at=NOW - 190 * DAY,
            consent_text_version=1,
        )
    )
    db.commit()
    return exam


def seed_processing_record(
    db, exam_id, *, status=RetentionProcessingStatus.PENDING, **fields
):
    values = dict(
        exam_id=exam_id,
        status=status,
        attempt_count=0 if status is RetentionProcessingStatus.PENDING else 1,
    )
    values.update(fields)
    record = AssessmentRetentionProcessing(**values)
    db.add(record)
    db.flush()
    return record


# --- 1. Unauthorized retention execution -----------------------------------


def test_purge_requires_both_policy_flags_from_controlled_environment(db_engine):
    """A caller cannot authorize a purge by passing a fake approval object."""
    for environ in (
        {},
        {PURGE_ENABLED_ENV: "true"},
        {PURGE_POLICY_APPROVED_ENV: "true"},
        {PURGE_ENABLED_ENV: "false", PURGE_POLICY_APPROVED_ENV: "true"},
    ):
        assert load_purge_policy(environ).allows_purge is False

    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        result = purge_exam_data(
            db, 1, storage=storage, now=NOW, environ={PURGE_ENABLED_ENV: "true"}
        )
    assert result.status is PurgeStatus.POLICY_DISABLED
    assert result.stages_completed == ()
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None
        assert db.scalar(select(RecordingMetadata)) is not None
        candidate = db.get(Candidate, 1)
        assert (candidate.first_name, candidate.email) == (
            "Sara",
            "sara.ahmadi@example.com",
        )


def test_worker_config_fails_closed_when_purge_policy_is_not_approved():
    """An enabled worker without an approved purge policy is a config error."""
    for environ in (
        {"RETENTION_WORKER_ENABLED": "true"},
        {"RETENTION_WORKER_ENABLED": "true", PURGE_ENABLED_ENV: "true"},
        {
            "RETENTION_WORKER_ENABLED": "true",
            PURGE_ENABLED_ENV: "true",
            PURGE_POLICY_APPROVED_ENV: "false",
        },
    ):
        with pytest.raises(ValueError, match="purge policy is not explicitly enabled"):
            load_worker_config(environ)
    disabled = load_worker_config(
        {
            "RETENTION_WORKER_ENABLED": "false",
            PURGE_ENABLED_ENV: "true",
            PURGE_POLICY_APPROVED_ENV: "true",
        }
    )
    assert disabled.allows_destructive_processing is False


def test_disabled_worker_cannot_delete_data(db_engine):
    """A disabled worker performs no discovery, claim, or deletion."""
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    config = RetentionWorkerConfig(
        enabled=False,
        poll_interval_seconds=1.0,
        batch_size=10,
        lease_seconds=300,
    )
    worker = make_worker(db_engine, storage=storage, config=config)
    assert worker.poll_once() == ()
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None
        assert db.scalar(select(AssessmentRetentionProcessing)) is None


def test_candidate_validation_request_rejects_retention_control_parameters(monkeypatch):
    """Browser-supplied retention flags are not part of the candidate contract."""
    from app.database.connection import get_db

    monkeypatch.setattr(app, "dependency_overrides", {})
    app.dependency_overrides[get_db] = lambda: None
    client = TestClient(app)
    try:
        for extra in (
            {"retention_days": 0},
            {"retention_enabled": True},
            {"force_purge": True},
            {"available_until": "2020-01-01T00:00:00Z"},
            {"exam_id": 1},
        ):
            response = client.post(ENDPOINT, json={"token": "anything", **extra})
            assert response.status_code == 422
            body = response.json()
            assert body["detail"][0]["type"] == "extra_forbidden"
            # The extra values are rejected, not processed: no retention
            # outcome, candidate data, or exam identifier is returned.
            serialized = str(body).lower()
            for forbidden in ("eligible", "purged", "deleted", "candidate_id", "sara"):
                assert forbidden not in serialized
    finally:
        app.dependency_overrides.clear()
        client.close()


def test_candidate_validation_cannot_alter_retention_eligibility(
    db_engine, monkeypatch
):
    """Candidate-facing calls neither change the exam clock nor purge data."""
    from app.database.connection import get_db
    from app.services import invitation_validation as validation

    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    raw_token = generate_invitation_token()
    with Session(db_engine) as db:
        invitation = db.get(ExamInvitation, 1)
        invitation.token_hash = hash_invitation_token(raw_token)
        db.commit()

    monkeypatch.setattr(app, "dependency_overrides", {})
    app.dependency_overrides[get_db] = lambda: Session(db_engine)
    monkeypatch.setattr(validation, "_utc_now", lambda: NOW)
    client = TestClient(app)
    try:
        response = client.post(ENDPOINT, json={"token": raw_token})
        assert response.status_code == 200
        # The seeded attempt is Submitted, so the candidate API reports a
        # terminal attempt. It reveals no retention or identity information.
        assert (
            response.json()["outcome"]
            == InvitationValidationOutcome.TERMINAL_ATTEMPT.value
        )
    finally:
        app.dependency_overrides.clear()
        client.close()

    with Session(db_engine) as db:
        exam = db.get(Exam, 1)
        # SQLite drops tzinfo on round-trip; the service normalizes to UTC.
        assert exam.available_until.replace(tzinfo=timezone.utc) == DEADLINE
        assert classify_retention_eligibility(exam, now=NOW).status.value == "Eligible"
        assert db.scalar(select(CandidateAnswer)) is not None
        assert db.scalar(select(RecordingMetadata)) is not None


# --- 2. Premature deletion and eligibility safeguards ----------------------


@pytest.mark.parametrize(
    "offset",
    [1 * DAY, DEFAULT_RETENTION_DAYS * DAY - timedelta(seconds=1)],
)
def test_no_deletion_before_available_until_plus_retention_window(db_engine, offset):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        exam = db.get(Exam, 1)
        exam.available_until = NOW - offset
        db.commit()
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
    assert result.status is PurgeStatus.REJECTED
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None
        assert db.scalar(select(RecordingMetadata)) is not None
        assert db.get(Candidate, 1).first_name == "Sara"


def test_worker_does_not_discover_exam_before_deadline(db_engine):
    # The worker uses the real wall clock, so seed relative to it rather than
    # the fixed NOW used by direct service tests.
    real_now = datetime.now(timezone.utc)
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(
        Session(db_engine),
        exam_id=1,
        available_until=real_now - (DEFAULT_RETENTION_DAYS * DAY - timedelta(days=1)),
        storage_ref="recording-1",
    )
    worker = make_worker(db_engine, storage=storage)
    assert worker.poll_once() == ()
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None


def test_invitation_expiry_and_attempt_timestamps_do_not_override_deadline(db_engine):
    """Earlier invitation/attempt timestamps do not make an exam eligible."""
    storage = ControlledStorage()
    seed_exam(
        Session(db_engine),
        exam_id=1,
        available_until=NOW - (DEFAULT_RETENTION_DAYS * DAY - DAY),
    )
    with Session(db_engine) as db:
        invitation = db.get(ExamInvitation, 1)
        invitation.expires_at = NOW - 500 * DAY
        attempt = db.get(AssessmentAttempt, 1)
        attempt.deadline_at = NOW - 500 * DAY
        attempt.completed_at = NOW - 500 * DAY
        db.commit()
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
    assert result.status is PurgeStatus.REJECTED
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None


def test_retry_revalidates_eligibility_after_exam_deadline_is_moved(db_engine):
    """A resumed stage is not a bypass around the current eligibility rule."""
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        seed_processing_record(
            db,
            1,
            status=RetentionProcessingStatus.IN_PROGRESS,
            processing_started_at=NOW - DAY,
            lease_owner="worker-a",
            lease_expires_at=NOW + timedelta(seconds=1),
            heartbeat_at=NOW,
            last_successful_stage=PURGE_STAGES[0],
        )
        db.commit()
        # Move the exam into the future after the first stage was recorded.
        exam = db.get(Exam, 1)
        exam.available_until = NOW + DAY
        db.commit()
        # The stale owner's lease expired at NOW + 300s; reclaim at a later
        # wall clock so the new claim is valid.
        claim = rp.claim_exam(db, 1, now=NOW + DAY, lease_seconds=300)
        db.commit()
        assert claim is not None
        result = rp.execute_next_stage(
            db, claim, storage=storage, now=NOW + DAY, environ=PURGE_ENV
        )
        db.commit()

    assert result.status is PurgeStatus.REJECTED
    assert result.stages_completed == ()
    assert storage.calls == []
    with Session(db_engine) as db:
        record = db.get(AssessmentRetentionProcessing, 1)
        assert record.last_successful_stage == PURGE_STAGES[0]
        assert db.scalar(select(AttemptEvent)) is not None


# --- 3. Retained records and reusable assets -------------------------------


def test_purge_preserves_minimal_records_and_reusable_question_assets(db_engine):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(
        Session(db_engine),
        exam_id=1,
        storage_ref="recording-1",
        official_score=18,
        max_score=20,
        hr_decision=HRDecision.ACCEPTED,
        decided_by_id=1,
        question_text="Reusable question text",
        image_reference="images/reusable-question.png",
    )
    with Session(db_engine) as db:
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
        assert result.status is PurgeStatus.PURGED

    with Session(db_engine) as db:
        attempt = db.get(AssessmentAttempt, 1)
        assert attempt.id == 1
        assert attempt.status is AttemptStatus.SUBMITTED
        assert attempt.official_score == 18
        assert attempt.max_score == 20
        assert attempt.hr_decision is HRDecision.ACCEPTED
        assert attempt.hr_decided_by_id == 1
        question = db.get(ExamQuestion, 1)
        assert question.text == "Reusable question text"
        assert question.image_reference == "images/reusable-question.png"
        assert db.get(ExamQuestionOption, 1).text == "Secret answer option"
        assert db.get(ExamInvitation, 1) is not None
        assert db.get(Candidate, 1) is not None
        assert db.get(AssessmentRetentionProcessing, 1) is None

    # Question images are plain String references in this codebase: no object
    # storage integration exists for them, so the storage double must never see
    # the question image reference.
    assert "images/reusable-question.png" not in storage.calls
    assert storage.objects == set()


def test_completed_processing_cannot_trigger_repeated_deletion(db_engine):
    storage = ControlledStorage()
    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        seed_processing_record(
            db,
            1,
            status=RetentionProcessingStatus.COMPLETED,
            processing_started_at=NOW - 2 * DAY,
            processing_completed_at=NOW - DAY,
        )
        db.commit()
        decision = classify_retention_eligibility(db.get(Exam, 1), now=NOW)
    assert decision.status.value == "Already Processed"

    worker = make_worker(db_engine, storage=storage)
    assert worker.process_exam(1) is None
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None
        assert db.scalar(select(CandidateConsent)) is not None
        assert db.get(Candidate, 1).first_name == "Sara"


def test_purge_repeated_after_completion_does_not_delete_retained_records(db_engine):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        first = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        assert first.succeeded
        db.commit()
    with Session(db_engine) as db:
        second = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        assert second.succeeded
        db.commit()
        assert db.get(AssessmentAttempt, 1) is not None
        assert db.get(ExamQuestion, 1) is not None
        assert db.get(Candidate, 1) is not None
        assert db.scalar(select(CandidateAnswer)) is None
    # The metadata row is gone after the first purge, so a second purge has no
    # storage reference left to delete. No object is resurrected.
    assert storage.calls == ["recording-1"]


# --- 4. Candidate identity and API disclosure ------------------------------


def test_candidate_identity_preserved_while_another_exam_requires_it(db_engine):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        # Same candidate, second exam not yet past its retention deadline.
        other = Exam(
            id=2,
            name="Exam 2",
            status=ExamStatus.PUBLISHED,
            duration_minutes=25,
            available_from=NOW - DAY,
            available_until=NOW + 90 * DAY,
            created_by_hr_user_id=1,
        )
        db.add(other)
        db.flush()
        db.add(
            ExamInvitation(
                id=2,
                exam_id=2,
                candidate_id=1,
                status=InvitationStatus.PENDING,
                token_hash=f"{2:064x}",
                created_at=NOW,
                expires_at=NOW + DAY,
            )
        )
        db.commit()
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
        assert 1 in result.candidates_preserved

    with Session(db_engine) as db:
        candidate = db.get(Candidate, 1)
        assert (candidate.first_name, candidate.last_name) == ("Sara", "Ahmadi")
        assert candidate.email == "sara.ahmadi@example.com"
        assert candidate.phone == "+989121234567"
        assert is_anonymized_candidate(candidate) is False


def test_anonymized_identity_is_not_recoverable_through_candidate_api(
    db_engine, monkeypatch
):
    """The only deployed candidate endpoint exposes no identity or contact data."""
    from app.database.connection import get_db
    from app.services import invitation_validation as validation

    seed_exam(Session(db_engine), exam_id=1)
    raw_token = generate_invitation_token()
    with Session(db_engine) as db:
        invitation = db.get(ExamInvitation, 1)
        invitation.token_hash = hash_invitation_token(raw_token)
        db.commit()
        result = purge_exam_data(
            db, 1, storage=ControlledStorage(), now=NOW, environ=PURGE_ENV
        )
        db.commit()
        assert result.status is PurgeStatus.PURGED
        candidate = db.get(Candidate, 1)
        assert (candidate.first_name, candidate.last_name) == ("Deleted", "Deleted")
        assert candidate.email is None and candidate.phone is None

    monkeypatch.setattr(app, "dependency_overrides", {})
    app.dependency_overrides[get_db] = lambda: Session(db_engine)
    monkeypatch.setattr(validation, "_utc_now", lambda: NOW)
    client = TestClient(app)
    try:
        response = client.post(ENDPOINT, json={"token": raw_token})
        assert response.status_code == 200
        serialized = str(response.json()).lower()
        for forbidden in (
            *PII,
            "deleted",
            "answer",
            "score",
            "question",
            "candidate_id",
        ):
            assert forbidden.lower() not in serialized
    finally:
        app.dependency_overrides.clear()
        client.close()


def test_anonymized_candidate_cannot_be_resolved_as_identity_match(db_engine):
    """Retention anonymization cannot be reversed by re-registration."""
    from app.services.candidate_identity import resolve_candidate

    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        purge_exam_data(db, 1, storage=ControlledStorage(), now=NOW, environ=PURGE_ENV)
        db.commit()
        match = resolve_candidate(
            db,
            first_name="Sara",
            last_name="Ahmadi",
            email="sara.ahmadi@example.com",
            phone="+989121234567",
        )
    assert match.status == "new"
    assert match.candidate is None


def test_anonymize_candidate_preserves_primary_key(db_engine):
    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        candidate = db.get(Candidate, 1)
        original_id = candidate.id
        anonymize_candidate(candidate)
        db.commit()
        assert db.get(Candidate, original_id) is not None
        assert db.get(Candidate, original_id).id == original_id


def test_no_api_route_exposes_retention_or_deleted_sensitive_data():
    """The deployed route table exposes only the approved HR event export route.

    The candidate recording-session route exposes recording metadata only, not
    media content or storage references. The route table also carries the
    candidate-owned event intake, the HR event summary, and the authenticated
    HR media route scoped to one exam, attempt, and source.

    The exam routes are creation (Issue #64) and configuration update
    (Issue #66). The update route takes the exam id in the path and returns the
    same exam configuration shape; neither route reaches attempt, candidate,
    question, answer, or key data.
    """
    paths = {route.path for route in app.routes}
    # Feature routes are declared in their own dedicated modules and collected
    # through the shared route registry, so this guard never hard-codes a
    # feature-specific path. The union keeps the approval requirement: an
    # unregistered route still fails the equality check below.
    assert paths == {
        ENDPOINT,
        "/api/v1/auth/change-password",
        # Issue #91: candidate identity verification. It accepts an invitation
        # token and the candidate's own contact identifiers and returns one
        # generic outcome. It resolves the Candidate only through the validated
        # invitation, exposes no candidate id, stored contact details, question,
        # option, answer key, or score, creates no attempt, and starts nothing.
        # Identity matching and the FR-11 lockout are decided by the Issue #88
        # and Issue #90 services; the route only maps outcomes to HTTP.
        "/api/v1/candidates/identity-verification",
        # Issue #111: candidate assessment start accepts an invitation token
        # and delegates preparation/startup rules to existing services. Its
        # response omits questions, options, answers, scores, and the token.
        "/api/v1/candidates/assessment/start",
        # Issue #247: heartbeat accepts the invitation and owning browser's
        # session credentials. It only refreshes the session lease and returns
        # lease expiry plus an interaction-permission boolean; it exposes no
        # candidate, attempt, question, answer, recording, or retention data.
        "/api/v1/candidates/assessment/heartbeat",
        # Issue #120 preparation: accepts the invitation token and the session
        # credentials, prepares or reuses the invitation's Attempt without
        # activating it, and returns only the attempt id and the Not Started
        # status. It exposes no question, option, answer, key, score, candidate
        # identity, or recording data, and it starts no timer.
        "/api/v1/candidates/assessment/prepare",
        # Candidate event intake accepts only approved telemetry for the
        # validated active session and returns a fixed acknowledgement.
        "/api/v1/candidates/attempt-events",
        # Issue #98: candidate recording-consent submission. It accepts the
        # invitation token and the affirmative decision only, and returns the
        # server acceptance instant. It exposes no candidate id, stored contact
        # details, question, option, answer key, or score, creates no attempt,
        # starts no timer, and initialises no recording. Invitation eligibility is
        # decided by the Issue #85 service, identity by the #96 state, and the
        # one-time decision by the Issue #97 service; the route only maps outcomes
        # to HTTP. The path deliberately avoids the word "recording": this guard
        # The route-fragment guard below permits only the metadata-only
        # recording-session route; consent itself carries no recording data.
        "/api/v1/candidates/consent",
        # Issue #117: candidate recording-session metadata only. The endpoint
        # initializes/transitions webcam and screen metadata; it does not accept
        # or return media content, public URLs, or storage references, and it
        # does not start the assessment attempt.
        "/api/v1/candidates/recording-session",
        # Issue #142 media routes: chunk upload and finalization. Both are
        # candidate-only and require the owning session, and both return a fixed
        # acknowledgement of the source state -- an accepted/duplicate flag and a
        # status, or a completed flag and a status. Neither returns media content,
        # a storage path, a public URL, a storage reference, or any candidate,
        # invitation, attempt, question, answer, or score value. The bytes travel
        # inbound only. The paths deliberately avoid the word "recording" in the
        # fragment guard's sense below: see that guard's comment.
        "/api/v1/candidates/recording-chunk",
        "/api/v1/candidates/recording-finalize",
        # Issue #143 session takeover: an explicit ownership claim. It accepts the
        # invitation token and the claiming browser's session id and returns that
        # session id and the new generation counter only. It exposes no session
        # owner hash, no prior session id, no media, storage reference, question,
        # answer, key, score, or candidate identity, and it is the only route that
        # moves ownership -- ordinary recording calls never do so.
        "/api/v1/candidates/session-takeover",
        # Issue #145: candidate assessment re-entry. It accepts the invitation
        # token and the browser session id only, resolves the attempt on the
        # Backend, and returns the existing attempt's status, its
        # deadline-derived remaining time, the persisted current question with
        # the candidate's own saved selection, and the recording/connectivity
        # state. It creates no attempt, resets no timer, position, or answer, and
        # exposes no media content, storage reference, score, answer key, raw
        # token, or session owner hash. The path deliberately avoids the word
        # "recording" so the metadata-only recording-route guard below is
        # unaffected.
        "/api/v1/candidates/assessment/re-entry",
        # Issue #125: candidate current-question retrieval. It accepts the
        # invitation token only and returns the single question at the attempt's
        # persisted current position, mapped through the Issue #121
        # CandidateQuestion contract: question text, optional image reference,
        # position, and option text/position. It exposes no answer key,
        # correctness flag, score, template metadata, or invitation, candidate,
        # exam, or attempt identifier, and it mutates nothing. The position is
        # read from AssessmentAttempt.current_question_position by the Issue #124
        # service; the route never accepts one from the client and never
        # advances it.
        "/api/v1/candidates/current-question",
        # Issue #129: candidate answer auto-save. It accepts the invitation
        # token and either one snapshot ExamQuestionOption identifier or an
        # explicit clear, and returns the stored option identifier and the
        # server instant only. It exposes no answer key, correctness flag,
        # score, question or option text, and no invitation, candidate, exam,
        # attempt, or question identifier. The current question, the option
        # membership, the terminal-state refusal, and the active-interruption
        # refusal are all decided by the Issue #128 service; the route only
        # adapts the request, commits once, and maps outcomes to HTTP.
        "/api/v1/candidates/answer",
        # Issue #131: candidate next-question navigation. It accepts the
        # invitation token only, advances the attempt's persisted current
        # position by exactly one, and returns that new position, whether the
        # question is the final one, and the candidate-safe question at the new
        # position. It exposes no answer key, correctness flag, score, or HR
        # metadata, and no invitation, candidate, exam, or attempt identifier.
        # The lifecycle gate, the interruption gate, the one-way advance, and
        # the final-question refusal are all decided by the Issue #130 service,
        # and the question read by Issue #124; the route only adapts the two,
        # commits once, and maps outcomes to HTTP.
        "/api/v1/candidates/next-question",
        # Issue #134: candidate final assessment submission. It accepts the
        # invitation token only and returns the attempt status, the
        # server-recorded submission instant, and the number of questions left
        # unanswered. It exposes no answer key, correctness flag, score, HR
        # metadata, per-question detail, and no invitation, candidate, exam, or
        # attempt identifier, and it neither reads nor returns recording data.
        # The attempt resolution, the eligibility gate, the In Progress ->
        # Submitted transition, the server completion instant, and the
        # unanswered count are all decided by the Issue #133 service; the route
        # only adapts the request, commits once, and maps outcomes to HTTP.
        "/api/v1/candidates/submission",
        # Issue #149: candidate pre-submission review. It accepts only the
        # invitation token and returns the three counts computed by Issue #148
        # over the persisted question order and answers. It is read-only and
        # exposes no identifiers, answer key, correctness, scores, question
        # content, or HR-only data.
        "/api/v1/candidates/pre-submission-review",
        "/api/v1/health",
        # Issue #83: one shared staff login endpoint; no registration.
        "/api/v1/auth/staff-login",
        # Stateless HR assistant chat: authenticated HR roles only, forwards one
        # message to the Agent Service and returns one answer. It stores nothing,
        # reads no database row, and exposes no candidate, exam, question,
        # answer, key, score, recording, or retention data.
        "/api/v1/assistant/chat",
        # Issue #245: authenticated HR management routes only; no assessment data.
        "/api/v1/hr/accounts",
        "/api/v1/hr/accounts/{target_hr_user_id}/grant-hr-admin",
        "/api/v1/hr/accounts/{target_hr_user_id}/revoke-hr-admin",
        # Issue #245: authenticated technical-support account and profile-image
        # management routes; these expose no assessment or retention data.
        "/api/v1/hr/technical-support-accounts",
        "/api/v1/hr/profile-images",
        "/api/v1/hr/profile-images/{image_reference}",
        # Issue #64: authenticated HR exam creation only. It accepts a name,
        # duration, and availability window and returns the persisted exam
        # configuration; it exposes no candidate, question, answer, or key data.
        "/api/v1/exams",
        # Issue #66: authenticated HR exam configuration update. It accepts a
        # partial duration/availability payload and returns the persisted exam
        # configuration; the FR-01 edit lock is decided by the Issue #65 service.
        # It exposes no attempt, candidate, question, answer, or key data.
        "/api/v1/exams/{exam_id}",
        # Issue #217: authenticated HR candidate listing for one exam. It returns
        # only permitted candidate identity/contact fields and invitation/attempt
        # statuses; it exposes no candidate database ID, token, answers, keys,
        # question content, scores, or recording data.
        "/api/v1/exams/{exam_id}/candidates",
        # Issue #159: authenticated HR exam attempt listing, scoped to one exam.
        "/api/v1/exams/{exam_id}/attempts",
        # Issue #77: authenticated HR exam publication. It accepts no request
        # body, takes the exam id in the path, and returns the persisted exam
        # configuration with status Published. Eligibility, the FR-08 validation,
        # and the state transition are decided by the Issue #76 service. It
        # exposes no question text, option text, answer key, candidate, or
        # attempt data, and it creates no invitation.
        "/api/v1/exams/{exam_id}/publication",
        # Issue #155: authenticated HR exam cancellation. It accepts no request
        # body, takes the exam id in the path, and returns the persisted exam
        # configuration with status Cancelled. Which exam states are cancellable,
        # which attempt states move, and the recording finalization are decided by
        # the Issue #154 service. It exposes no question text, option text, answer
        # key, candidate identity, attempt identifier, or recording data, and it
        # deletes nothing: cancellation closes recording sources, it does not
        # change retention.
        "/api/v1/exams/{exam_id}/cancellation",
        # Issue #84: authenticated HR candidate registration. It accepts candidate
        # contact details and an explicit ExamQuestion selection and returns the
        # created invitation with the raw invitation token once. The token is a
        # bearer credential for the candidate flow, not assessment content: the
        # response carries no question text, option text, answer key, score,
        # attempt, or recording data, and the token digest is never returned.
        # Candidate reuse, selection validation, and token generation are decided
        # by the Issue #80 service; the route only maps outcomes to HTTP.
        "/api/v1/exams/{exam_id}/invitations",
        # Issue #71: authenticated HR template question creation. It accepts a
        # question and its complete option set and returns the persisted
        # question with correctness flags to the authorized HR caller only.
        # It is scoped to one template in the path, exposes no candidate data,
        # and is the only route that returns answer-key information.
        "/api/v1/exam-templates/{exam_template_id}/questions",
        # Issue #72: authenticated HR template question update. It accepts a
        # partial question/option payload and returns the persisted question with
        # correctness flags to the authorized HR caller only. The scoped lookup
        # keeps a question owned by another template out of reach, and it exposes
        # no candidate data. FR-01's exam edit lock does not apply to templates.
        "/api/v1/exam-templates/{exam_template_id}/questions/{question_id}",
        # Exam template management: the reusable template record itself. Listing
        # and creation share the collection path; read, update, and delete share
        # the item path. All five routes are HR-only and operate on
        # ExamTemplate/ExamTemplateQuestion/ExamTemplateQuestionOption rows only.
        # They expose template name, description, timestamps, and a counted
        # question_count: no candidate identity, invitation token, attempt,
        # answer, score, or recording data. Deletion is physical and refused while
        # an Exam references the template, so it removes no candidate evidence and
        # no snapshot row; a Candidate Snapshot is invitation-owned and has no
        # foreign key back to a template (Issue #338).
        "/api/v1/exam-templates",
        "/api/v1/exam-templates/{template_id}",
        # Issue #196 follow-up: question-image upload and authorized retrieval.
        # Upload is authenticated HR authoring only and writes no database row:
        # it stores bytes under a service-generated opaque identifier and returns
        # that reference plus its retrieval path. Retrieval returns image bytes
        # to an authenticated HR identity and reads no assessment data. Neither
        # route exposes a storage path, an internal filename, a candidate,
        # attempt, question, answer, or score, and neither is reachable without a
        # valid HR session. The candidate route is listed separately below.
        "/api/v1/question-images",
        "/api/v1/question-images/{image_reference}",
        # Issue #196 follow-up: candidate question-image retrieval. It accepts
        # the invitation token only and returns the bytes of an image attached to
        # a snapshot question in that candidate's own attempt order. It exposes
        # no question text, option text, answer key, correctness flag, score, or
        # any invitation, candidate, exam, attempt, or question identifier, and
        # it reports every refusal identically so it cannot confirm another
        # candidate's content.
        "/api/v1/candidates/question-images/{image_reference}",
        # Issue #37: HR event summary contains only event types, server start
        # times, and durations; no recording bytes or candidate identity.
        "/api/v1/hr/attempts/{attempt_id}/event-summary",
        # Issue #185: one authenticated, exam-scoped export of approved event
        # metadata. The workbook excludes answers, answer keys, and recordings.
        "/api/v1/hr/exams/{exam_id}/events/export",
        # Attempt-scoped event export is HR-authenticated, constrained to the
        # requested exam and attempt, and returned with Cache-Control: no-store.
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/events/export",
        # Issue #171: authenticated exam-scoped attempt details. The response
        # includes only the explicit HR-safe metadata contract and excludes
        # question/option content, answers, keys, credentials, and storage refs.
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}",
        # Issue #177: authenticated metadata-only recording availability; it
        # returns no media bytes, storage references, or provider locations.
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings",
        # Issue #181: authorized HR playback for one source, after the same
        # attempt/exam ownership check and a finalized-file availability check.
        # The response contains media bytes only, with no path or storage ref.
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings/{source}/media",
        # Issue #162: the HR attempt decision route. It accepts a decision only
        # and returns the attempt id, the decision, the deciding HR user's id, and
        # the server instant. It exposes no candidate identity, question, option,
        # answer, key, score, recording, or event data, and it deletes and exports
        # nothing: the decision columns are overwritten in place with no history.
        "/api/v1/hr/attempts/{attempt_id}/decision",
        # Issue #46: authenticated, aggregate-only HR score statistics. It
        # exposes no candidate identity, answers, recordings, or retention controls.
        "/api/v1/hr/exams/{exam_id}/score-statistics",
        # AI-FR-04: authenticated reporting for exactly HR, HRAdmin, and
        # HRManagement. The response is a controlled message or aggregate
        # explanation; only Backend-computed category data reaches the Agent,
        # never candidate/attempt identifiers, PII, answers, or recording data.
        "/api/v1/assistant/chat",
        # Telegram account-linking routes are HR-authenticated or bot-secret
        # protected. They manage a short-lived pairing challenge and account
        # mapping only; they expose no candidate or assessment information.
        "/api/v1/telegram/challenge",
        "/api/v1/telegram/confirm",
        "/api/v1/telegram/diagnostic/challenge",
        "/api/v1/telegram/diagnostic/confirm",
        "/api/v1/telegram/link",
        "/api/v1/telegram/resolve",
        # Telegram assessment template listing and invitation creation are
        # bot-secret protected and resolve the linked HR account server-side.
        # The template response contains only id/name/count; invitation creation
        # returns the one-time candidate URL to the authorized HR bot and never
        # returns question content, options, answer keys, or scores.
        "/api/v1/telegram/assessment/templates",
        "/api/v1/telegram/assessment/invitations",
        # Telegram Agent extraction resolves linked HR, passes only that HR's
        # permitted template IDs/names to the Agent Service, and creates no exam.
        "/api/v1/telegram/assessment/agent",
        # The Telegram assistant proxy resolves an existing HR account and
        # delegates to the existing allowlisted assistant contract only.
        "/api/v1/assistant/telegram-chat",
        # Telegram template listing returns only HR-authorized template metadata.
        "/api/v1/assistant/telegram-templates",
        # Issue #250: authenticated Technical Team operational routes only.
        # They expose fixed health/diagnostic fields, not candidate or exam data.
        "/api/v1/technical/health",
        "/api/v1/technical/diagnostics",
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
    } | registered_route_paths()
    # "hr" is intentionally not a forbidden fragment: Issue #245 adds the HR
    # management routes above. Retention and purge surfaces remain banned.
    for forbidden in ("retention", "purge"):
        assert not any(forbidden in path.lower() for path in paths)

    # Issues #185 and #362 explicitly approve authenticated exam-scoped and
    # attempt-scoped HR event export endpoints. Fail closed if any other export
    # surface is registered.
    assert {path for path in paths if "export" in path.lower()} == {
        "/api/v1/hr/exams/{exam_id}/events/export",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/events/export",
    }
    # Recording routes are limited to candidate metadata/chunk/finalize and
    # authenticated HR metadata/playback endpoints. Playback is scoped to the
    # requested attempt and source; no provider locations are returned.
    assert {path for path in paths if "recording" in path.lower()} == {
        "/api/v1/candidates/recording-session",
        "/api/v1/candidates/recording-chunk",
        "/api/v1/candidates/recording-finalize",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings/{source}/media",
    }
    # Only the explicitly approved attempt routes are permitted: the exam attempt
    # listing, exam-scoped HR attempt details, the HR event summary, and the HR
    # decision. The details endpoint is authenticated and returns only the
    # explicit HR response contract; it does not expose question/option content,
    # answers, answer keys, raw credentials, or storage references.
    assert {path for path in paths if "attempts" in path.lower()} == {
        "/api/v1/exams/{exam_id}/attempts",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/events/export",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings",
        "/api/v1/hr/exams/{exam_id}/attempts/{attempt_id}/recordings/{source}/media",
        "/api/v1/hr/attempts/{attempt_id}/event-summary",
        "/api/v1/hr/attempts/{attempt_id}/decision",
    }


# --- 5. Logs, diagnostics, and error responses -----------------------------


def test_worker_logs_and_purge_errors_contain_no_sensitive_data(db_engine, caplog):
    storage = ControlledStorage(objects={"recording-1"}, failing={"recording-1"})
    seed_exam(
        Session(db_engine),
        exam_id=1,
        storage_ref="recording-1",
        question_text="Question text must never be logged",
    )
    worker = make_worker(db_engine, storage=storage)
    with caplog.at_level(logging.DEBUG):
        worker.poll_once()
    rendered = caplog.text
    for forbidden in (
        *PII,
        *SECRETS,
        "Question text must never be logged",
        "Secret answer option",
        "recording-1",
    ):
        assert forbidden not in rendered

    with Session(db_engine) as db:
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
    assert result.status is PurgeStatus.STORAGE_FAILED
    error_text = str(result).lower()
    for forbidden in (*PII, *SECRETS, "question text", "secret answer"):
        assert forbidden.lower() not in error_text


def test_failed_processing_diagnostics_never_persist_sensitive_values(db_engine):
    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        seed_processing_record(db, 1)
        db.commit()
        claim = rp.claim_exam(db, 1, now=NOW, lease_seconds=300)
        db.commit()
        for sensitive in (
            {"candidate_email": "sara.ahmadi@example.com"},
            {"candidate_name": "Sara Ahmadi"},
            {"answer": "Secret answer option"},
            {"recording_url": "s3://bucket/recording-1.mp4"},
            {"auth_token": "Bearer abcdef123456"},
            {"note": "eyJhbGciOiJIUzI1NiJ9.payload.signature"},
        ):
            with pytest.raises(rp.SensitiveDiagnosticError):
                rp.fail_processing(
                    db,
                    claim,
                    category=rp.FailureCategory.UNEXPECTED_ERROR,
                    diagnostics=sensitive,
                    now=NOW + DAY,
                )
            db.rollback()
        record = db.get(AssessmentRetentionProcessing, 1)
        assert record.failure_diagnostics is None


def test_failed_purge_does_not_expose_partial_deletion_through_api(db_engine):
    """A storage failure keeps metadata and candidate identity for retry."""
    storage = ControlledStorage(objects={"recording-1"}, failing={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
    assert result.status is PurgeStatus.STORAGE_FAILED
    assert result.retryable is True
    with Session(db_engine) as db:
        assert db.get(RecordingMetadata, 1) is not None
        assert db.get(Candidate, 1).email == "sara.ahmadi@example.com"
        # The consent stage runs before the recording-object stage, so a failed
        # object deletion does not restore already-removed consent data. The
        # identity and recording metadata needed for retry are preserved.
        assert db.scalar(select(CandidateConsent)) is None


# --- 6. Concurrent claims, stale recovery, and retries ---------------------


def test_concurrent_workers_cannot_claim_the_same_exam(db_engine):
    """Two independent worker sessions cannot both own one exam."""
    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        seed_processing_record(db, 1)
        db.commit()
    with Session(db_engine) as first, Session(db_engine) as second:
        claim_a = rp.claim_exam(first, 1, now=NOW, lease_seconds=300)
        first.commit()
        claim_b = rp.claim_exam(second, 1, now=NOW, lease_seconds=300)
        second.commit()
        assert claim_a is not None
        assert claim_b is None
        assert claim_a.owner_token != (claim_b.owner_token if claim_b else None)


def test_stale_owner_cannot_execute_stage_after_reclaim(db_engine):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        seed_processing_record(db, 1)
        db.commit()
        stale = rp.claim_exam(db, 1, now=NOW, lease_seconds=10)
        db.commit()
        fresh = rp.claim_exam(db, 1, now=NOW + DAY, lease_seconds=300)
        db.commit()
        assert stale is not None and fresh is not None
        with pytest.raises(rp.ClaimNotOwnedError):
            rp.execute_next_stage(
                db, stale, storage=storage, now=NOW + DAY, environ=PURGE_ENV
            )
        db.rollback()
    assert storage.calls == []
    with Session(db_engine) as db:
        assert db.scalar(select(CandidateAnswer)) is not None


def test_expired_claim_recovery_marks_record_failed_and_retryable(db_engine):
    seed_exam(Session(db_engine), exam_id=1)
    with Session(db_engine) as db:
        seed_processing_record(
            db,
            1,
            status=RetentionProcessingStatus.IN_PROGRESS,
            processing_started_at=NOW - DAY,
            lease_owner="worker-a",
            lease_expires_at=NOW - timedelta(seconds=1),
            heartbeat_at=NOW - DAY,
        )
        db.commit()
        assert rp.recover_expired_claims(db, now=NOW) == 1
        db.commit()
        record = db.get(AssessmentRetentionProcessing, 1)
        assert record.status is RetentionProcessingStatus.FAILED
        assert record.lease_owner is None
        assert rp.claim_exam(db, 1, now=NOW, lease_seconds=300) is not None
        db.commit()


# --- 7. Recording storage deletion and retry -------------------------------


def test_storage_deletion_uses_only_persisted_reference(db_engine):
    storage = ControlledStorage(objects={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        result = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
        assert result.status is PurgeStatus.PURGED
    assert storage.calls == ["recording-1"]
    assert storage.objects == set()
    assert isinstance(storage, ObjectStorage)


def test_storage_failure_is_retryable_without_credential_or_content_exposure(db_engine):
    storage = ControlledStorage(objects={"recording-1"}, failing={"recording-1"})
    seed_exam(Session(db_engine), exam_id=1, storage_ref="recording-1")
    with Session(db_engine) as db:
        first = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
        assert first.status is PurgeStatus.STORAGE_FAILED
        assert db.get(RecordingMetadata, 1) is not None

    storage.failing.clear()
    with Session(db_engine) as db:
        second = purge_exam_data(db, 1, storage=storage, now=NOW, environ=PURGE_ENV)
        db.commit()
        assert second.status is PurgeStatus.PURGED
        assert db.scalar(select(RecordingMetadata)) is None
    assert storage.calls == ["recording-1", "recording-1"]
    assert storage.objects == set()
    for forbidden in (*PII, *SECRETS):
        assert forbidden.lower() not in str(first).lower()
        assert forbidden.lower() not in str(second).lower()


def test_stage_selection_cannot_skip_storage_or_anonymization_prerequisites():
    assert resolve_stage_selection(None) == PURGE_STAGES
    # A single stage is valid for resume, but a caller cannot request a
    # non-contiguous run that skips a prerequisite stage.
    assert resolve_stage_selection(["recording_objects"]) == ("recording_objects",)
    with pytest.raises(ValueError):
        resolve_stage_selection(["candidate_answers", "attempt_events"])
    with pytest.raises(ValueError):
        resolve_stage_selection(["candidate_answers", "recording_metadata"])
    with pytest.raises(ValueError):
        resolve_stage_selection(["recording_objects", "candidate_anonymization"])


def test_retention_window_is_fixed_at_ninety_days():
    assert DEFAULT_RETENTION_DAYS == 90
    assert load_retention_days({}) == 90
