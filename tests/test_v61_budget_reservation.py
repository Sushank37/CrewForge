"""Exercise real SQLite contention and conservative reservation outcomes."""

import sqlite3
import time
from contextlib import closing

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetExceededError, BudgetManager, UnifiedBudgetAuthority
from crewforge.storage.database import Database


@pytest.fixture
async def ledgers(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, allow_paid_runs=True, db_path=tmp_path / "trace.sqlite",
        budget_authority_path=tmp_path / "authority.sqlite",
        max_cost_per_run_usd=.05, max_cumulative_cost_usd=1.0,
    )
    authority = UnifiedBudgetAuthority(settings=settings, migrate_default_dbs=False)
    db = Database(settings.db_path)
    await db.initialize()
    await db.create_run("run", "network", "test", settings.to_run_config())
    pricing = {"gpt-6-luna": settings.get_model_pricing("gpt-6-luna")}
    try:
        yield authority, db, BudgetManager(
            db, settings, pricing_overrides=pricing,
            authority=authority,
        )
    finally:
        await db.close()


async def reserve(manager, deadline):
    return await manager.reserve_call(
        run_id="run", provider="openai", model="gpt-6-luna", is_paid_provider=True,
        prompt_text="Offline reservation only.", max_output_tokens=8192,
        run_deadline_monotonic=deadline,
    )


def counts(path, table):
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute(f"SELECT status, count(*) FROM {table} GROUP BY status"))


@pytest.mark.parametrize("phase", ["canonical", "trace"])
async def test_reservations_fail_closed_under_real_sqlite_write_contention(ledgers, phase):
    authority, db, budget = ledgers
    with closing(sqlite3.connect(authority.authority_path if phase == "canonical"
                                 else db.db_path)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        start = time.monotonic()
        with pytest.raises(BudgetExceededError, match=f"{phase} I/O failed or timed out"):
            await reserve(budget, start + .12)
        assert time.monotonic() - start < .75
        blocker.rollback()
    assert counts(db.db_path, "budget_reservations") == {}
    expected = {"reserved": 1} if phase == "trace" else {}
    assert counts(authority.authority_path, "canonical_budget_ledger") == expected


async def test_timed_reservation_preserves_unknowns_and_records_phases(ledgers):
    authority, db, budget = ledgers
    r = await reserve(budget, time.monotonic() + 2)
    assert {
        "canonical_mutex", "canonical_connect", "canonical_begin", "canonical_check_and_insert",
        "canonical_commit", "trace_mutex", "trace_connect", "trace_begin", "trace_commit",
    } <= r.timing_ms.keys()
    await authority.reconcile(
        reservation_id=r.reservation_id, status="unknown", actual_cost_usd=None,
    )
    with pytest.raises(BudgetExceededError):
        await reserve(budget, time.monotonic() - 1)
    assert counts(authority.authority_path, "canonical_budget_ledger") == {"unknown": 1}
    assert counts(db.db_path, "budget_reservations") == {"reserved": 1}
