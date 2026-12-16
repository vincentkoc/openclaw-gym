import hashlib
import json

import pytest

from openclaw_gym.accounting import Turn
from openclaw_gym.timing import read_events


def event(at, call, name, *, args=None, details=None, run="r", success=True):
    data = {"name": name, "toolCallId": call}
    if details is None:
        data["args"] = args or {}
    else:
        data.update(success=success, result={"details": details})
    return {
        "source": "runtime",
        "type": "tool.call" if details is None else "tool.result",
        "ts": f"2025-01-01T00:00:{at:02d}Z",
        "traceId": "trace",
        "sessionId": "session",
        "runId": run,
        "data": data,
    }


def read(tmp_path, *events):
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in events))
    return read_events(path)


def launch():
    return [
        event(1, "launch", "exec", args={"background": True}),
        event(2, "launch", "exec", details={"status": "running", "sessionId": "a:b"}),
    ]


def poll(handle="a:b", action="poll", run="r", status="completed", code=0):
    return [
        event(
            4, "poll", "process", run=run, args={"action": action, "sessionId": handle}
        ),
        event(
            6,
            "poll",
            "process",
            run=run,
            details={"status": status, "sessionId": "a:b", "exitCode": code},
        ),
    ]


def test_background_clock_and_nested_overlap_survive_out_of_order_events(tmp_path):
    start, finish = launch()
    check, result = poll(status="failed", code=7)
    evidence = read(
        tmp_path,
        event(0, "outer", "exec"),
        finish,
        start,
        check,
        result,
        event(8, "outer", "exec", details={}),
        dict(start, source="transcript"),
    )
    outer, job, process = evidence.tools
    assert outer.milliseconds(outer.returned_at) == 8000
    assert job.background and job.success
    assert job.milliseconds(job.returned_at) == 1000
    assert job.milliseconds(job.settled_at) == 5000
    assert process.milliseconds(process.returned_at) == 2000
    assert job.final_poll_id == process.call_id and job.exit_code == 7
    summary = evidence.summary([])
    assert summary["pending_processes"] == summary["failed_tools"] == 0
    assert summary["failed_processes"] == 1


@pytest.mark.parametrize(
    "duplicate",
    [
        event(3, "launch", "exec"),
        event(3, "launch", "exec", details={"status": "running", "sessionId": "x"}),
        event(5, "poll", "process", args={"action": "list"}),
        poll(status="failed", code=7)[1],
    ],
)
def test_duplicate_tool_identity_cannot_establish_background_exit(tmp_path, duplicate):
    evidence = read(tmp_path, *launch(), *poll(), duplicate)
    job = evidence.tools[0]
    assert evidence.duplicates == 1
    assert job.milliseconds(job.returned_at) == 1000
    assert job.settled_at is job.final_poll_id is job.exit_code is None
    assert evidence.summary([])["pending_processes"] == 1


@pytest.mark.parametrize("code", [0, 7])
def test_terminal_polls_must_agree_before_using_the_earliest_bound(tmp_path, code):
    later = [
        event(7, "later", "process", args={"action": "poll", "sessionId": "a:b"}),
        event(
            8,
            "later",
            "process",
            details={
                "status": "failed" if code else "completed",
                "sessionId": "a:b",
                "exitCode": code,
            },
        ),
    ]
    evidence = read(tmp_path, *launch(), *later, *poll())
    job = evidence.tools[0]
    if code:
        assert job.final_poll_id is job.settled_at is job.exit_code is None
    else:
        assert job.final_poll_id == "poll" and job.exit_code == 0
        assert job.milliseconds(job.settled_at) == 5000
    assert evidence.summary([])["failed_processes"] == 0


def test_background_signal_is_a_process_failure_even_if_the_poll_succeeded(tmp_path):
    call, result = poll(status="failed", code=None)
    result["data"]["result"]["details"]["exitSignal"] = "SIGTERM"
    evidence = read(tmp_path, *launch(), call, result)
    summary = evidence.summary([])
    assert summary["failed_tools"] == summary["pending_processes"] == 0
    assert summary["failed_processes"] == 1


def test_running_result_is_not_an_exit_receipt(tmp_path):
    call, result = launch()
    result["data"]["result"]["details"].update(exitCode=1, exitSignal="SIGTERM")
    evidence = read(tmp_path, call, result)
    job = evidence.tools[0]
    assert job.exit_code is job.exit_signal is job.settled_at is None
    assert evidence.summary([])["pending_processes"] == 1
    assert evidence.summary([])["failed_processes"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"handle": "a"},
        {"run": "other"},
        {"action": "list"},
        {"status": "running"},
        {"code": None, "status": "failed"},
        {"code": False},
    ],
)
def test_ambiguous_or_unfinished_process_has_no_completion_clock(tmp_path, change):
    evidence = read(tmp_path, *launch(), *poll(**change))
    assert evidence.summary([])["pending_processes"] == 1
    assert evidence.tools[0].settled_at is None
    assert evidence.tools[0].exit_code is None


def test_missing_or_malformed_events_are_counted(tmp_path):
    call, result = launch()
    evidence = read(
        tmp_path,
        call,
        call,
        dict(result, sessionId="other"),
        dict(result, ts="bad"),
        None,
    )
    assert evidence.malformed == 2 and evidence.duplicates == 1
    assert evidence.summary([])["missing_results"] == 1
    assert evidence.unmatched_results == 1


def test_response_coverage_is_ordered_and_private(tmp_path):
    def message(id):
        return {
            "type": "assistant.message",
            "source": "transcript",
            "data": {"message": {"responseId": id, "text": "private" * 200_000}},
        }

    evidence = read(tmp_path, message("a"), message("b"))
    turns = [
        Turn(request={}, requested_ms=i, response={"id": name})
        for i, name in enumerate(("a", "b"))
    ]
    assert evidence.summary(turns)["response_ids_match"]
    assert not evidence.summary(turns[::-1])["response_ids_match"]
    assert "private" not in evidence.model_dump_json()
    assert (
        evidence.digest
        == "sha256:"
        + hashlib.sha256((tmp_path / "events.jsonl").read_bytes()).hexdigest()
    )


def test_failed_read_is_distinct_from_a_missing_result(tmp_path):
    evidence = read(
        tmp_path,
        event(1, "input", "read"),
        event(2, "input", "read", details={"status": "error"}, success=False),
        event(3, "pending", "read"),
    )
    summary = evidence.summary([])
    assert summary["calls"] == 2
    assert summary["failed_tools"] == summary["missing_results"] == 1
