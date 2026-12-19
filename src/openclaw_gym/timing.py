"""Join native runtime clocks without copying tool arguments or results."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

from harbor.models.trajectories import Trajectory
from harbor.utils.path_safety import validate_output_path
from pydantic import AwareDatetime, Field, NonNegativeInt

from openclaw_gym._records import Record
from openclaw_gym.accounting import Turn
from openclaw_gym.manifest import REFERENCE_EXPORTER, Digest

type Scope = tuple[str, str, str]  # trace, session, run
type Key = tuple[Scope, str, str]  # scope, tool call ID, name
type Process = tuple[Scope, str]
type TranscriptError = tuple[int, str, str, str, str]
type ExportStatus = Literal["complete", "partial", "unavailable"]


class _Result(NamedTuple):
    at: datetime | None = None
    success: bool | None = None
    status: str | None = None
    handle: str | None = None
    code: int | None = None
    signal: str | None = None


class Tool(Record):
    scope: Scope
    call_id: str
    name: str
    started_at: AwareDatetime
    returned_at: AwareDatetime | None
    success: bool | None = None
    background: bool = False
    final_poll_id: str | None = None
    settled_at: AwareDatetime | None = None
    exit_code: int | None = None
    exit_signal: str | None = None

    def milliseconds(self, end: datetime | None) -> float | None:
        return None if end is None else (end - self.started_at).total_seconds() * 1000


class Rejection(Record):
    index: NonNegativeInt
    response_id: str
    call_id: str
    name: str

    def matches(self, turn: Turn) -> bool:
        response = turn.response or {}
        match response.get("output"):
            case [
                {
                    "type": "function_call",
                    "name": name,
                    "call_id": str(call),
                    "id": str(item),
                }
            ]:
                return (
                    response.get("id") == self.response_id
                    and name == self.name
                    and f"{call}|{item}" == self.call_id
                )
        return False


class Evidence(Record):
    digest: Digest
    malformed: NonNegativeInt
    duplicates: NonNegativeInt
    unmatched_results: NonNegativeInt
    response_ids: tuple[str | None, ...]
    tools: tuple[Tool, ...]
    rejections: tuple[Rejection, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    def summary(self, turns: Sequence[Turn]) -> dict[str, Any]:
        ids = [(turn.response or {}).get("id") for turn in turns]
        unique = bool(ids) and all(_text(i) for i in ids) and len(set(ids)) == len(ids)
        joined = list(self.response_ids)
        for rejection in self.rejections:
            if rejection.index >= len(turns) or not rejection.matches(
                turns[rejection.index]
            ):
                break
            joined.insert(rejection.index, rejection.response_id)
        return {
            "events_digest": self.digest,
            "malformed_events": self.malformed,
            "duplicate_tools": self.duplicates,
            "unmatched_results": self.unmatched_results,
            "assistant_messages": len(self.response_ids),
            "response_ids_match": unique and tuple(ids) == self.response_ids,
            "snapshot_rejections": len(self.rejections),
            "decision_ids_match": unique
            and ids == joined
            and len(ids) == len(self.response_ids) + len(self.rejections),
            "calls": len(self.tools),
            "failed_tools": sum(t.success is False for t in self.tools),
            "missing_results": sum(t.returned_at is None for t in self.tools),
            "background": sum(t.background for t in self.tools),
            "pending_processes": sum(
                t.background and t.settled_at is None for t in self.tools
            ),
            "failed_processes": sum(
                t.background
                and t.settled_at is not None
                and (t.exit_code not in (None, 0) or t.exit_signal is not None)
                for t in self.tools
            ),
        }


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _field(obj: dict[str, Any], name: str) -> str:
    value = _text(obj[name])
    if value is None:
        raise ValueError("missing event identity")
    return value


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("expected event object")
    return value


def _scope(event: dict[str, Any]) -> Scope:
    return _field(event, "traceId"), _field(event, "sessionId"), _field(event, "runId")


def family_events(
    logs: Path | None, metadata: dict[str, Any] | None
) -> tuple[ExportStatus, Evidence | None]:
    """Check the ATIF receipt and use its retained root bundle for the normal timing join."""
    if logs is None or not metadata:
        return "unavailable", None

    def checked(path: Path) -> Path:
        validate_output_path(path, logs)
        if not path.is_file():
            raise ValueError("missing export file")
        return path

    try:
        run = metadata["runtime"]["family"]
        receipt = json.loads(checked(logs / "atif/receipt.json").read_bytes())
        raw = checked(logs / "atif/trajectory.json").read_bytes()
        trajectory = Trajectory.model_validate_json(raw)
        root = receipt["root"]
        session = _field(run, "session")
        if (
            run["commit"] != REFERENCE_EXPORTER.commit
            or run["version"] != REFERENCE_EXPORTER.version
            or receipt["schema"] != "openclaw-atif-receipt-v1"
            or root["sessionKey"] != session
            or _field(root, "sessionId") != trajectory.session_id
            or _field(root, "trajectoryId") != trajectory.trajectory_id
            or receipt["output"]["trajectorySha256"] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("mismatched family export")
        if receipt["status"] == "partial" and run["exitCode"] == 2:
            return "partial", None
        if receipt["status"] != "complete" or run["exitCode"] != 0:
            raise ValueError("unsuccessful export")
        # A capture can contain multiple attempts. Only the exporter's graph
        # identifies the selected generation. Never pick a session by glob order.
        (graph_file,) = (logs / "atif-source").glob(".openclaw-atif-*/graph.json")
        graph = json.loads(checked(graph_file).read_bytes())
        if (
            graph["schema"] != "openclaw-atif-bundle-graph-v1"
            or graph["rootKey"] != session
        ):
            raise ValueError("wrong capture root")
        (node,) = (n for n in graph["nodes"] if n["sessionKey"] == session)
        (source,) = (n for n in receipt["nodes"] if n["sessionKey"] == session)
        relative = Path(node["bundleDir"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or source["sessionId"] != trajectory.session_id
        ):
            raise ValueError("invalid bundle reference")
        events = read_events(checked(graph_file.parent / relative / "events.jsonl"))
        if events.digest != "sha256:" + source["sourceHashes"]["events.jsonl"]:
            raise ValueError("mismatched root event stream")
        return "complete", events
    except (KeyError, ValueError, OSError, RuntimeError, TypeError):
        # A missing or damaged export affects evidence, never the grader result.
        return "unavailable", None


def _rejections(
    snapshot: dict[str, Any],
    responses: list[str | None],
    errors: list[TranscriptError],
    sessions: set[tuple[str | None, str | None]],
    tools: list[Tool],
) -> tuple[Rejection, ...]:
    """Join a missing assistant only when the snapshot and both tool results agree."""
    if not errors:
        return ()
    try:
        scope = _scope(snapshot)
        messages = _object(snapshot["data"])["messagesSnapshot"]
        if not isinstance(messages, list) or sessions - {scope[:2]}:
            return ()
        failed = {
            (t.call_id, t.name)
            for t in tools
            if t.scope == scope and t.success is False
        }
        found = []
        seen = 0
        previous = -1
        for i, message in enumerate(messages):
            # The exporter may replace the rest of the snapshot with placeholders.
            if message == "[Truncated]":
                break
            if _object(message)["role"] != "assistant":
                continue
            identity = _field(message, "responseId")
            if seen < len(responses) and responses[seen] == identity:
                seen += 1
                continue
            (block,) = message["content"]
            call, name = _field(block, "id"), _field(block, "name")
            result = _object(messages[i + 1])
            error = (seen, scope[0], scope[1], call, name)
            if (
                identity in responses
                or block["type"] != "toolCall"
                or (call, name) not in failed
                or result["role"] != "toolResult"
                or result["isError"] is not True
                or result["toolCallId"] != call
                or result["toolName"] != name
                or errors.count(error) != 1
                or errors.index(error) <= previous
            ):
                return ()
            previous = errors.index(error)
            failed.remove((call, name))
            found.append(
                Rejection(
                    index=seen + len(found),
                    response_id=identity,
                    call_id=call,
                    name=name,
                )
            )
        return tuple(found)
    except (IndexError, KeyError, TypeError, ValueError):
        return ()


def read_events(path: Path) -> Evidence:
    """Read one exported session. Events can arrive out of order."""
    digest = hashlib.sha256()
    malformed = duplicates = 0
    responses: list[str | None] = []
    errors: list[TranscriptError] = []
    sessions = set()
    snapshot = None
    completions = 0
    calls: dict[Key, tuple[datetime, str | None]] = {}
    results: dict[Key, _Result] = {}
    ambiguous: set[Key] = set()
    with path.open("rb") as file:
        for raw in file:
            digest.update(raw)
            try:
                event = _object(json.loads(raw))
                kind, source = event["type"], event["source"]
                if kind == "assistant.message" and source == "transcript":
                    message = _object(_object(event["data"])["message"])
                    responses.append(_text(message.get("responseId")))
                    sessions.add(
                        (_text(event.get("traceId")), _text(event.get("sessionId")))
                    )
                elif kind == "tool.result" and source == "transcript":
                    message = _object(event["data"]).get("message")
                    if isinstance(message, dict) and message.get("isError") is True:
                        errors.append(
                            (
                                len(responses),
                                _field(event, "traceId"),
                                _field(event, "sessionId"),
                                _field(message, "toolCallId"),
                                _field(message, "toolName"),
                            )
                        )
                elif kind == "model.completed" and source == "runtime":
                    completions += 1
                    snapshot = event
                if source != "runtime" or kind not in ("tool.call", "tool.result"):
                    continue
                data = _object(event["data"])
                scope = _scope(event)
                key = (scope, _field(data, "toolCallId"), _field(data, "name"))
                at = datetime.fromisoformat(_field(event, "ts"))
                if at.tzinfo is None:
                    raise ValueError("timestamp without a timezone")
                if key in (calls if kind == "tool.call" else results):
                    duplicates += 1
                    ambiguous.add(key)
                    continue
                if kind == "tool.call":
                    args = _object(data.get("args", {}))
                    poll = (
                        _text(args.get("sessionId"))
                        if key[2] == "process" and args.get("action") == "poll"
                        else None
                    )
                    calls[key] = at, poll
                else:
                    success = data.get("success")
                    details = _object(
                        _object(data.get("result", {})).get("details", {})
                    )
                    code = details.get("exitCode")
                    results[key] = _Result(
                        at,
                        success if isinstance(success, bool) else None,
                        _text(details.get("status")),
                        _text(details.get("sessionId")),
                        code if type(code) is int else None,
                        _text(details.get("exitSignal")),
                    )
            except (ValueError, KeyError, TypeError):
                malformed += 1

    tools: list[Tool] = []
    launches: dict[int, Process] = {}
    polls: dict[Process, list[Tool]] = defaultdict(list)
    for key, (start, poll) in calls.items():
        scope, call_id, name = key
        result = results.pop(key, _Result())
        if result.at is not None and result.at < start:
            malformed += 1
            result = _Result()
        end, success, status, handle, code, signal = result
        background = name == "exec" and status == "running"
        tool = Tool(
            scope=scope,
            call_id=call_id,
            name=name,
            started_at=start,
            returned_at=end,
            success=success,
            background=background,
            settled_at=None if background else end,
            exit_code=None if background else code,
            exit_signal=None if background else signal,
        )
        if background and handle:
            launches[len(tools)] = (scope, handle)
        if (
            poll
            and key not in ambiguous
            and poll == handle
            and status in {"completed", "failed"}
            and (code is not None or signal)
        ):
            polls[(scope, poll)].append(tool)
        tools.append(tool)

    counts = Counter(launches.values())
    for index, process in launches.items():
        job = tools[index]
        if (
            counts[process] != 1
            or job.returned_at is None
            or (job.scope, job.call_id, job.name) in ambiguous
        ):
            continue
        # The earliest poll bounds completion only if the exit evidence agrees.
        matches = [p for p in polls[process] if p.started_at >= job.returned_at]
        if len({(p.exit_code, p.exit_signal) for p in matches}) == 1:
            final = min(matches, key=lambda p: p.returned_at or p.started_at)
            tools[index] = job.model_copy(
                update={
                    "settled_at": final.returned_at,
                    "final_poll_id": final.call_id,
                    "exit_code": final.exit_code,
                    "exit_signal": final.exit_signal,
                }
            )

    return Evidence(
        digest="sha256:" + digest.hexdigest(),
        malformed=malformed,
        duplicates=duplicates,
        unmatched_results=len(results),
        response_ids=tuple(responses),
        tools=tuple(tools),
        rejections=_rejections(snapshot, responses, errors, sessions, tools)
        if snapshot and completions == 1 and not (malformed or duplicates or results)
        else (),
    )
