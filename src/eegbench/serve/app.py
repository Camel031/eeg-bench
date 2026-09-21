"""The routes: the page, and the API the page reads, for a request that has already been admitted.

Nothing here checks who sent a request or how it arrived; access.py and
transport.py do both before a request reaches `ServiceApp.handle`, and hand
over only the user it comes from and, for the page a one-time link opens, the
credential that page gives the browser.

Every limit this service holds people to comes from one place, the `ServeConfig`
it was built with: how many points a submission may expand to, what a spec may
ask of the machine, who may take an extra slot, who may act on another person's
job, and how long a finished job directory is kept. A service built without one
holds a local configuration, which is the same object with no limits in it, so
local mode and server mode are the same routes over different numbers.

The page is the dashboard template filled with a stub instead of records,
`{"format": "eegbench-service"}`, which tells the page to read /api/session
and /api/records; the page a one-time link opens carries the credential in
the stub as well. The records come from the same `build_payload` as
`eegbench dashboard`, over the results directory as it is when they are asked
for.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from eegbench import __version__
from eegbench.dashboard import build_payload, collect_records, render_dashboard
from eegbench.errors import EegBenchRefusal
from eegbench.logs import get_logger
from eegbench.registry import Registry
from eegbench.serve.catalog import catalog
from eegbench.serve.check import EXISTS, admit, check, expand
from eegbench.serve.config import ServeConfig
from eegbench.serve.jobrun import SPEC_FILE, SWEEP_FILE, now
from eegbench.serve.jobs import JobQueue
from eegbench.spec.schema import resolve_plain

log = get_logger("serve")

SERVICE_FORMAT = "eegbench-service"
PAGE_STUB = {"format": SERVICE_FORMAT, "version": 1}
SWEEP_MODES = {"grid": "product", "paired": "zip"}

RECORDS_NAMED = 5
"""How many records a refusal names when a whole submission is already in the results directory."""

NAME_LIMIT = 200
"""The longest run name a submission may carry, so one request cannot fill the service log with one line."""

RETENTION_SECONDS = 24 * 60 * 60.0
"""How often finished job directories are looked over, once the service has started."""

START_NOW_REFUSED = (
    "this service keeps its extra slots for named accounts, and yours is not one of them; this job stays in "
    "the queue, or an administrator can start it now"
)

# What the page starts from: a small synthetic run, so a first run needs no dataset on the machine.
EXAMPLE_SPEC: dict[str, Any] = {
    "run": {"name": "from the page"},
    "dataset": {
        "id": "synthetic", "n_subjects": 3, "n_sessions": 2, "n_trials": 6, "epochs_per_trial": 20,
        "n_channels": 8, "n_classes": 3, "effect_size": 0.25, "drift": 0.4, "label_level": "trial", "seed": 0,
    },
    "features": {"id": "de_stft"},
    "smoother": {"id": "kalman_local_level", "alpha": 0.05, "reset": "per_trial"},
    "baseline": {"id": "causal_running_mean"},
    "assembly": {"id": "contrast_lag", "band_contrasts": "adjacent_4", "lags_sec": [0, 15], "lag_mode": "difference"},
    "protocol": {"id": "within_subject_cross_session"},
    "task": {"id": "classification", "scored_unit": "epoch", "metric": "accuracy", "aggregation": "pooled"},
    "model": {"id": "random_forest", "n_estimators": 60},
    "seeds": {"model": [42, 43]},
    "execution": {"n_jobs": -1},
}


@dataclass(frozen=True)
class Request:
    """An admitted request: who sent it, what it asks for, and a credential for the page to hand over, if any."""

    method: str
    path: str
    user: str
    body: bytes = b""
    credential: str | None = None


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    content_type: str
    headers: Mapping[str, str] = field(default_factory=dict)


def json_response(status: int, value: Any) -> Response:
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return Response(status, body, "application/json; charset=utf-8")


def error_response(status: int, message: str, path: str) -> Response:
    """JSON under /api/, which the page reads; plain text anywhere else, which a person reads."""
    if path.startswith("/api/"):
        return json_response(status, {"error": message})
    return Response(status, message.encode("utf-8"), "text/plain; charset=utf-8")


class ServiceApp:
    """Answers admitted requests over one results directory."""

    def __init__(
        self,
        results_dir: Path,
        *,
        mode: str,
        paired_n: int = 2000,
        paired_seed: int = 0,
        registry: Registry | None = None,
        config: ServeConfig | None = None,
        jobs: JobQueue | None = None,
    ) -> None:
        self.results_dir = results_dir
        self.mode = mode
        self.paired_n = paired_n
        self.paired_seed = paired_seed
        self.registry = registry
        # A service built without a configuration is a local one: the same object with no limits in it,
        # so every route reads its limits from `self.config` whichever mode this service is in.
        self.config = config if config is not None else ServeConfig.local(results_dir)
        limits = self.config.limits
        self.jobs = jobs if jobs is not None else JobQueue(
            results_dir, slots=limits.slots, extra_slots=limits.extra_slots, directory=self.config.queue_dir,
        )
        self._swept_at: float | None = None
        self._routes: dict[tuple[str, str], Callable[[Request], Response]] = {
            ("GET", "/"): self._page,
            ("GET", "/api/session"): self._session,
            ("GET", "/api/records"): self._records,
            ("GET", "/api/catalog"): self._catalog,
            ("POST", "/api/check"): self._check,
            ("GET", "/api/jobs"): self._jobs,
            ("POST", "/api/jobs"): self._submit,
            ("POST", "/api/jobs/cancel"): self._cancel,
            ("POST", "/api/jobs/start-now"): self._start_now,
            ("POST", "/api/jobs/log"): self._log,
            ("POST", "/api/jobs/spec"): self._job_spec,
        }
        self._retire()

    def handle(self, request: Request) -> Response:
        route = self._routes.get((request.method, request.path))
        if route is None:
            return error_response(404, f"nothing is served at {request.method} {request.path}", request.path)
        try:
            self._retire()
            return route(request)
        except EegBenchRefusal as refusal:
            return error_response(422, f"refused: {refusal}", request.path)
        except Exception:
            log.exception("the service failed on %s %s", request.method, request.path)
            return error_response(
                500, "the service failed on this request; the traceback is in the service log", request.path
            )

    def _page(self, request: Request) -> Response:
        stub = PAGE_STUB if request.credential is None else {**PAGE_STUB, "credential": request.credential}
        return Response(200, render_dashboard(stub).encode("utf-8"), "text/html; charset=utf-8")

    def _session(self, request: Request) -> Response:
        """Who is asking, over what, and what this service lets them do, so the page offers nothing it ignores.

        Everything here is about this request's account: whether it
        administers the service, and so may cancel or start now anyone's job,
        and whether it may ask for an extra slot at all. The page shows the
        buttons these answers allow; the routes decide again, because a page is
        not believed.
        """
        return json_response(200, {
            "user": request.user,
            "mode": self.mode,
            "results_dir": str(self.results_dir),
            "eegbench": __version__,
            "queue": self.jobs.limits,
            "admin": self.config.is_admin(request.user),
            "may_start_now": self._may_start_now(request.user),
            "sweep_points": self.config.limits.sweep_points,
        })

    def _records(self, request: Request) -> Response:
        directory = self.results_dir
        if directory.is_dir():
            loaded, unreadable = collect_records([directory])
        elif directory.exists():
            raise EegBenchRefusal(f"{directory} is a file, so it holds no records")
        else:
            loaded, unreadable = [], []
        payload = build_payload(
            loaded, sources=[str(directory)], unreadable=unreadable,
            paired_n=self.paired_n, paired_seed=self.paired_seed, registry=self.registry,
        )
        return json_response(200, payload)

    def _catalog(self, request: Request) -> Response:
        """Everything the page may offer: the sections, their components and every field, with the example to start from.

        The example asks for every processor, which is what a person on their
        own machine wants and what a service with a cap will not run, so under a
        cap the start point is offered at the cap. It is a start point and not a
        submission: what is actually submitted is judged by the same rule as
        anything else.
        """
        return json_response(200, {**catalog(self.registry), "example": self._example()})

    def _example(self) -> dict[str, Any]:
        cap = self.config.limits.n_jobs
        if cap <= 0:
            return EXAMPLE_SPEC
        return {**EXAMPLE_SPEC, "execution": {**EXAMPLE_SPEC["execution"], "n_jobs": cap}}

    def _check(self, request: Request) -> Response:
        """What a submission would do, point by point, without running anything.

        `check` puts the spec through `check.admit`, the same gate a submission
        passes, so an answer here is an answer about what would really happen.
        The name is written into the spec here exactly as a submission of the
        same body would write it, because the run's name is part of what
        identifies a run: a check that resolved the unnamed spec would report
        one key and the submission would save another, and the point this
        check says is already saved would not be the point the submission
        would have to be held to.
        """
        payload = _json_body(request)
        spec, axes, mode = _submission(payload)
        admitted = self._admit(spec, axes, mode, refuse_over_limit=False)
        spec, axes, mode = admitted["spec"], admitted["axes"], admitted["mode"]
        spec = _named(spec, _job_name(payload, spec))
        answer = check(spec, axes, results_dir=self.results_dir, mode=mode,
                       limit=self.config.limits.sweep_points, registry=self.registry)
        return json_response(200, answer)

    def _jobs(self, request: Request) -> Response:
        return json_response(200, {"jobs": self.jobs.listing()})

    def _submit(self, request: Request) -> Response:
        """Queue a run, or a sweep when the page put values on an axis.

        A submission passes the same gate as a check, `check.admit`, before a
        job directory exists: a spec that extends a file on this machine, a
        spec that sets a field the service sets itself, or an expansion over
        the point limit is refused here. The page is where these are shown, not
        where they are decided; a request that never came from the page is
        judged by the same rule.
        """
        payload = _json_body(request)
        spec, axes, mode = _submission(payload)
        admitted = self._admit(spec, axes, mode, refuse_over_limit=True)
        spec, axes, mode = admitted["spec"], admitted["axes"], admitted["mode"]
        name = _job_name(payload, spec)
        spec = _named(spec, name)
        self._something_to_run(spec, axes, mode)
        start_now = bool(payload.get("start_now"))
        if start_now and not self._may_start_now(request.user):
            # Refused rather than queued without the request: a submission is not quietly turned into
            # a different one, and the person is told which of the two they can have.
            raise EegBenchRefusal(START_NOW_REFUSED)
        if axes:
            points = expand(spec, axes, mode)
            sweep = {"mode": SWEEP_MODES[mode], "axes": {axis["path"]: list(axis["values"]) for axis in axes}}
            job = self.jobs.submit(
                kind="sweep", name=name, user=request.user, spec=spec, sweep=sweep,
                start_now=start_now, points_total=len(points),
            )
        else:
            job = self.jobs.submit(kind="run", name=name, user=request.user, spec=spec, start_now=start_now)
        self._audit("submit", job, request.user)
        return json_response(202, {"job": job})

    def _cancel(self, request: Request) -> Response:
        job = self.jobs.cancel(str(_json_body(request).get("id", "")), request.user, admins=self.config.admins)
        if job is None:
            return error_response(404, "no run has that id", request.path)
        self._audit("cancel", job, request.user)
        return json_response(200, {"job": job})

    def _start_now(self, request: Request) -> Response:
        """A waiting job takes one of the extra slots and starts.

        Whether this account may ask for an extra slot at all has nothing to do
        with which job it named, so it is answered before the queue is asked
        about the job. Everything after that is the queue's: whose job it is,
        whether it is still waiting, and whether there is room.
        """
        job_id = str(_json_body(request).get("id", ""))
        if not self._may_start_now(request.user):
            raise EegBenchRefusal(START_NOW_REFUSED)
        job = self.jobs.start_now(job_id, request.user, admins=self.config.admins)
        if job is None:
            return error_response(404, "no run has that id", request.path)
        self._audit("start-now", job, request.user)
        return json_response(200, {"job": job})

    def _log(self, request: Request) -> Response:
        payload = _json_body(request)
        job_id = str(payload.get("id", ""))
        if self.jobs.get(job_id) is None:
            return error_response(404, "no run has that id", request.path)
        return json_response(200, {"id": job_id, "log": self.jobs.log_tail(job_id, _whole(payload.get("lines"), 200))})

    def _job_spec(self, request: Request) -> Response:
        """What one job was submitted with, so the page can offer it as a start point after a reload.

        The listing does not carry this and must not: the page asks for it
        every few seconds while the queue is open, and a spec on every job
        would make every poll heavy. This is read from the job directory, the
        same files the run itself reads, so it is what was submitted and not
        what a page session happens to remember.
        """
        job_id = str(_json_body(request).get("id", ""))
        job = self.jobs.get(job_id)
        if job is None:
            return error_response(404, "no run has that id", request.path)
        # get() answers None for anything that is not a job id, so the directory is built from a checked id.
        directory = self.jobs.directory / job_id
        kind = str(job.get("kind") or "run")
        return json_response(200, {
            "id": job_id,
            "kind": kind,
            "spec": _job_yaml(directory / SPEC_FILE),
            "sweep": _job_yaml(directory / SWEEP_FILE) if kind == "sweep" else None,
        })

    def _admit(
        self, spec: Mapping[str, Any], axes: list[dict[str, Any]], mode: str, *, refuse_over_limit: bool
    ) -> dict[str, Any]:
        """The one gate both spec routes pass, with this service's limits in it.

        `check.admit` judges the spec itself and how many points it expands to,
        against this service's point limit rather than a constant. What the
        spec asks of the machine is judged here, after it, so that a check and a
        submission of the same body are refused for the same reason in the same
        order.
        """
        admitted = admit(spec, axes, mode, limit=self.config.limits.sweep_points,
                         refuse_over_limit=refuse_over_limit, registry=self.registry)
        self._within_machine_limits(admitted["spec"])
        return admitted

    def _within_machine_limits(self, spec: Mapping[str, Any]) -> None:
        """What the run this spec asks for may take of the machine it shares with other people.

        The value judged is the one the run will really use, not the one the
        request happened to mention, and not the JSON type it happened to
        arrive as. The execution section is put through the same schema the
        pipeline resolves it with, so a field the spec leaves out is judged as
        its default (for `n_jobs` that default is every processor), and a
        number JSON spelled with a decimal point is judged as the whole number
        the spec layer will make of it. Judging the written value instead would
        leave `8.0` and `-1.0` unjudged and then run them as 8 and -1: a limit
        that a decimal point steps around is not a limit.

        What the spec layer would refuse is refused here too, rather than being
        let through for the run to refuse a moment later, so a check and a
        submission of the same body get the same answer from the service that
        will hold them to it. The spec is the admitted one, which may not use
        `extends` and whose axes may not name the execution section, so nothing
        can raise these values after this.

        A service that quietly lowered `execution.n_jobs` would run something
        other than the spec it was sent, and fingerprint and publish it as that
        spec, so a spec over the cap is refused and the person changes it. Under
        a cap, `n_jobs` of -1 is over it whatever the number: it asks for every
        processor on the machine.
        """
        written = spec.get("execution")
        given = written if isinstance(written, Mapping) else {}
        # SpecError is a refusal, so a section the pipeline would refuse is answered as a refusal here.
        will_use = resolve_plain("execution", written)
        cap = self.config.limits.n_jobs
        n_jobs, said = _effective(given, will_use, "n_jobs")
        if cap > 0:
            if n_jobs < 1:
                raise EegBenchRefusal(
                    f"{said} asks for every processor on this machine, and this service "
                    f"allows up to {cap}; name a number from 1 to {cap}"
                )
            if not self.config.allows_n_jobs(n_jobs):
                raise EegBenchRefusal(
                    f"{said} is more than this service allows; lower it to {cap} or less"
                )
        device, said = _effective(given, will_use, "device")
        if not self.config.allows_device(device):
            allowed = ", ".join(self.config.limits.devices)
            raise EegBenchRefusal(
                f"{said} is not one this service runs on; it runs on {allowed}"
            )

    def _something_to_run(self, spec: Mapping[str, Any], axes: list[dict[str, Any]], mode: str) -> None:
        """A submission every point of which the results directory already holds is refused, not queued.

        The design says a run the shared folder already has is reused rather
        than run again. A sweep does that by itself: it skips the points whose
        record is there and runs the rest. A single run does not, so a
        submission of a point the directory already holds used to be queued,
        run again, and saved beside the record it matched, while the check that
        came a moment before had said the record was already saved. The two
        cannot both be true, and the one worth keeping is the design's, so the
        service refuses a submission that would produce no record that is not
        already there and names the record it matched.

        Only a submission all of whose points exist is refused. A sweep with
        one new point among four is queued and runs the one, which is the
        reuse the design asks for and not a refusal. A point the pipeline
        refuses is not a point that exists, so a spec the page chose to send
        anyway still reaches the queue and is refused there, by the run, with
        the run's own reason.

        This costs one resolution of every point at submission, which is the
        work the check route already does, and a submission is rare beside the
        listing the page reads every few seconds.
        """
        answer = check(spec, axes, results_dir=self.results_dir, mode=mode,
                       limit=self.config.limits.sweep_points, registry=self.registry)
        points = answer["points"]
        if not points or any(point["status"] != EXISTS for point in points):
            return
        # A refusal is read by a person, so a sweep of two hundred points names the first few and counts the rest.
        named = [str(point["record"]) for point in points[:RECORDS_NAMED]]
        rest = len(points) - len(named)
        records = ", ".join(named) + (f", and {rest} more" if rest else "")
        one = len(points) == 1
        raise EegBenchRefusal(
            f"this service does not run again what the results directory already holds, and "
            f"{'this run is' if one else f'all {len(points)} of these points are'} already there "
            f"({records}); to ask a different question change the spec, including the run's name, "
            f"which is part of what identifies a run, and to run it again on purpose ask an "
            f"administrator to run it from the command line"
        )

    def _may_start_now(self, user: str) -> bool:
        """Whether this account may ask for an extra slot: named for it, or an administrator of the service."""
        return self.config.may_start_now(user) or self.config.is_admin(user)

    def _retire(self) -> None:
        """Remove finished job directories older than the retention, when the service starts and once a day after.

        There is no timer thread. The service runs no thread of its own that
        outlives a request, and a daily sweep is not worth the first one: it
        happens on the first request after a day has passed, which on a service
        nobody is using is exactly as often as it needs to.
        """
        if self.config.limits.job_days <= 0:
            return
        moment = time.monotonic()
        if self._swept_at is not None and moment - self._swept_at < RETENTION_SECONDS:
            return
        self._swept_at = moment
        removed = self.jobs.remove_old(self.config.limits.job_days)
        if removed:
            log.info(
                "retention removed %d job %s older than %d days: %s", len(removed),
                "directory" if len(removed) == 1 else "directories", self.config.limits.job_days,
                ", ".join(removed),
            )

    def _audit(self, action: str, job: Mapping[str, Any], user: str) -> None:
        """One line in the service log per submit, cancel and start-now, with the account and the full time.

        This is the record of who asked this service to do what, so it says the
        account rather than the job's owner: an administrator cancelling
        somebody else's job is exactly the line worth having.
        """
        log.info(
            "audit %s account=%s job=%s kind=%s at=%s",
            action, user or "-", job.get("id"), job.get("kind") or "run", now(),
        )


def _job_name(payload: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """The name a submission gives its run: one line of ordinary text, or a refusal.

    The name comes from a request and goes into the service log, into job.json
    and onto the page, so it is held to being one line. A newline in it would
    otherwise open a second line in a log that is one line per entry, and the
    shape of an audit line is not a secret: a name could be written to read as
    somebody else's cancel. The log line is written so that no name can shape
    it either (`jobs._loggable`); this is the other half, so that what is
    stored and shown is one line as well.
    """
    name = str(payload.get("name") or _run_section(spec).get("name") or "run").strip() or "run"
    if any(character < " " or character == "\x7f" for character in name):
        raise EegBenchRefusal(
            "a run's name is one line of plain text, and this one holds a control character; "
            "a name with a line break in it would write a second line into the service log"
        )
    if len(name) > NAME_LIMIT:
        raise EegBenchRefusal(
            f"a run's name is at most {NAME_LIMIT} characters, and this one is {len(name)}"
        )
    return name


def _named(spec: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The spec with the run's name written into it, which is what a check and a submission both judge."""
    return {**spec, "run": {**_run_section(spec), "name": name}}


def _run_section(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """The spec's run section, refused in the schema's own words when it is not a mapping.

    Both the name and the naming read this section before anything resolves the
    spec, so a `run` written as a string would otherwise reach them as a bare
    Python error and be answered with a 500 rather than with a refusal.
    """
    run = spec.get("run")
    if run is None:
        return {}
    if not isinstance(run, Mapping):
        raise EegBenchRefusal(f"section 'run' must be a mapping, got {type(run).__name__}")
    return run


def _effective(given: Mapping[str, Any], will_use: Mapping[str, Any], field: str) -> tuple[Any, str]:
    """The value a run will use for one execution field, and how a refusal names it.

    Three things can stand between what a request wrote and what the machine
    will carry, and a refusal says which one it is holding the spec to. A field
    the spec leaves out is not a field without a value: the schema fills it in,
    and that filled-in value is what runs. A field written in another JSON type
    the schema accepts, such as the whole number 8 spelled `8.0`, is judged as
    the value the schema makes of it, and the refusal names both, so nobody has
    to guess why a number they did not write is being quoted back. Anything
    else is named as it was written.

    The section is resolved once by the caller rather than per field, because
    the schema refuses an undeclared key or an impossible value for the section
    as a whole, and that refusal should arrive once.
    """
    value = will_use[field]
    if field not in given:
        return value, f"execution.{field}, which this spec leaves to the default of {value!r},"
    wrote = given[field]
    if type(wrote) is type(value):
        return value, f"execution.{field} of {wrote!r}"
    return value, f"execution.{field} of {wrote!r}, which this service holds to the {type(value).__name__} {value!r},"


def _json_body(request: Request) -> dict[str, Any]:
    try:
        value = json.loads(request.body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EegBenchRefusal(f"the request body is not JSON: {error}") from None
    if not isinstance(value, dict):
        raise EegBenchRefusal("the request body must be a JSON object")
    return value


def _submission(payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """The three things a submission or a check carries: the spec, the axes and how the axes are combined."""
    spec = payload.get("spec")
    if not isinstance(spec, Mapping) or not spec:
        raise EegBenchRefusal("a run needs a spec object")
    given = payload.get("axes") or []
    if not isinstance(given, (list, tuple)):
        raise EegBenchRefusal("axes must be a list of {path, values}")
    axes = []
    for axis in given:
        if not isinstance(axis, Mapping) or not str(axis.get("path", "")).strip():
            raise EegBenchRefusal("every axis needs a path")
        values = axis.get("values")
        if not isinstance(values, (list, tuple)) or not values:
            raise EegBenchRefusal(f"axis {axis.get('path')} needs at least one value")
        axes.append({"path": str(axis["path"]), "values": list(values)})
    mode = str(payload.get("mode") or "grid")
    if mode not in SWEEP_MODES:
        raise EegBenchRefusal(f"the axes are combined as {' or '.join(SWEEP_MODES)}, not {mode!r}")
    return dict(spec), axes, mode


def _job_yaml(path: Path) -> dict[str, Any] | None:
    """One file of a job directory as a mapping, or None when the job has no such file.

    A sweep submitted without a base spec has no spec.yaml, so None is an
    answer and not a defect. Anything that is there but cannot be sent to the
    page is a refusal with the file named, never a traceback: the page asked
    for a start point and has to be told why it is not getting one.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise EegBenchRefusal(f"{path.name} of this job could not be read: {error}") from None
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise EegBenchRefusal(f"{path.name} of this job is not readable as YAML: {error}") from None
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise EegBenchRefusal(f"{path.name} of this job holds a {type(value).__name__}, not a mapping")
    plain = {str(key): item for key, item in value.items()}
    try:
        json.dumps(plain, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise EegBenchRefusal(f"{path.name} of this job holds a value the page cannot be sent: {error}") from None
    return plain


def _whole(value: Any, fallback: int) -> int:
    """A count of lines from a request body, or the fallback for anything that is not one.

    OverflowError belongs with the other two: a JSON number too large for an
    integer, such as `1e400`, is a body the route does not expect and not a
    defect in the service, so it is answered with the default rather than with
    a 500 and a traceback in the service log.
    """
    try:
        return max(1, int(value))
    except (TypeError, ValueError, OverflowError):
        return fallback
