# Running eegbench serve for a group: server mode on Linux

For an administrator who has not seen this project before. It covers one thing: running `eegbench serve` as a
service on a Linux machine so that several people share one results directory and one queue, each known by the
account they log in with.

Everything below was read out of the code it describes, in `src/eegbench/serve/` and `src/eegbench/cli.py`, and the
sections that could be run on the machine this was written on were run. Section 9 says plainly what was never run
anywhere, because the machine this was written on is Windows and has no Unix sockets at all. Treat sections 2, 4
and 5 as a design you check on your own server with the list in section 8, not as something already observed.

## 1. What server mode is, and what it is not

It is not a web server. Server mode opens no network address of any kind: there is no port to firewall, no TLS to
configure and no address to reach from another machine. Local mode binds a port on `127.0.0.1` and prints a
one-time link; server mode binds nothing. `ServerService` in `transport.py` takes the socket that
`channel.listen` opened and serves HTTP over it, and that is the only door the service has.

The door is a Unix socket file, for example `/run/eegbench/eegbench.sock`. Connecting to a Unix socket needs write
permission on the socket file, so the mode of that file and of the directory above it is the whole guest list.
There is no other check you can add and none you can remove.

Identity comes from the kernel, not from the browser. `channel.peer_user` asks the socket for the peer's
credentials (`SO_PEERCRED` on Linux) and turns the user id into an account name with `pwd.getpwuid`. A connection
whose account cannot be named is closed without an answer, because, as `channel.py` puts it, an unidentified peer
is not a user. So server mode has no password, no one-time link and no session credential: `access.admit_server`
has no credential step at all, and every admitted request is that account's own.

A person reaches it over SSH with a local forward to the socket, and opens `http://localhost:PORT` in their own
browser. The browser is still a browser, so three checks stay. The `Host` header must name `localhost` or
`127.0.0.1`; the port is not checked against anything, because the forwarded port is the person's own choice. A
request that changes something must in addition carry an `Origin` of `http://` plus the same name, and a
`Content-Type` whose media type is `application/json`, or it is refused with 415 and

```
a request that changes something must be sent as application/json, which is what this service's own page sends
```

The content type is the second lock, and server mode has it because the `Origin` alone is a weak statement here.
The forwarded port is the person's own choice, so the `Origin` can only be read as far as "localhost or 127.0.0.1
on some port", and every other page open on any localhost port of that browser answers that description. A form,
an image or a beacon can be sent across origins without the browser asking first, but only as one of three
content types, and `application/json` is not one of them, so a cross-origin request that sets it is preflighted
and this service answers no preflight. Local mode does not need this, because its second lock is the session
credential. Nobody has to do anything about it: the page sends the header on every request it makes, and a `GET`
is not touched.

Everyone the socket admits shares one results directory and one queue. Reading any job's spec and log is open to
all of them. Cancelling a job or giving it an extra slot is your own job only, unless your account is in the
`admins` list in `serve.yaml`.

Server mode needs Linux. On any system without `socket.AF_UNIX` the start is refused by name. Run on the Windows
machine this document was written on:

```
$ .venv/Scripts/python.exe -m eegbench.cli serve --config .../serve.yaml
refused: this system has no Unix sockets, so server mode needs Linux; on this machine run eegbench serve in local mode
exit=2
```

## 2. The account and the group

Two names, one for the service and one for its users.

- `eegbench`, a system account. It runs the service, it runs every experiment, and it owns the results directory,
  the queue directory and the service log.
- `eegbench-users`, a group. Everyone who may use the service is in it, and nobody else.

The group has to be the service account's primary group. The socket file takes the primary group of the process
that created it, and nothing in eegbench changes a file's group afterwards, so if the service account's primary
group were its own, the socket would be group `eegbench` and only the service account could connect to it.

```
groupadd --system eegbench-users
useradd --system --gid eegbench-users --home-dir /var/lib/eegbench --create-home \
        --shell /usr/sbin/nologin eegbench
usermod --append --groups eegbench-users ada
usermod --append --groups eegbench-users bob
```

A person added to the group has to log out and back in before their new SSH session carries it.

The directories, before the first start:

```
install -d -o eegbench -g eegbench-users -m 2750 /srv/eegbench
install -d -o eegbench -g eegbench-users -m 2750 /srv/eegbench/runs
install -d -o eegbench -g eegbench-users -m 2750 /srv/eegbench/queue
install -d -o eegbench -g eegbench-users -m 0700 /var/log/eegbench
install -d -o root     -g root          -m 0755 /etc/eegbench
```

Why those modes:

- `2750` on the results and queue directories: owner writes, group reads and enters, nobody else sees them at all.
  The setgid bit is what keeps it true: every directory the service creates underneath stays in
  `eegbench-users`, so a record written next month is readable by the group without anyone touching it again.
- `0700` on the log directory: the group cannot even enter it. The service log carries the audit lines, which name
  who asked for what, and the design moved it out of the results directory for exactly that reason. The directory
  mode is the reliable half of that: whatever mode the log file ends up with, a group member cannot reach it.
- `/etc/eegbench` holds `serve.yaml`, which is read and never written, and holds nothing secret.

The socket directory is not in that list, because systemd creates it. See `RuntimeDirectory` in section 4.

The modes of everything the service writes come from its umask. Nothing in eegbench sets a file mode except the
socket file and the start lock beside it, so `UMask=0027` in the unit is what makes records and job directories
group-readable and not group-writable. Set it there, not in a shell profile.

### Why the socket is 0660

`channel.listen` creates it that way and `ServerService.open()` always asks for it; there is no setting that makes
it anything else. The reason is in `channel.py`: who may reach the socket is decided by the socket file, so the
mode is set before `listen(2)` is called, because the kernel refuses a connection to a bound socket that is not yet
listening, and there is therefore no moment in which a wider mode is reachable. `0660` is the service account and
its group and nobody else. `listen` then reads the mode back and refuses the start if it is not what it asked for:

```
<path> was left with mode 0644 instead of 0660, so who may reach this service cannot be said
```

The directory above it is the other half. `0750` there means a user outside the group cannot even name the socket
path, which is what actually keeps a stranger away; the socket mode is what keeps them away if they somehow can.

## 3. serve.yaml

One file, read once at startup and never reread. Nothing in it is secret. A key that is not a key of a serve
configuration is refused by name, and so is a value of the wrong type, a negative number, a socket path whose
directory does not exist, and a results directory that is a file. Every refusal is printed as a `refused:` line
and the process leaves with exit code 2. A relative path is resolved against the directory of the file it was
written in, not against the working directory.

A complete file for a small group, at `/etc/eegbench/serve.yaml`:

```yaml
mode: server
socket: /run/eegbench/eegbench.sock
results_dir: /srv/eegbench/runs
queue_dir: /srv/eegbench/queue
log_file: /var/log/eegbench/serve.log
limits:
  slots: 2
  extra_slots: 1
  start_now_accounts: [ada, bob]
  sweep_points: 200
  n_jobs: 8
  devices: [cpu]
  job_days: 30
admins: [ada]
```

Every key `config.py` knows, with the default it takes when it is left out:

| Key | Default | What it does |
|---|---|---|
| `mode` | `local` | `server` or `local`. `server` is what this document is about. |
| `socket` | none | The Unix socket to listen on. Required in server mode, and refused in local mode, where it would do nothing. Its parent directory has to exist before the service starts. |
| `results_dir` | none, required | Where records are written and read. Shared by everyone. |
| `queue_dir` | `<results_dir>/jobs` | Where job directories live. Keeping it beside the results rather than inside them is a choice, not a requirement; both are group-readable either way. |
| `cache_dir` | none | Leave it out. See below. |
| `log_file` | none | The service's own log. Required in server mode: the service refuses to leave its log in the results or queue directory, because the group reads both. |
| `data_roots` | empty | Leave it out. See below. |
| `limits.slots` | `1` in server mode, `0` in local mode | How many jobs run at once. `0` means no limit, so a file that omits it in server mode gets one at a time rather than everything at once. |
| `limits.extra_slots` | `1` | How far past `slots` a "Start now" job may reach. |
| `limits.start_now_accounts` | empty | Who may ask for an extra slot. Empty means everyone. Administrators may in any case. |
| `limits.sweep_points` | `200` | The largest expansion a single submission may carry. At least 1. |
| `limits.n_jobs` | `0` | The largest `execution.n_jobs` a submitted spec may ask for. `0` means no cap. A spec over the cap is refused, never quietly lowered. Judged on the value the run will use, so a spec that leaves the field out is held to it too; see below. |
| `limits.devices` | empty | The `execution.device` values a submitted spec may name. Empty means any. Judged the same way, so a list without `cpu` in it refuses every spec that leaves the device out; see below. |
| `limits.job_days` | `0` | How long a finished job directory is kept. `0` means for ever, which is the default the design asks for. |
| `admins` | empty | Accounts that may cancel or start now any job, not only their own. |

Two keys are validated and then refuse the start, on purpose. `eegbench serve` will not start with `data_roots` or
`cache_dir` set, because nothing carries either of them into a run yet, so a file that set them would say it had
taken effect when it had not. The messages are exact about it:

```
data_roots is set, but nothing carries it into a run yet, and a submitted spec may not name a dataset root
itself, so a spec that names a dataset would still not find it; leave data_roots out until the queue passes it on
```

```
cache_dir is set, but nothing carries it into a run yet, so every run would still use its own default cache;
leave cache_dir out until the queue passes it on
```

The practical consequence is in section 9: this release cannot yet point the group's runs at a shared dataset root
from `serve.yaml`.

The file above, with its directories moved under a temporary root so it could be loaded on Windows, reads back as:

```
mode         server
socket       .../run/eegbench.sock
results_dir  .../srv/runs
queue_dir    .../srv/queue
cache_dir    None
log_file     .../var/log/serve.log
data_roots   {}
limits       ServeLimits(slots=2, extra_slots=1, start_now_accounts=('ada', 'bob'), sweep_points=200,
                         n_jobs=8, devices=('cpu',), job_days=30)
admins       ('ada',)
unwired      None
```

and the same file with every optional key removed reads back with `queue_dir` at `<results_dir>/jobs`,
`limits.slots` 1, `n_jobs` 0, `devices` (), `job_days` 0 and no administrators.

### The two machine limits are judged on the value the run will use

`limits.n_jobs` and `limits.devices` are held against what the run will really take of the machine, not against
what the submission happened to mention and not against the JSON type it happened to arrive as. The execution
section goes through the same schema the pipeline resolves it with, and the resolved value is what is judged.
Two things follow. A spec with no `execution` section, or one that leaves a field out, runs with the schema's
default, so the default is what is judged: `execution.n_jobs` defaults to -1, which asks for every processor on
the machine and is therefore over any cap, and `execution.device` defaults to `cpu`. And a whole number written
with a decimal point is the whole number it spells: the spec layer reads `8.0` as 8 and `-1.0` as -1, so those
are what the limit sees. The refusal names the value that was written and the value it is being held to:

```
execution.n_jobs of 64 is more than this service allows; lower it to 8 or less
execution.n_jobs, which this spec leaves to the default of -1, asks for every processor on this machine, and
this service allows up to 8; name a number from 1 to 8
execution.n_jobs of 64.0, which this service holds to the int 64, is more than this service allows; lower it
to 8 or less
```

One consequence is worth knowing before you write the file. A `devices` list that does not include `cpu`, say
`devices: [cuda]`, refuses every spec that does not name a device, because `cpu` is what such a run would use;
the person has to write `device: cuda` in the spec. `devices` is empty by default, and an empty list allows
anything, so a file that leaves it out is not affected.

Nothing can raise these values after the gate: the same admission refuses a submitted spec that uses `extends`,
and no sweep axis may name the `execution` section. A value the spec layer itself would refuse is refused at the
gate too, in the spec layer's own words, rather than being queued for the run to refuse a moment later: a spec
that writes `n_jobs` as the string `"64"`, as `2.5`, or as `0`, or that writes a key the section does not
declare, is answered at the submission with `refused: execution.n_jobs must be an integer, got str '64'` and
never becomes a job. Until 2026-09-18 such a value was left alone here and only the run named it, which is what
let a `n_jobs` of `8.0` past the cap altogether.

## 4. The systemd unit

At `/etc/systemd/system/eegbench.service`:

```
[Unit]
Description=eegbench serve
After=network.target

[Service]
Type=simple
User=eegbench
Group=eegbench-users
UMask=0027
WorkingDirectory=/var/lib/eegbench
RuntimeDirectory=eegbench
RuntimeDirectoryMode=0750
Environment=PYTHONUNBUFFERED=1
Environment=HOME=/var/lib/eegbench
ExecStart=/opt/eegbench/venv/bin/eegbench --log-level INFO serve --config /etc/eegbench/serve.yaml
Restart=on-failure
RestartSec=5
KillMode=process
TimeoutStopSec=120
MemoryMax=24G
CPUQuota=600%
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ProtectHome=yes

[Install]
WantedBy=multi-user.target
```

```
systemctl daemon-reload
systemctl enable --now eegbench
systemctl status eegbench
```

What each of the load-bearing lines is for:

`RuntimeDirectory=eegbench` with `RuntimeDirectoryMode=0750` is how `/run/eegbench` comes to exist. `/run` is a
tmpfs and is empty after a reboot, and the configuration refuses a socket whose parent directory is missing, with

```
the directory of socket, /run/eegbench, does not exist; create it, owned by the service account and open to its
group, before starting the service
```

systemd creates the runtime directory before `ExecStart`, owned by `User=` and `Group=`, and removes it when the
unit stops. That is the whole answer, and it is why `/run/eegbench` is not in the `install -d` list in section 2.

`ExecStart` must be the `eegbench` of the virtual environment you want the experiments to run in. This is not
cosmetic. The queue starts each job with the interpreter the service itself is running under: `jobs.py` builds
`[sys.executable, "-m", "eegbench.serve.jobrun", <job directory>]`, and `jobrun.py` builds
`[sys.executable, "-m", "eegbench.cli", "run", ...]`. Whatever Python runs the service is the Python that runs
every experiment.

`--log-level INFO` goes before `serve`, because it is a top-level option. Without it the level is `WARNING` and
the journal gets only warnings and errors. It does not affect the log file: the file handler is opened at `DEBUG`,
so `log_file` always carries the audit lines whatever the console level is. Set it if you want to read the same
lines with `journalctl`.

`UMask=0027` is what makes records and job directories group-readable and owner-writable; see section 2.

`WorkingDirectory` matters very little, because a relative path in `serve.yaml` is resolved against the directory
of `serve.yaml` and not against the working directory. Give it somewhere the service account can be.

`MemoryMax` and `CPUQuota` apply to the unit's cgroup, and every job runs inside it: a job is started detached with
`start_new_session=True`, which makes a new session, not a new cgroup. So these two numbers cap the service and all
its runs together, which is the point. The figures above are an example; choose them for your machine, leaving the
rest of it something to live on. Two consequences worth knowing before you pick them:

- When the cgroup reaches `MemoryMax` the kernel kills a process inside it. If it kills the `eegbench run` child,
  its job runner sees the exit code and the job ends as Failed. If it kills the job runner itself, nothing writes
  an end state and the queue reads that job back as Interrupted. Neither is rerun on its own.
- `slots` in `serve.yaml` and `MemoryMax` here are two different limits and neither knows about the other. Set
  `slots` so that `slots + extra_slots` runs fit inside `MemoryMax`.

`KillMode=process` is the line that decides what happens to running jobs when the unit is restarted, and it is
worth reading twice.

A job does not belong to the service. `jobrun.py` owns one run in its own process; the service starts it detached
and afterwards only reads files out of the job directory, so a service that stops, crashes or is restarted leaves
the run alone and picks it up again from disk. That is what the code is built for, and it is what
`KillMode=process` preserves: on stop, systemd signals the main process only and leaves the rest of the cgroup
alone.

With systemd's default, `KillMode=control-group`, the opposite happens: every process in the cgroup gets SIGTERM,
including the job runners. They handle it, ask their child to stop the way Ctrl+C does, and write the job down as
Cancelled. Nothing is corrupted and no half record is left, but every running experiment ends. If that is what you
want, leave `KillMode` out; if it is not, set it to `process`.

`KillMode=process` has a price: a job that outlives a restart stays in the cgroup of the service run that started
it, and the new service run gets a fresh cgroup with a fresh `MemoryMax` and `CPUQuota`. For as long as jobs from
two generations overlap, the machine can be asked for twice the budget. The way to avoid it is to restart when
nothing is running, which the Queue page tells you.

`TimeoutStopSec=120` leaves room for the runner's own shutdown, which gives its child 30 seconds to stop before
ending it outright.

Note that stopping the unit does not remove the socket file. `systemctl stop` sends SIGTERM, Python's default
handler ends the process without unwinding, and the cleanup that would unlink the socket never runs. This is
harmless; see section 6.

## 5. What a user does

From their own machine:

```
ssh -N -L 8765:/run/eegbench/eegbench.sock ada@eeg.example.org
```

and then, leaving that running, they open `http://localhost:8765` in a browser.

- `8765` is their own choice and nothing on the server knows or cares what it is. The service accepts a `Host` of
  `localhost` or `127.0.0.1` on any port from 1 to 65535, and, for a request that changes something, an `Origin`
  of `http://` plus the same and a `Content-Type` of `application/json` (section 1). Two people on the same
  workstation can pick different ports.
- The right-hand side of `-L` is the socket path on the server, not a port. This needs an OpenSSH client from 6.7
  or later; an older one refuses the syntax.
- `-N` asks for the forward and no shell. Drop it to get a shell as well. The forward lasts as long as the `ssh`
  command does, so closing the terminal closes it.
- The account is whatever they logged in as. The forward is made by their own SSH session, so the service sees
  that account. This is why two people must never share one SSH login: the service has no way to tell them apart,
  and the audit lines and the job ownership would both be wrong.
- There is no link to open, no code in the URL and nothing to sign in with. The page at `/` is served directly.

A user who wants it permanently can put it in `~/.ssh/config`:

```
Host eegbench
  HostName eeg.example.org
  User ada
  LocalForward 8765 /run/eegbench/eegbench.sock
```

after which `ssh -N eegbench` is the whole command.

### What this service can run, and what it will not run twice

Two answers are worth knowing before you tell a group to use the page, because both of them are refusals a
person will meet and both are decided by the service rather than by the page.

The datasets. The service passes no data root to a run: `execution.data_roots` is one of the fields a spec may
not set, and a `data_roots` key in `serve.yaml` is refused at startup because nothing hands it to a run
(section 3). So the only datasets this service can run are the ones that need no recordings on the machine,
which today is `synthetic`. The catalog says so, and the gate holds a request to the same answer, so Check and
Submit both refuse a spec naming SEED:

```
refused: dataset 'seed' reads recordings from a directory, and this service passes no data root to a run, so
it can only run a dataset that needs no data on the machine; the datasets this service can run are: synthetic.
To run this one, ask an administrator to run the spec from the command line, where --data-root can name the
directory
```

That last sentence is the whole remedy: SEED work is command-line work on this server until the queue passes a
data root on. Expect to be asked, and expect the asking to be the first thing a new user runs into, since SEED
is the dataset the group actually has.

The runs that are already there. A submission every point of which the results directory already holds is
refused rather than queued, and the refusal names the record it matched. This is the design's rule that a run
the shared folder already has is reused rather than run again, and it now holds for a single run as well as for
a sweep; a sweep with one new point among four is still queued and runs the one. The run's name is part of what
identifies a run, so a person who does mean to run the same thing again can change the name, and an
administrator can always run it again from the command line, where the second record is saved beside the first
with `_2` on the end.

## 6. What to watch

### The service log

Where it goes is decided once, by `log_file`. In local mode a configuration that names none puts it beside the
records, and in server mode that is refused, in `cli.py`, with:

```
log_file is missing; in server mode the results directory and the queue directory are both readable by the group
this service serves, so it will not leave its own log in either of them: say log_file
```

The service prints the path when it starts, along with the socket and the administrators:

```
serving /srv/eegbench/runs on /run/eegbench/eegbench.sock
log    /var/log/eegbench/serve.log
who    every account that may reach the socket, named by the system; administrators: ada
the socket is the sign-in; reach the page through an SSH forward. Press Ctrl+C to stop
```

The file gets everything from `DEBUG` up, whatever `--log-level` says; `--log-level` only controls what also
reaches stderr, and therefore the journal. It is opened before the service is built and released after the
service is closed, so the retention sweep that runs during the start and the queue's last line at the stop are
both in the file and not only on the console. In it you will find one audit line per submit, cancel and start-now,
naming the account that asked rather than the job's owner, which is what makes an administrator acting on someone
else's job visible:

```
audit submit account=ada job=3f2a9c1e4b70 kind=sweep at=2026-09-17T09:14:02+00:00
audit cancel account=ada job=8c01d7ab2ef5 kind=run at=2026-09-17T11:40:55+00:00
```

beside the queue's own lines (`queued run ... for bob`, `started job ... as process 4412`, `asked job ... to stop`)
and the retention lines.

The one thing in those lines that comes from a request is the run's name, and it cannot shape them. The `queued`
line writes the name quoted, with every control character escaped and the text cut at 120 characters, and the
submission refuses a name that holds a control character at all or that runs past 200 characters. Both halves are
there so that a log which is one line per entry stays one line per entry: a name with a line break in it could
otherwise be written to read as somebody else's cancel. A person who meets one of those two refusals has an
unusual name in the page's name box and nothing more.

The log file is opened once at startup and never reopened, and nothing rotates it. If it needs rotating, use
`copytruncate`, or accept that a rotation only takes effect at the next restart:

```
/var/log/eegbench/serve.log {
    weekly
    rotate 12
    compress
    missingok
    notifempty
    copytruncate
    create 0640 eegbench eegbench-users
}
```

### Retention

`limits.job_days` is the only cleanup there is, and it is off by default. When it is set, the sweep runs when the
service starts and then at most once every 24 hours, on the first request after that; a service nobody is using
sweeps nothing, which is exactly as often as it needs to. The line the startup sweep writes goes to `log_file`
like every other, because the log is opened before the service is built.

Three things are asked of a directory before it is removed, and all three have to hold: its name is a job id, it
holds the spec or sweep file the queue writes into every job directory it makes, and its job file reads as a
finished job and says when it ended. So a job that is waiting or running stays whatever its age, and a directory
somebody left under a job-id name by hand is not this queue's to delete, even one holding a job file that reads as
long finished. A directory that cannot be removed is logged and left. Records in the results directory are never
touched by it: retention is about job directories, which hold the submitted spec, the run log and the progress
file, and not about the results those runs produced.

### A socket file left behind

Every ordinary stop leaves one, because SIGTERM ends the process without running its cleanup. It does no harm. The
next start judges it by the only honest test there is, which is to connect to it: a refused connection proves
nothing is listening, so the file is removed and the start goes on, with

```
removed the stale socket file /run/eegbench/eegbench.sock, which nothing was listening on
```

A connection that succeeds means a live service, and the start is refused with `another service is already
listening on <path>` rather than displacing it. Anything else, a permission error or a timeout, proves neither, so
the file stays and the start is refused with `is a socket file this service cannot prove is unused`. In practice
`/run` is a tmpfs, so a reboot clears it in any case.

A small empty `eegbench.sock.lock` file sits beside the socket. It is the lock that keeps two starts from judging
the same leftover at once, it is never read, and it can be left alone.

### What a user sees when the service is down

If their page is already open, it keeps the content it has, shows "Can't reach the service." and retries every 3
seconds; when the service comes back the page recovers on its own. The rest of the message is written for the mode
the page is in, so in server mode it reads "Check that your SSH forward to the service's socket is still open, and
reopen it if it is not; if it is, the service on that machine is not answering, which is for whoever runs it to
look at." It names no link, because server mode prints none.

If they reload, they do not reach the page at all. The SSH client accepts the connection on their local port,
finds no socket on the far side and closes it, so the browser shows its own error page rather than anything from
eegbench. Someone reporting "the page is gone" is reporting either this or a dropped SSH session, and the two look
the same from the browser.

If the service is up but already answering 64 connections, the next one is refused with a 503 in the accept loop
itself, before it becomes a thread. That refusal carries the same JSON body every refusal under `/api/` has,

```
{"error":"this service is already answering as many connections as it can at once; try again in a moment"}
```

so the page tells the person the service is busy, in the service's own words, with a Try again button, rather
than reading as a service that is broken. It does not retry that one on its own: a busy moment is said once and
waits for the person.

### Waiting jobs after a restart

The queue has no scheduler thread. It schedules inside a submit, a cancel, a start-now and the job listing, and
the page asks for the listing every few seconds while it is open. So after a restart a waiting job starts when
somebody's page next asks for the queue, not the moment the service comes back. If nobody has a page open, a
waiting job keeps waiting. `curl` on `GET /api/jobs` is enough to nudge it.

## 7. Upgrading

```
systemctl stop eegbench
/opt/eegbench/venv/bin/pip install --upgrade eegbench
systemctl start eegbench
```

With `KillMode=process`, an experiment that is running at that moment keeps running: it is its own process, in its
own session, and the service only reads files it wrote. When the service comes back it reads the queue off disk
and shows the same jobs, running ones included.

One caveat about doing it while something is running. The running process keeps the interpreter it started with,
but Python reads a module from disk the first time it imports it, and eegbench imports a good deal lazily. A run
that has not yet reached a module can therefore pick up the new copy of it. If that matters, upgrade when the
queue is empty; the Queue page, or `GET /api/jobs`, tells you whether it is.

Records say which code made them. Every record carries an `environment` block with `eegbench`, `eegbench_source`
(a digest of the source), the Python version and the versions of numpy, scipy, scikit-learn and PyYAML, and the
same values go into the fingerprint as `environment.*` fields, in its third tier, the one that is about
reproducing a number rather than about what was asked. So a record made before the upgrade and one made after are
distinguishable after the fact, without anyone having had to write the date down.

`serve.yaml` is read once at startup and never reread, so a change to it needs the same stop and start.

## 8. Manual acceptance checklist

None of this was run on a Linux server. It is the list of what has to be seen on a real machine, in the order it
makes sense to do it. Most of it is what a Windows machine cannot test at all; items 19 and 21 are the two the
test suite does cover at the code level, and they are here because nobody has yet seen either answered over a real
socket by a real account. Each item says what to run and what a correct answer looks like. Where a step needs an
HTTP request, it is given as `curl` against the socket, which needs no browser; substitute a real job id where one
is written as `<id>`.

1. The service starts.
   `systemctl start eegbench && systemctl status eegbench`
   Active (running). The journal shows the four lines from section 6, naming the socket, the log path and the
   administrators. No `refused:` line.

2. The socket exists with the right owner and mode.
   `stat -c '%a %U %G %F' /run/eegbench/eegbench.sock`
   `660 eegbench eegbench-users socket`. Anything else, in particular a group that is not `eegbench-users`, means
   the service account's primary group is wrong; go back to section 2.

3. The directory above it is closed to everyone else.
   `stat -c '%a %U %G' /run/eegbench`
   `750 eegbench eegbench-users`.

4. Nothing listens on a network port.
   `ss -ltnp | grep -i eegbench` prints nothing.
   `ss -lxp | grep eegbench` shows the Unix socket and the service's process.

5. A member of the group can reach it and is named correctly.
   As `ada`:
   `curl -s --unix-socket /run/eegbench/eegbench.sock -H 'Host: localhost:8765' http://localhost/api/session`
   A JSON object with `"user":"ada"`, `"mode":"server"`, `"admin":true` (because `ada` is in `admins`) and the
   queue's limits. As `bob`, the same call gives `"user":"bob"` and `"admin":false`. This is the one item that
   proves peer credentials work at all; if `user` is empty or the connection is closed without an answer, stop
   here and read the journal, which logs `a connection was refused because the system could not say which account
   it came from`.

6. Someone outside the group cannot reach it.
   As an account not in `eegbench-users`, the same `curl`:
   `curl: (7) Couldn't connect to server` or a permission denied. Not a JSON answer.

7. Two accounts, one queue.
   As `bob`, submit anything small through the page or the API, then as `ada`:
   `curl -s --unix-socket /run/eegbench/eegbench.sock -H 'Host: localhost:8765' http://localhost/api/jobs`
   `ada` sees `bob`'s job in the listing, with `"user":"bob"` on it, and both accounts see the same list.

8. Reading someone else's job is allowed.
   As `ada`, with `bob`'s job id:
   `curl -s --unix-socket /run/eegbench/eegbench.sock -H 'Host: localhost:8765' -H 'Origin: http://localhost:8765'
   -H 'Content-Type: application/json' -d '{"id":"<id>"}' http://localhost/api/jobs/spec`
   The submitted spec comes back. The same for `/api/jobs/log`. This is deliberate: everyone the service admits
   may read what everyone else ran.

9. A non-administrator cannot cancel someone else's job.
   As `bob`, against a job of `ada`'s:
   `curl -s --unix-socket ... -H 'Origin: http://localhost:8765' -H 'Content-Type: application/json'
   -d '{"id":"<id>"}' http://localhost/api/jobs/cancel`
   Status 422 and the message `refused: this job was submitted by someone else; you can cancel only your own`.
   Note what it does not say: it never names the owner.

10. An administrator can.
    The same call as `ada`, against a job of `bob`'s. Status 200 and the job comes back. The Queue page shows it
    as Cancelled within a few seconds. The service log then has a line reading
    `audit cancel account=ada job=<id> kind=run`, naming `ada`, not `bob`.

11. Slots hold the second job back.
    With `slots: 2`, submit three jobs that take a minute each. Two go to Running, the third stays Waiting, and it
    starts when one of the first two ends. `ps -u eegbench` shows two `eegbench.cli run` processes, not three.

12. Start now takes an extra slot.
    With the three jobs above and `extra_slots: 1`, press Start now on the waiting one as an account in
    `start_now_accounts`. It starts, making three at once. Press it again on a fourth: refused, because
    `slots + extra_slots` is full. As an account not in `start_now_accounts` and not an administrator, the button
    is not offered and the API refuses it.

13. The SSH forward, from a workstation.
    `ssh -N -L 8765:/run/eegbench/eegbench.sock ada@eeg.example.org`
    then, on the workstation, `curl -s http://localhost:8765/api/session` gives the same JSON as item 5, and
    `http://localhost:8765` in a browser shows the page with `ada` on it. Repeat with a different local port,
    say 9100, and check it works just as well, since the port is the user's own choice.

14. The systemd limits are real.
    `systemctl show eegbench -p MemoryMax -p CPUQuotaPerSecUSec`
    shows the numbers from the unit, not `infinity`.
    `cat /sys/fs/cgroup/system.slice/eegbench.service/memory.max` agrees.
    With a job running, `systemd-cgls -u eegbench.service` lists the `jobrun` and `eegbench.cli run` processes
    inside the unit, which is what makes the cap apply to experiments and not only to the service.

15. A job outlives a restart.
    With `KillMode=process` and one job running, note its pid, then `systemctl restart eegbench`. The pid is still
    there afterwards (`ps -p <pid>`), the run log keeps growing, and the Queue page shows it as Running once a
    page has asked for the listing. Then remove `KillMode=process`, `daemon-reload`, and repeat: this time the job
    ends and the page shows it as Cancelled. Decide which of the two you want and leave the unit on that.

16. The socket after a hard stop.
    `systemctl stop eegbench`, then `ls -l /run/eegbench/`. The socket file may still be there; that is expected.
    `systemctl start eegbench` succeeds and the journal says `removed the stale socket file ... which nothing was
    listening on`. Then, with the service running, try to start a second one by hand as `eegbench`: it is refused
    with `another service is already listening on /run/eegbench/eegbench.sock`, and the running service is
    untouched.

17. The retention sweep.
    Set `limits.job_days: 1`. Take a finished job directory under `/srv/eegbench/queue/`, edit `ended_utc` in its
    `job.json` to a date three days back, and restart the service. The directory is gone, and `log_file` holds
    `retention removed 1 job directory older than 1 days: <id>`. Look in the file, not only in the journal: the
    sweep runs while the service is being built, and the log is opened before that, so the line is in both.
    Then check the three things it must not do: a Waiting or Running job of the same age is still there,
    everything in `/srv/eegbench/runs/` is still there, and a directory you make yourself under a job-id name
    (twelve hex characters), holding only a `job.json` copied from the removed one, is still there too, because
    retention removes only a directory that also holds the spec or sweep file the queue wrote.

18. The log is not readable by the group.
    As `bob`: `cat /var/log/eegbench/serve.log` gives Permission denied, and `ls /var/log/eegbench` does too.

19. The caps on a submitted spec, including the spec that names nothing.
    Submit a spec with `execution.n_jobs: 64` against `n_jobs: 8`. It is refused with
    `execution.n_jobs of 64 is more than this service allows; lower it to 8 or less`, and no job is queued. The
    same for a `device` outside `devices`. Check that it is refused rather than quietly lowered.
    Then the case an explicit number never exercises: submit the same spec with the whole `execution` section
    removed. It is refused too, with `execution.n_jobs, which this spec leaves to the default of -1, asks for
    every processor on this machine, and this service allows up to 8; name a number from 1 to 8`, and still no
    job directory appears under `/srv/eegbench/queue/`. If that one is accepted, the cap can be walked around by
    writing less, which is the reverse of what a cap is for. Do the same for the device, both ways round: with
    `devices: [cpu]` a spec that names no device goes through, and with `devices: [cuda]` the same spec is
    refused, because `cpu` is what it would have run on.

20. Group-readable results.
    After a job has finished, as `bob`: `ls -l /srv/eegbench/runs/` reads, and the record file opens. Then check
    that `bob` cannot write into it. If either half is wrong, `UMask` in the unit is the first thing to look at.

21. A change that does not say it is JSON is refused.
    The cancel call from item 9, as the job's own owner so that ownership is not what refuses it, with
    `-H 'Content-Type: text/plain'` in place of the JSON one, and then with `-H 'Content-Type:'`, which is how
    curl is told to send none:
    `curl -s -o /dev/null -w '%{http_code}\n' --unix-socket /run/eegbench/eegbench.sock -H 'Host: localhost:8765'
    -H 'Origin: http://localhost:8765' -H 'Content-Type: text/plain' -d '{"id":"<id>"}'
    http://localhost/api/jobs/cancel`
    415 both times, with the body from section 1, and the job is not cancelled. Repeat the call with
    `Content-Type: application/json` and it works, which is the point: the page always sends that header, so
    nothing a person does is affected. Reads are untouched, so item 5's `/api/session` call, which carries no
    content type, still answers.

## 9. What was never tested, anywhere

Read this before trusting any of the above.

Everything that needs Linux is untested. This was written and checked on a Windows machine, where
`socket.AF_UNIX` does not exist at all, so `channel.listen` refuses by name and `peer_user` returns None. That
means the `SO_PEERCRED` code path, which is how every user in server mode is identified, has never run: not here,
not in the test suite, where every test needing a real account is skipped with the reason "peer credentials need
Linux". The macOS `LOCAL_PEERCRED` path has never run either. Item 5 of the checklist is the first time anyone
will see it work.

What is untested there is the door, not everything behind it. The part of server mode that answers a request once
an account is known does run on this machine: the tests hand `ServerService.handle` an ordinary socket pair and
an account name, so the `Host`, `Origin` and `Content-Type` checks, the account on each job, the administrator
rules and the refusals are all exercised. What no machine here can supply is the socket that would have named
the account in the first place.

One thing about the door is nevertheless watched here. The whole guest list of server mode is the socket file's
mode, and the tests that see `listen` put that mode on a real file are the ones Linux skips, so until
2026-09-18 `GROUP_ONLY_MODE` could go from `0o660` to `0o666`, which opens the service to every account on the
machine, and the suite stayed green. The numbers and what they grant are now asserted on any platform, along
with `LOCK_MODE` and the fact that `ServerService.open` asks `listen` for the group-only mode. That is a guard
on the constants, not on the behaviour: that the kernel really gives the file that mode is still item 18 on the
checklist.

The systemd unit in section 4 has never been loaded by systemd. It is written from the code's behaviour and
systemd's documented behaviour, not from a running service. In particular:

- The claim that `KillMode=process` lets a job outlive a restart, and that the default kills it and records it as
  Cancelled, is reasoning about which process gets SIGTERM, not an observation. Item 15 is the check.
- `MemoryMax` and `CPUQuota` are given as an example. Nobody has measured what a real experiment needs on a real
  machine, and no run has ever been placed under a cgroup limit by this project.
- That a job started detached stays inside the unit's cgroup follows from `start_new_session=True` making a
  session and not a cgroup. Item 14 is the check.

The file modes in section 2 are untested in the same way. Nothing in eegbench sets the mode of a record, a job
directory or the service log; they all come from the umask. That `UMask=0027` therefore gives the group read and
not write is the expected consequence and not something seen on a server, which is why items 18 and 20 are on the
list.

One residual risk is accepted rather than closed. The service answers at most `MAX_HANDLERS` (64) connections at
once and refuses the rest as busy, and that cap is one number for the whole service, not a share per account.
Anyone who can reach the socket can hold all 64 open without sending a byte and without signing in, and keep
holding them by reopening each one before its `REQUEST_DEADLINE` (60 s) runs out, which leaves the service
unavailable to everyone else for as long as they keep it up. In server mode that is a member of the group, who is
already trusted with the shared queue; in local mode it is a program running as the same user. The accept loop
decides before it knows which account is calling, so a share per account is a change of structure rather than a
number to tune; it is in `docs/backlog.md`. It shows in the service log as a run of busy refusals.

The SSH forward has never been made, so no browser has ever reached this service in server mode. The Chrome page
check runs 73 checks, all of them against a port on `127.0.0.1`. Thirteen are server-mode checks, and none of them
talks to a Unix socket: the check intercepts the page's own requests and answers `/api/session` and `/api/jobs`
itself, with a mode of `server`, an account, the queue's limits and jobs belonging to two accounts, letting
everything else through to a real local-mode service. What those thirteen show is that the page draws and sends
the right things when it is told it is in server mode. Among them: the account on the header, another account's
job readable with no Cancel offered, an administrator offered one, Start now where the account may use it and not
where it may not, the limits line that says which, a service refusal shown in the service's own words, no session
credential sent or kept, an empty shared results directory that still opens Configure and Queue, and the
unreachable and unidentified cards. That a real service tells the page any of this over a socket is what item 13
is for.

Three things are known to be imperfect rather than untested:

- `data_roots` and `cache_dir` refuse the start, so this release cannot point the group's runs at a shared dataset
  directory or a shared cache from `serve.yaml`. Until that changes, every run finds data and cache wherever its
  own defaults find them, under the service account, and the only dataset the page can run is `synthetic`
  (section 5). SEED work on this server is command-line work.
- The page's "This connection was not identified." card is a dead path on a real server. It answers a 401, and
  server mode never sends one: the accept loop closes a connection it cannot name before any request is read, so
  such a connection is closed rather than answered and the page has nothing left to show but the unreachable
  card. The 401 card is written and checked, and it costs nothing, but do not expect to see it.
- Nothing rotates the service log, and the service holds it open for its whole life, so a rotation without
  `copytruncate` takes effect only at the next restart.
