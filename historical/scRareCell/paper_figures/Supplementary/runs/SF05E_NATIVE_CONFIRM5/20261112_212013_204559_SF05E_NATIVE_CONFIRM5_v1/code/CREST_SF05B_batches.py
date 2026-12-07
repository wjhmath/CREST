"""Submit one Slurm array chunk at a time, keeping a receipt for every attempt."""

import getpass
import json
import os
import re
import shlex
import shutil
import subprocess


WAITING = {"NOT_STARTED", "RUNNING"}
DEFINITE_REJECTION = re.compile(
    r"job violates accounting/qos policy|qosgrpsubmitjobslimit|"
    r"invalid (?:partition|qos|account)|invalid job array specification|"
    r"requested time limit is invalid|requested node configuration is not available",
    re.IGNORECASE,
)


def journal_path(run, phase):
    return run / f"BATCHES_{phase}.json"


def read_journal(path):
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["attempts"]


def write_journal(path, attempts):
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8") as out:
        json.dump({"attempts": attempts}, out, ensure_ascii=False, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def brief(indices):
    return ",".join(map(str, indices))


def advance(run, phase, tasks, command, concurrency, chunk_size):
    """Advance a locked phase once; return its latest accepted array ID, if any."""
    if concurrency < 1 or chunk_size < 1:
        raise ValueError("Slurm concurrency and chunk size must be positive")
    if not command or os.path.basename(command[0]) != "sbatch":
        raise ValueError("Expected an sbatch command")

    path = journal_path(run, phase)
    attempts = read_journal(path)
    jobs = [a for a in attempts if a["state"] == "SUBMITTED"]
    unresolved = [a for a in attempts if a["state"] in ("SUBMITTING", "SUBMISSION_UNCONFIRMED")]
    if unresolved:
        raise RuntimeError(f"[STOP] {phase}: inspect the unconfirmed submission in {path} before retrying")

    states = {index: (state, status) for index, state, status in tasks}
    if len(states) != len(tasks) or any(type(index) is not int or index < 0 for index in states):
        raise ValueError(f"{phase}: task indices must be unique nonnegative integers")
    submitted = {index for job in jobs for index in job["indices"]}
    if not submitted.issubset(states):
        raise RuntimeError(f"[STOP] {phase}: task indices differ from {path}")
    failed = [(index, state, status) for index, (state, status) in states.items()
              if state not in WAITING and state != "VERIFIED"]
    if failed:
        details = "\n".join(f"  {index}: {state} ({status})" for index, state, status in failed)
        raise RuntimeError(f"[STOP] {phase}: task failures require inspection\n{details}")

    latest = jobs[-1]["job_id"] if jobs else None
    waiting = sorted(index for index in submitted if states[index][0] in WAITING)
    if waiting:
        if shutil.which("squeue"):
            try:
                queue = subprocess.check_output(
                    ["squeue", "-h", "-u", getpass.getuser(), "-o", "%F"], text=True
                )
            except (OSError, subprocess.CalledProcessError):
                queue = None
            if queue is not None and latest not in queue.split():
                unfinished = []
                for index in waiting:
                    status = states[index][1]
                    if not status.is_file() or json.loads(status.read_text())["state"] != "VERIFIED":
                        unfinished.append(str(status))
                if unfinished:
                    raise RuntimeError(
                        f"[STOP] {phase}: array {latest} left the queue without verified results:\n"
                        + "\n".join(unfinished)
                    )
                return latest
        print(f"{phase}: waiting for {len(waiting)} accepted indices ({brief(waiting)}); "
              f"check squeue -j {latest}", flush=True)
        return latest

    untracked = [(index, status) for index, (state, status) in states.items()
                 if index not in submitted and
                 (state == "RUNNING" or
                  (state == "NOT_STARTED" and status.parent.is_dir()
                   and any(status.parent.iterdir())))]
    if untracked:
        details = "\n".join(f"  {index}: {status.parent}" for index, status in untracked)
        raise RuntimeError(f"[STOP] {phase}: untracked attempts require inspection\n{details}")

    pending = sorted(index for index, (state, _) in states.items() if state == "NOT_STARTED")
    if not pending:
        return latest

    size = min(chunk_size, len(pending))
    while True:
        indices = pending[:size]
        array = f"--array={brief(indices)}%{min(concurrency, len(indices))}"
        argv = [command[0], array, *command[1:]]
        receipt = {"state": "SUBMITTING", "indices": indices, "command": argv}
        attempts.append(receipt)
        write_journal(path, attempts)
        print(shlex.join(argv), flush=True)
        try:
            result = subprocess.run(argv, capture_output=True, text=True)
        except BaseException as error:
            receipt.update(state="SUBMISSION_UNCONFIRMED", error=str(error))
            write_journal(path, attempts)
            raise

        output = result.stdout.strip()
        job = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?", output)
        quota = "qosgrpsubmitjobslimit" in result.stderr.casefold()
        receipt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        if result.returncode == 0 and job:
            latest = job.group(1)
            receipt.update(state="SUBMITTED", job_id=latest)
            write_journal(path, attempts)
            print(f"{phase}: submitted {latest} for indices {brief(indices)}", flush=True)
            return latest

        if result.returncode != 0 and not output and DEFINITE_REJECTION.search(result.stderr):
            receipt["state"] = "REJECTED_QOS" if quota else "REJECTED"
            write_journal(path, attempts)
            if quota:
                if size > 1:
                    size //= 2
                    print(f"{phase}: QoS submit cap rejected {len(indices)} tasks; trying {size}", flush=True)
                    continue
                print(f"{phase}: QoS submit cap is full; retry after queue capacity frees up.", flush=True)
                return latest
            raise RuntimeError(f"[STOP] {phase}: Slurm rejected submission; see {path}\n"
                               f"{result.stderr.strip()}")

        receipt["state"] = "SUBMISSION_UNCONFIRMED"
        write_journal(path, attempts)
        raise RuntimeError(f"[STOP] {phase}: submission outcome unconfirmed; see {path}\n"
                           f"{result.stderr.strip()}")


def show(run, phase):
    """Print accepted arrays and the latest rejected or uncertain attempt."""
    path = journal_path(run, phase)
    attempts = read_journal(path)
    if not attempts:
        print(f"Slurm {phase}: no chunks submitted")
        return
    for attempt in attempts:
        if attempt["state"] == "SUBMITTED":
            print(f"Slurm {phase}: {attempt['job_id']} indices {brief(attempt['indices'])}")
    latest = attempts[-1]
    if latest["state"] != "SUBMITTED":
        print(f"Slurm {phase}: {latest['state']} for indices {brief(latest['indices'])}; {path}")
        details = latest.get("stderr", "").strip() or latest.get("error", "")
        if details:
            print(details)
