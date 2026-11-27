#!/usr/bin/env python3
"""Run every XCTest class of a built test bundle in its own process and record what each test did.

A Metal validation failure aborts the whole process, so one run of the suite under a validation layer
stops at the first violation and says nothing about the tests behind it. This tool runs class by class.
When a class dies it records the test that was running, drops every test that already has an outcome,
and runs the rest of the class again, until every test has one of:

    passed, failed, skipped, ABORT (the process died in it), HANG (no result in time), NOT-RUN

usage:
  validation_survey.py --bundle <path to .xctest> --tests <file from `swift test list`> --out <dir>
                       [--env KEY=VALUE ...] [--only <regex on class name>] [--timeout <seconds per run>]
                       [--expect <known-aborts file> --expect-env <environment name>]

  --expect      Run only the tests the file lists for --expect-env, and require each to end as the file
                records it: the same outcome, and a message that contains the recorded text.

Output: <out>/results.json, <out>/summary.txt (aborts grouped by message) and one log per class and attempt.

Exit status: 0 when no test ended as failed, ABORT, HANG or NOT-RUN; with --expect, 0 when every listed
test ended as recorded. 1 otherwise. 2 for a usage error.

The lines of a known-aborts file are `environment | Class/test | outcome | text the message contains`;
blank lines and lines that start with `#` are ignored.
"""
import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import time

CASE = re.compile(r"Test Case '-\[(\w+)\.(\w+) (\w+)\]' (started|passed|failed|skipped)")
ASSERTION = re.compile(r"failed assertion `(.*?)'", re.S)
FATAL = re.compile(r"(Fatal error: [^\n]*|Swift runtime failure: [^\n]*|\*\*\* Terminating app[^\n]*|Assertion failed: [^\n]*)")
BAD = ("failed", "ABORT", "HANG", "NOT-RUN")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--tests", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--only", default=None)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--expect", default=None)
    parser.add_argument("--expect-env", default=None)
    args = parser.parse_args()
    if (args.expect is None) != (args.expect_env is None):
        parser.error("--expect and --expect-env go together")
    return args


def find_runner():
    override = os.environ.get("XCTEST")
    if override:
        return override
    found = subprocess.run(["xcrun", "--find", "xctest"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    runner = found.stdout.decode().strip()
    if found.returncode != 0 or not runner:
        sys.exit("validation_survey: `xcrun --find xctest` found no runner; set XCTEST to its path")
    return runner


def load_known(path, environment):
    """{(class, test): (outcome, text)} for one environment of a known-aborts file."""
    known = {}
    for number, line in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split("|", 3)]
        if len(fields) != 4 or "/" not in fields[1]:
            sys.exit(f"validation_survey: {path}:{number}: expected `environment | Class/test | outcome | text`")
        if fields[0] != environment:
            continue
        cls, _, name = fields[1].partition("/")
        known[(cls, name)] = (fields[2], fields[3])
    return known


def load_tests(path, only, known):
    classes = collections.OrderedDict()
    for line in pathlib.Path(path).read_text().splitlines():
        match = re.fullmatch(r"(\w+)\.(\w+)/(\w+)", line.strip())
        if not match:
            continue
        module, cls, name = match.groups()
        if only and not re.search(only, cls):
            continue
        if known is not None and (cls, name) not in known:
            continue
        classes.setdefault((module, cls), []).append(name)
    return classes


def reason_for(output, returncode):
    found = ASSERTION.findall(output)
    if found:
        return " ".join(found[-1].split())
    fatal = FATAL.findall(output)
    if fatal:
        return " ".join(fatal[-1].split())
    return f"process ended with return code {returncode} and no message"


def run_class(runner, module, cls, names, bundle, env, timeout, log_dir):
    outcomes = {}
    remaining = list(names)
    attempt = 0
    while remaining:
        attempt += 1
        selector = ",".join(f"{module}.{cls}/{name}" for name in remaining)
        timed_out = False
        try:
            proc = subprocess.run([runner, "-XCTest", selector, bundle], env=env, timeout=timeout,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            output = proc.stdout.decode("utf-8", errors="replace")
            returncode = proc.returncode
        except subprocess.TimeoutExpired as expired:
            output = (expired.stdout or b"").decode("utf-8", errors="replace")
            returncode = None
            timed_out = True
        (log_dir / f"{cls}.attempt{attempt}.log").write_text(output)

        running = None
        progressed = False
        for _, case_cls, name, status in CASE.findall(output):
            if case_cls != cls:
                continue
            if status == "started":
                running = name
            else:
                outcomes[name] = {"status": status}
                progressed = True
                if running == name:
                    running = None
        completed = re.search(r"Executed \d+ tests?, with", output) is not None and running is None
        if completed and not timed_out and returncode in (0, 1):
            break
        if running is not None:
            outcomes[running] = {
                "status": "HANG" if timed_out else "ABORT",
                "reason": f"no result after {timeout} s" if timed_out else reason_for(output, returncode),
                "returncode": returncode,
            }
            progressed = True
        if not progressed:
            for name in remaining:
                outcomes[name] = {"status": "NOT-RUN", "reason": reason_for(output, returncode), "returncode": returncode}
            break
        remaining = [name for name in remaining if name not in outcomes]
    for name in names:
        outcomes.setdefault(name, {"status": "NOT-RUN", "reason": "the runner reported nothing for this test"})
    return outcomes


def check_expectations(results, known):
    """Lines describing every listed test that did not end as recorded."""
    problems = []
    seen = set()
    for cls, outcomes in results.items():
        for name, outcome in outcomes.items():
            seen.add((cls, name))
            want_status, want_text = known[(cls, name)]
            if outcome["status"] != want_status:
                problems.append(f"{cls}/{name}: recorded {want_status}, ended {outcome['status']}"
                                f" ({outcome.get('reason', 'no message')[:160]})")
            elif want_text and want_text not in outcome.get("reason", ""):
                problems.append(f"{cls}/{name}: ended {want_status} with another message: {outcome.get('reason', '')[:200]}")
    for cls, name in sorted(set(known) - seen):
        problems.append(f"{cls}/{name}: listed, but the bundle has no such test")
    return problems


def main():
    args = parse_args()
    out = pathlib.Path(args.out)
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION", "MTL_DEBUG_LAYER_ERROR_MODE"):
        env.pop(key, None)
    for pair in args.env:
        key, _, value = pair.partition("=")
        env[key] = value
    known = load_known(args.expect, args.expect_env) if args.expect else None
    classes = load_tests(args.tests, args.only, known)
    if not classes:
        sys.exit("validation_survey: no tests selected")
    runner = find_runner()

    results = {}
    began = time.time()
    for index, ((module, cls), names) in enumerate(classes.items(), 1):
        outcomes = run_class(runner, module, cls, names, args.bundle, env, args.timeout, log_dir)
        results[cls] = outcomes
        tally = collections.Counter(outcome["status"] for outcome in outcomes.values())
        print(f"[{index}/{len(classes)}] {cls}: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())), flush=True)
        for name, outcome in outcomes.items():
            if outcome["status"] in BAD:
                print(f"      {outcome['status']} {name}: {outcome.get('reason', '')[:200]}", flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    totals = collections.Counter(outcome["status"] for outcomes in results.values() for outcome in outcomes.values())
    by_reason = collections.defaultdict(list)
    for cls, outcomes in results.items():
        for name, outcome in outcomes.items():
            if outcome["status"] in ("ABORT", "HANG", "NOT-RUN"):
                by_reason[outcome.get("reason", "")].append(f"{cls}.{name}")
    lines = [f"environment: {' '.join(args.env) or '(none)'}", f"bundle: {pathlib.Path(args.bundle).name}",
             f"classes: {len(results)}  tests with an outcome: {sum(totals.values())}  wall: {time.time() - began:.0f} s",
             "totals: " + (", ".join(f"{k} {v}" for k, v in sorted(totals.items())) or "no tests"), ""]
    for reason, tests in sorted(by_reason.items(), key=lambda item: (-len(item[1]), item[0])):
        lines.append(f"{len(tests)} tests: {reason}")
        lines.extend(f"    {test}" for test in sorted(tests))
        lines.append("")
    failed = sorted(f"{cls}.{name}" for cls, outcomes in results.items()
                    for name, outcome in outcomes.items() if outcome["status"] == "failed")
    if failed:
        lines.append(f"{len(failed)} tests failed without ending the process:")
        lines.extend(f"    {test}" for test in failed)
        lines.append("")

    if known is not None:
        problems = check_expectations(results, known)
        lines.append(f"expected outcomes for `{args.expect_env}`: {len(known)} listed, {len(problems)} not as recorded")
        lines.extend(f"    {problem}" for problem in problems)
        verdict = 0 if not problems else 1
    else:
        verdict = 0 if not any(totals.get(status) for status in BAD) else 1

    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(verdict)


main()
