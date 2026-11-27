#!/bin/zsh
# Runs the test suite once per build and Metal validation environment, and writes one summary.
#
# usage: Scripts/run_validation_gate.sh <out-dir> [--builds sb-debug,sb-release,n-debug,n-release]
#                                                  [--envs normal,api,shader,both] [--filter <regex>]
#
# Builds   sb-debug    swift test                               (Swift Build; the two packaged metallibs)
#          sb-release  swift test -c release
#          n-debug     swift test --build-system native          (adds runtime compilation of the shaders)
#          n-release   swift test --build-system native -c release
# Envs     normal      no validation layer
#          api         MTL_DEBUG_LAYER=1
#          shader      MTL_SHADER_VALIDATION=1
#          both        MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1
#
# The default is every build with every environment, sixteen legs, each over the whole suite. With
# --filter a leg runs `swift test --filter <regex>` instead.
#
# A validation failure aborts the test process, so a leg that hits one stops there. The summary names
# the test it died in; Scripts/validation_survey.py finds every test that does.
#
# Tests listed for a leg's environment in Scripts/validation-known-aborts.txt are skipped in the leg's
# run. On a whole-suite leg they are then run on their own through validation_survey.py, and the leg
# passes only if each still ends as that file records.
#
# Output: <out-dir>/summary.txt and one log per leg. Exit status 0 only when every leg passed.
# docs/stability/METAL-VALIDATION-CONTRACT.md says how to read the summary.
set -u

SELF=${0:A}
usage() { sed -n '2,5p' "$SELF" | sed 's/^# \{0,1\}//' }

if (( $# < 1 )) || [[ $1 == -* ]]; then usage; exit 64; fi
OUT=$1; shift
typeset -a BUILDS ENVS
BUILDS=(sb-debug sb-release n-debug n-release)
ENVS=(normal api shader both)
FILTER=''
while (( $# )); do
  case $1 in
    --builds) BUILDS=(${(s:,:)2}); shift 2 ;;
    --envs) ENVS=(${(s:,:)2}); shift 2 ;;
    --filter) FILTER=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) print -u2 "run_validation_gate: unknown option $1"; usage >&2; exit 64 ;;
  esac
done

(( ${#BUILDS} && ${#ENVS} )) || { print -u2 "run_validation_gate: builds and environments must be nonempty"; exit 64; }
for build in $BUILDS; do
  case $build in sb-debug|sb-release|n-debug|n-release) ;; *) print -u2 "run_validation_gate: unknown build $build"; exit 64 ;; esac
done
for environment in $ENVS; do
  case $environment in normal|api|shader|both) ;; *) print -u2 "run_validation_gate: unknown environment $environment"; exit 64 ;; esac
done
# Leg labels describe the actual process environment, even when invoked from a validated shell.
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MTL_DEBUG_LAYER_ERROR_MODE

ROOT=${SELF:h:h}
cd "$ROOT" || exit 99
mkdir -p "$OUT" || exit 99
OUT=${OUT:A}
SUMMARY=$OUT/summary.txt
KNOWN=$ROOT/Scripts/validation-known-aborts.txt
: > "$SUMMARY"

build_args() {
  case $1 in
    sb-debug) ;;
    sb-release) print -- -c release ;;
    n-debug) print -- --build-system native ;;
    n-release) print -- --build-system native -c release ;;
    *) print -u2 "run_validation_gate: unknown build $1"; exit 64 ;;
  esac
}

env_assignments() {
  case $1 in
    normal) ;;
    api) print -- MTL_DEBUG_LAYER=1 ;;
    shader) print -- MTL_SHADER_VALIDATION=1 ;;
    both) print -- MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ;;
    *) print -u2 "run_validation_gate: unknown environment $1"; exit 64 ;;
  esac
}

# `Class/test` for every test the known-aborts file lists for one environment.
known_tests() {
  [[ -f $KNOWN ]] || return 0
  awk -F'|' -v want="$1" '
    /^[[:space:]]*#/ || NF < 4 { next }
    { gsub(/^[ \t]+|[ \t]+$/, "", $1); gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($1 == want) print $2 }
  ' "$KNOWN"
}

load_line() { uptime | sed -E 's/.*load averages?: /load /' }

typeset -a VERDICTS
FAILED=0

leg() {
  local build=$1 environment=$2
  local name=$build/$environment
  local -a swift_args assignments known skips command
  swift_args=(${=$(build_args $build)})
  assignments=(${=$(env_assignments $environment)})
  known=(${(f)"$(known_tests $environment)"})
  local listed
  for listed in $known; do skips+=(--skip "${listed}\$"); done
  command=(swift test $swift_args $skips)
  [[ -n $FILTER ]] && command+=(--filter $FILTER)

  local log=$OUT/$build.$environment.log raw=$OUT/$build.$environment.raw.log
  {
    print "=== $name"
    print "head: $(git rev-parse HEAD)   dirty paths: $(git status --porcelain | wc -l | tr -d ' ')"
    print "command: ${assignments:+$assignments }swift test $swift_args${FILTER:+ --filter '$FILTER'}${known:+   (skipping ${#known} known aborts)}"
    print "before: $(date -u +%FT%TZ)  $(load_line)"
    print "other test processes: $(pgrep -fl 'swift-build|swift-test|swiftpm-testing-helper|xctest' | grep -v "$ROOT" | cut -c1-110 | tr '\n' ';')"
  } >> "$SUMMARY"

  local began=$SECONDS
  env $assignments $command > "$raw" 2>&1
  local code=$?
  local wall=$(( SECONDS - began ))
  # Interleaved stdout/stderr may split UTF-8; test_log_cleanup_preserves_invalid_utf8_transcripts.
  LC_ALL=C sed -E $'s/\x1b\\[[0-9;]*m//g' "$raw" > "$log" && rm -f "$raw"

  # XCTest prints an `Executed` line after every class. Only the one that follows the closing line of
  # the whole run is the run's result; a run that died has none. XCTest closes the bundle's suite and
  # then the outermost one, on two lines; either counts, because SwiftPM writes its own warnings into the
  # same stream and one of them can land in the middle of the other line.
  local result=''
  if grep -a -q -E "Test Suite '([^']*\.xctest|All tests|Selected tests)' (passed|failed)" "$log"; then
    result=$(grep -a -o -E 'Executed [0-9]+ tests?, with ([0-9]+ tests? skipped and )?[0-9]+ failures? \([0-9]+ unexpected\) in [0-9.]+' "$log" | tail -1)
  fi
  local verdict=PASS
  [[ $code -eq 0 && -n $result ]] || verdict=FAIL
  [[ $result == 'Executed 0 tests'* ]] && verdict=FAIL
  {
    print "exit: $code   wall: ${wall} s"
    print "result: ${result:-no summary line: the run did not finish}"
    print "case lines: passed $(grep -a -c -E "Test Case .* passed" "$log"), failed $(grep -a -c -E "Test Case .* failed" "$log"), skipped $(grep -a -c -E "Test Case .* skipped" "$log"); expected-failure lines $(grep -a -c 'Expected failure in' "$log")"
    grep -a -E "Test Case .* (failed|skipped)" "$log" | sed -E "s/Test Case '-\[[A-Za-z]+\.//; s/ \([0-9.]+ seconds\)\.//" | sed 's/^/    /'
    grep -a -E 'failed assertion|unexpected signal code|Fatal error' "$log" | sed -E 's/^[0-9-]+ [0-9:.]+ xctest\[[0-9:]+\] //' | cut -c1-240 | sort | uniq -c | sed 's/^/    /'
  } >> "$SUMMARY"

  # A run that died: the last test that started and never reported.
  if [[ -z $result ]]; then
    local died
    died=$(awk '
      /Test Case .* started/ { split($0, parts, "\x27"); running = parts[2] }
      /Test Case .* (passed|failed|skipped)/ { running = "" }
      END { print running }
    ' "$log")
    print "died in: ${died:-not in a test (see the log)}" >> "$SUMMARY"
  fi

  # Known aborts: skipped above; on a whole-suite leg, check that each still ends as recorded.
  if (( ${#known} )); then
    if [[ -n $FILTER ]]; then
      print "known aborts: ${#known} skipped, not checked (filtered run)" >> "$SUMMARY"
    else
      local bin tests=$OUT/tests.$build.txt known_out=$OUT/$build.$environment.known
      local -a bundles survey_env
      bin=$(swift build --show-bin-path $swift_args 2>/dev/null)
      bundles=($bin/*.xctest(N))
      [[ -s $tests ]] || swift test list $swift_args > "$tests" 2>/dev/null
      local assignment
      for assignment in $assignments; do survey_env+=(--env $assignment); done
      if (( ${#bundles} == 1 )) && python3 Scripts/validation_survey.py --bundle $bundles[1] --tests "$tests" \
           --out "$known_out" $survey_env --expect "$KNOWN" --expect-env $environment > "$known_out.log" 2>&1; then
        print "known aborts: ${#known} listed, each ends as recorded" >> "$SUMMARY"
      else
        verdict=FAIL
        {
          print "known aborts: NOT as recorded"
          grep -a -E '^    |expected outcomes' "$known_out.log" | tail -14 | sed 's/^/    /'
        } >> "$SUMMARY"
      fi
    fi
  fi

  {
    print "after: $(date -u +%FT%TZ)  $(load_line)"
    print "verdict: $verdict"
    print
  } >> "$SUMMARY"
  VERDICTS+=("$verdict  $name  ${result:-did not finish}")
  [[ $verdict == PASS ]] || FAILED=1
}

for build in $BUILDS; do
  for environment in $ENVS; do
    leg $build $environment
  done
done

{
  print "=== legs"
  print -l -- $VERDICTS
} >> "$SUMMARY"
cat "$SUMMARY"
exit $FAILED
