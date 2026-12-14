# Entities vs net-8 comparison review

The original review covered `a1dd15b..4c6a5f9`. The three findings below were rechecked through `3f9c2122c`. When addressing one, update its status here with the fix commit and the regression check and result. Keep deferred decisions with their rationale.

### Fixed · High · Training failures can reach evaluation

The launcher starts both training arms in the background. Its bare `wait` discards their individual exit statuses. Bash returned zero in a check with two failing children. At the original revision this could report a successful run. Since `7f643aff3`, the launcher proceeds to evaluation after a trainer fails, leaving evaluation to discover missing outputs. Capture both PIDs, wait for each and identify the failed arm before invoking evaluation. Check each arm failing independently, including a timeout, and verify that evaluation runs only when both succeed. [Launcher](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/scripts/experiments/entities_compare_v1.sh#L40-L49)

Fix `f4a3e5844`: `run_arms` waits on each arm's PID, names every failed arm with its status, and returns nonzero unless both succeed; under `set -e` the script stops before evaluation. Check: `run_arms` sourced with stub arms. Both succeed: evaluation would run. net-8 fails, entities fails, both fail: each failed arm named, stopped before evaluation. Entities exceeds the deadline: named with status 124, stopped before evaluation. Result: all as expected.

### Fixed · High · Leaf cache eviction can panic during scoring

Inference computes the missing keys before testing capacity. When it clears the map, any current keys that were hits disappear. Only the original misses get inserted before the code indexes every requested key. Recompute the keys to populate after eviction. Exercise a capacity crossing with one hit and one miss in the same decision and compare the score with a cold-cache run. [Cache implementation](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/mtg-kernel/src/entities_net_v1.rs#L887-L905)

Fix `f4a3e5844`: `keys_to_fill` returns the misses, or, when they would overflow the capacity, every distinct key of the decision after the clear. Check: `cache_eviction_keeps_the_decisions_keys` warms the cache on a decision, lowers the capacity to its size, scores a decision with one changed leaf (hits and misses in the same blocks) and compares it bit for bit with an uncached run; it also asserts `keys_to_fill` on a crossing with one hit and one miss. Result: passes; fails with the old code. Run on the module compiled standalone; the kernel build and smoke run follow.

### Fixed · Medium · Worker count changes leaf dropout

The update seeds each chunk's dropout stream from the optimizer step and chunk index. Changing the worker count repartitions the groups, so the same trajectory can receive a different mask. Seed dropout by optimizer step and stable group ordinal. Compare per-group masks for an identical batch with one and several workers. Floating-point gradient reduction order is a separate source of variation. [Training update](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/mtg-kernel/src/expanded_deck_training_v1/e_learner_v1.rs#L495-L509)

Fix `f4a3e5844`: each group draws from its own stream, seeded by the Adam step and its ordinal in the batch (`gae_loss_gradient_scaled` takes the part's first ordinal). Check: `dropout_masks_do_not_depend_on_the_split` computes one batch of six groups at leaf dropout 0.5 whole and split 4 + 2, and requires the gradients to agree to 1e-5 of their scale (reduction order aside), while a different seed moves them by more than 1e-3. Result: passes; fails with the old per-chunk seeding. Run on the module compiled standalone.

The two Rust findings come from source inspection. Runtime regression checks and end-to-end training remain outstanding.

End to end (kernel build at the fixes plus `entities_init_v1 smoke` and the arm checks; prepared updates also needed their preparation telemetry in the receipt, fixed after `f4a3e5844`): the smoke run (two collect-update-resume rounds) passes, and each arm completes two iterations of its real nine-deck block-1 config through `native_expanded_training_run_v1` with 2 workers, so the per-group dropout runs across a split batch. The launcher check was repeated after the arms got separate worker counts (net-8 2, entities the rest), with the same results.

Later changes the findings' checks predate (each rechecked by the smoke run and two real iterations per arm, losses unchanged): training forwards pack 16 groups' graphs into one batch, Linears use `matrixmultiply`'s sgemm, and the entities update reads its saved learner rows instead of replaying them, so both arms run serial updates (preparation workers 1) and the entities gradient uses every core.

## Follow-up review through `2cc350372`

The three original fixes are present in the reviewed source. A fresh shell check confirmed that an entities-arm failure propagates from `run_arms`. The Rust regression and smoke results above are the implementer's runs.

### Fixed · High · Resumed evaluation can publish a partial panel

The evaluator treats an existing seat directory as complete and scores whatever episode files it contains. A deadline during collection can leave a partial directory. In a temporary-directory check using the real evaluator with checkpoint lookup stubbed, two existing seat directories containing one episode in total produced a successful report of one game and a 100% win rate. Validate the exact expected panel IDs for each seat before aggregation, recover incomplete collections, and publish the summary atomically. Regression check: interrupt one seat and verify a resumed run either completes all 1,944 unique cases or exits without publishing a result. [Evaluation loop](https://github.com/WillWroble/mtg-kernel/blob/2cc350372/python/tools/entities_compare_v1.py#L104-L124)

Fix `894ba47e2`: a seat is scored only from a `collection.json` with `complete: true` whose episode ids equal its panel's exactly; a seat directory without a receipt is set aside (`seat-S.incomplete-K`) and collected again; the report requires all 1,944 cases and is written to `--out` through a temporary file and a rename (the launcher no longer redirects stdout into it). Check, real evaluator with a stub collector and stubbed checkpoint chain: seat 0 interrupted after one episode: exit 1, no `eval.json`; resumed: the partial seat set aside, 1,944 games reported; your case, two seat directories holding one episode in total and no receipts: both set aside and collected, 1,944 games, not one; a complete receipt missing one case: exit with "not exactly its 972-case panel", no `eval.json`. Result: all as expected.

### Fixed · High · The pod deadline can expire without stopping work

The build and source initialization run outside the deadline wrapper. At the exact deadline, `left` also returns `0s`, which disables GNU timeout. With the clock fixed at the deadline, a short sleep completed successfully under the launcher's timeout expression. Apply one positive-duration deadline around the whole workflow, including setup, and reject a depleted budget before spawning work. Test expiry during setup and launch at exactly zero seconds. [Deadline and launch sequence](https://github.com/WillWroble/mtg-kernel/blob/2cc350372/scripts/experiments/entities_compare_v1.sh#L44-L70)

Fix `894ba47e2`: `main` reruns the script's whole workflow (build, sources, arms, evaluation) under one `run_with_deadline`, which refuses a duration that is not positive before starting anything and otherwise runs `timeout --kill-after=60`; timeout signals its process group, so background arms end with it. `stop_pod` runs in `main`, outside the timed process, on every exit. Check, with a copy of the script whose workflow is a setup step that sleeps with a background child, and a logging `runpodctl`: budget 0.001 h: exit 124 after 4 s, the background child dead (state Z, not reaped by this container's init; `kill -0` alone reported it alive), the pod stop logged; budgets 0, 0.0 and -1: refused with exit 2, the workflow never started, the pod stop logged; `run_with_deadline 0s` directly: refused. Result: all as expected.

### Fixed · Medium · Existing block configs can prevent an entities run from resuming

The comparison previously wrote the collection worker count into `preparation_workers`. It now writes 1 only for new configs. An unfinished entities block created with multiple workers keeps its old config on retry, while the new updater explicitly rejects prepared updates. Detect this before collection and offer a supported restart from the last completed block with a fresh config and output directory. Test with an unfinished pre-change block configured for two preparation workers. [Config reuse](https://github.com/WillWroble/mtg-kernel/blob/2cc350372/python/tools/entities_compare_v1.py#L73-L84) · [Update validation](https://github.com/WillWroble/mtg-kernel/blob/2cc350372/mtg-kernel/src/expanded_deck_training_v1/e_learner_v1.rs#L429-L436)

Fix `894ba47e2`: before collecting an unfinished block, `run` reads its existing config; if it asks for prepared updates (`preparation_workers` other than 1), the config and the block's output directory are set aside (`.stale-K`) and the block restarts from its starting checkpoint with a fresh config. Finished blocks are kept. Check, with a stub native driver: an unfinished block-1 config with two preparation workers and a partial output directory: the restart is logged, both set aside, and the driver ran the fresh config with one preparation worker. Result: as expected. No pod run predates the change, so no real run was affected.

## Follow-up review through `6692ad5c6`

Confirmed in source that `894ba47e2` checks the complete seat ID list before atomic report publication, sets aside incompatible unfinished configs, and wraps the inner workflow in a deadline. A fresh stubbed shell check confirmed zero seconds exits 2. The implementer's regression results above cover the original cases.

### Fixed · High · Bootstrap can leave a billed pod running

The new pod entry point installs Rust and clones, fetches and checks out the repository before the inner launcher arms its deadline and exit trap. A failed fetch (for example an unavailable commit) exits without attempting to stop the pod. A stalled install or clone can consume the whole lease before the timer starts. Arm the stop guard and one absolute deadline at pod entry, then pass the remaining budget into the launcher. With a fake stop command, test a failed fetch and a stalled setup step. [Bootstrap](https://github.com/WillWroble/mtg-kernel/blob/6692ad5c6/scripts/experiments/entities_compare_v1_pod.sh#L17-L29)

Fix `9eb5d5f50`: the bootstrap sources the shared stop routine and arms its EXIT trap and one absolute deadline before any setup; install, clone, fetch and checkout run under `timeout` with `set -euo pipefail` inside; the launcher gets the remaining budget, and a budget that is not positive is refused. Optional `GRACE` waits before stopping a failed pod, so its log can be read. Check, with stub `curl`, `git`, `cargo` and a logging `runpodctl`: a failed fetch (git exit 128): exit 128, one stop; the same with `GRACE=2`: the grace notice logged, then one stop; a stalled fetch under a 3.6 s budget: exit 124 after 3 s, no surviving processes, one stop; budget 0: exit 2, one stop. Result: as expected. The stub check first passed vacuously (the stub never matched `git -C … fetch`) and exposed that `setup` ignored a failed fetch, fixed by the `set -e` above.

### Fixed · High · Failed pod shutdown is silently reported as successful

With stubbed commands returning 1 from runpodctl and 22 from curl, the real `stop_pod` returned 0. The API fallback also accepts an HTTP 200 response carrying GraphQL errors. Bound the stop attempts, validate the returned pod ID, and surface an explicit shutdown failure in the log and launcher status when both methods fail. Test rejected requests and a 200 response containing only errors. [Stop routine](https://github.com/WillWroble/mtg-kernel/blob/6692ad5c6/scripts/experiments/entities_compare_v1.sh#L17-L29)

Fix `9eb5d5f50`: `scripts/experiments/runpod_stop_v1.sh` (shared by launcher and bootstrap) makes three rounds of `runpodctl` and the API, each under a 60 s timeout, and succeeds only when `runpodctl` exits 0 or the response contains `"podStop":{"id":"<this pod>"}`; otherwise it logs `SHUTDOWN FAILED` and returns 1, and the launcher's and bootstrap's exit traps turn a successful run into status 3. Check: runpodctl 1 with curl 22, and runpodctl 1 with a 200 response carrying only GraphQL errors: `SHUTDOWN FAILED`, status 1; runpodctl 1 with a response naming the pod: 0; runpodctl 0: 0. Result: as expected.

### Fixed · Medium · Evaluation can reuse a complete seat from a different checkpoint

On a rerun, seat validation compares episode IDs. These IDs are the same across checkpoint pairs. Reusing an evaluation directory after replacing a training checkpoint can therefore score old games, or combine one old seat with one newly collected seat. Validate the saved collection's learner and opponent pins against the requested pair before reuse. Test two distinct checkpoint pairs with identical panel IDs and verify both reported seats belong to the second pair. [Seat reuse](https://github.com/WillWroble/mtg-kernel/blob/6692ad5c6/python/tools/entities_compare_v1.py#L123-L139)

Fix `9eb5d5f50`: a complete seat is reused only if its receipt's `source` equals the requested learner and every game's `episode.opponent` equals the requested opponent (both recorded by real collections, checked on a local smoke collection); otherwise it is set aside (`.other-pair-K`) and collected again, and the final validation repeats the check. Check, stub collector recording both: evaluate pair A, replace both arms' final checkpoints with pair B (same panel ids), evaluate again: both seats set aside, and both reported seats' learner and opponents are pair B's. Result: as expected.

## Follow-up review through `1a9179f5c`

Source inspection confirms that seat reuse now checks both model sources and that the installed shutdown helper reports exhausted stop attempts. The bootstrap puts checkout under a timer, but two paths still leave the pod unprotected. The shell checks below used no live pod. The GPU finding is from source inspection.

### Fixed · High · Failure to download the shutdown helper leaves the pod running

The bootstrap sources a curl process substitution before installing the exit trap. Bash returned success for `source <(exit 22)` and left the function undefined. A failed helper download can therefore allow setup to proceed and leave the trap unable to stop the pod. Provide a shutdown path in the bootstrap itself before network access. Test a failed helper download and assert that setup is skipped and the fallback stop is attempted. [Bootstrap lines 25–38](https://github.com/WillWroble/mtg-kernel/blob/1a9179f5c/scripts/experiments/entities_compare_v1_pod.sh#L25-L38)

Fix `416f90417`: the bootstrap defines a minimal `stop_pod` (runpodctl, bounded to 60 s) and installs the exit trap before any network access, then fetches the full helper into a variable (`helper=$(curl ...)`, which fails under `set -e`) and evals it. Check, bootstrap with stub `runpodctl` and `git` recording calls: a commit whose helper URL returns 404 exits 22, makes no `git` call, and calls `runpodctl stop pod`. Result: as expected.

### Fixed · High · Zero remaining seconds disables the setup deadline

The bootstrap rounds the absolute deadline to integer seconds and passes the remainder directly to GNU timeout. A positive subsecond budget such as 0.0001 hours can produce zero remaining seconds. A shell check confirmed that a child sleep runs to completion under `timeout 0s`. Capture the remaining seconds once and require a positive value before spawning setup. Test that setup never starts and the exit trap runs when rounding consumes the budget. [Bootstrap lines 39–58](https://github.com/WillWroble/mtg-kernel/blob/1a9179f5c/scripts/experiments/entities_compare_v1_pod.sh#L39-L58)

Fix `416f90417`: the remaining seconds are captured once, and setup starts only if they are positive; otherwise the bootstrap exits 2 through the trap. Check, same stubs: `MAX_HOURS=0.0001` logs `no time left for setup`, exits 2, makes no `git` call, and calls `runpodctl stop pod`. Result: as expected.

### Fixed · High · Failed GPU checkpoint publication can advance Adam twice on retry

The server mutates the cached input model and optimizer before writing and renaming the next checkpoint. If the volume fills or rename fails, the original SHA still points to advanced weights and moments. A retry against that SHA can silently take a second step. Evict the input state on any failure after mutation or train a private copy and install it after publication. Inject a write failure after the optimizer step, reload the original container, and compare the retry with one clean update. [Server update lines 218–230](https://github.com/WillWroble/mtg-kernel/blob/1a9179f5c/python/tools/entities_gpu_v1/server.py#L218-L230)

Fix `416f90417`: `train` runs the update under the model lock and, on any failure, drops the input state, so a retry must reload the named container. Check, `server_check.py` (CPU): a train whose output directory does not exist returns an error and the state is no longer held; after reloading, the retry writes step 1, and its parameters and moments match a separate clean update from the same container. Result: all checks pass; against the old server both new checks fail. On CUDA the gradients are not bit-reproducible and Adam's first step is about lr times the gradient's sign, so the check is now: both are step 1, no parameter moved more than lr, and the moments match to float tolerance.

### Fixed · Medium · The launcher leaves the GPU server running after training

The workflow backgrounds the server without retaining its PID or installing cleanup. On normal completion or an arm failure, a retained pod or local machine can keep the process and its GPU allocations. A rerun unlinks the old socket before starting another server. Capture the PID and terminate and reap it on workflow exit. Test successful and failed arms with a stub server and confirm the child exits in both cases. [Launcher lines 104–129](https://github.com/WillWroble/mtg-kernel/blob/1a9179f5c/scripts/experiments/entities_compare_v1.sh#L104-L129)

Fix `416f90417`: the workflow keeps the server's PID and its exit trap kills and reaps it, keeping the workflow's status. Check, workflow with stub cargo, server check, server (binds the socket and sleeps) and arm: with the arm exiting 0 and 1, the launcher exits 0 and 1 and no server is left; without the fix one is left. Result: as expected.

## Follow-up review through `3f11eedb9e`

Confirmed in source that the bootstrap installs a fallback before fetching the helper and rejects an exhausted setup budget. GPU training evicts the input SHA on an exception, and the workflow now retains the server PID for cleanup. Local scoring still loads the named container before remote training. The implementer's runtime results are recorded above. This pass used source inspection and a shell check.

### Fixed · Medium · Resume compares the checkout with the saved plan even when a different binary is selected

The public `--binary` argument can point to a build from another checkout. If the selected binary and saved plan are both from A while the Python checkout is at B, the wrapper archives a compatible partial block and starts it over. Conversely, rebuilding from changed tracked sources at the same HEAD passes the wrapper check but fails the driver's full manifest comparison. Use the selected executable's embedded commit and tracked-tree digest for this decision, or let the driver report a specific incompatibility before archiving. Check both a compatible external binary and a same-HEAD build with a different tree. [Wrapper](https://github.com/WillWroble/mtg-kernel/blob/3f11eedb9e/python/tools/entities_compare_v1.py#L100-L123) · [Native manifest comparison](https://github.com/WillWroble/mtg-kernel/blob/3f11eedb9e/mtg-kernel/src/native_expanded_training_run_v1.rs#L2127-L2155)

Fix `d6ec2485e`: the wrapper no longer compares commits. It runs the selected driver, passes its stderr through, and restarts the block (config and run set aside) only if the driver itself refuses with `resume plan or implementation differs`, the driver's full manifest check; a fresh run that is refused again fails. The prepared-updates and worker-count restarts stay. Check, stub driver that records its build in `run.json` and refuses another: an unfinished block from build A resumed by a build-A binary ran with no restart; with a build-B binary (same HEAD, other tree) it was refused, set aside and run fresh; a driver refusing every run exited 1 after one restart. Result: as expected.

### Fixed · Medium · GPU cleanup masks the workflow status when the server has already exited

The new exit trap runs under `set -e`. If the server has exited, `kill` fails and the trap exits before restoring the saved status. With an already-exited child and workflow status 42, the launcher's trap returned 1 in a shell check. Handle the absent PID as part of cleanup, then propagate the original workflow status. Add the already-dead server case to the launcher checks. [Exit trap](https://github.com/WillWroble/mtg-kernel/blob/3f11eedb9e/scripts/experiments/entities_compare_v1.sh#L110-L115)

Fix `d6ec2485e`: the trap's `kill` is `|| true` too, so an exited server leaves the saved status. Check, the launcher stubs with a server that binds the socket and exits at once: arm exiting 0 and 1 gives launcher 0 and 1; with the previous trap, 1 and 1. Result: as expected.

## Follow-up review through `49ecc84513`

Both findings from the preceding review are resolved in `d6ec2485e2`. Source inspection confirms the selected driver now checks its own saved manifest. A resume refusal triggers one fresh attempt, while other driver failures propagate. The GPU cleanup trap now preserves the workflow status even when the server has already exited. The runtime checks recorded above are the implementer’s. No new findings in this diff.

## Follow-up review through `7b20058608`

All 11 tests in `test_nine_deck_baseline_v1.py` passed, including the block-21 schedule check. Source review of the milestone launcher found two issues.

### Fixed · High · A milestone report can describe an obsolete checkpoint pair

The launcher skips evaluation whenever the milestone report has nonzero size. If either arm's checkpoint is replaced under the same root, the report from the previous pair survives and the evaluator never reaches its existing pair checks. Invoke the evaluator for each milestone and reuse validated seat collections, or store and verify both checkpoint pins before skipping. Test replacing one checkpoint while retaining the report and seat directories. [Milestone evaluation](https://github.com/WillWroble/mtg-kernel/blob/7b20058608/scripts/experiments/entities_compare_v1.sh#L132-L140)

### Fixed · Medium · Starting the next milestone erases the previous training logs

Each call to `run_arms` truncates both arm logs. With two or more evaluation milestones, the second launch erases the first milestone's training and restart diagnostics during the same invocation. Append a milestone heading and output, or use a distinct log per arm and milestone. Check that messages from two successive milestones are both retained. [Log redirection](https://github.com/WillWroble/mtg-kernel/blob/7b20058608/scripts/experiments/entities_compare_v1.sh#L56-L60) · [Milestone loop](https://github.com/WillWroble/mtg-kernel/blob/7b20058608/scripts/experiments/entities_compare_v1.sh#L132-L135)

Fix `d38b96cc5`: the launcher runs the evaluator at every milestone, with no skip on an existing report, so the evaluator's checks decide. Seat collections of the same checkpoint pair are reused, and a seat of any other pair is set aside and collected again (`same_pair`, unchanged). Each arm's log is appended under a heading per milestone launch instead of being truncated. Check: launcher stubs (cargo, and python3 recording each call and writing the report), 40 blocks with `EVAL_EVERY=20`, run twice. Both passes call the evaluator for blocks 20 and 40, so the rerun reaches the pair checks with both reports present, and each arm log keeps all four milestone outputs. `EVAL_EVERY=15` with 40 blocks exits 2 before training. Result: as expected. The live pod (`n2a27n5rpnrq5z`) still runs `7b20058608`. It is not restarted for this; the fixes apply at its next launch.


## Follow-up review through `e6e1c371b0`

Confirmed both milestone fixes in source. Each milestone invokes evaluation so the checkpoint-pair checks run, and both arm logs append. The checks below exercised shell behavior locally and inspected the generated-config and native-validation paths. No pod or GPU was used.

### Fixed · High · A fractional pod lease can disable the experiment deadline

The new GPU pod script strips the fractional part of MAX_HOURS before computing seconds. With 0.5 hours, its expression produced a zero-second budget and GNU timeout let a child sleep to completion. A long-running stage launched in that second can run indefinitely. Convert hours to seconds before rounding, reject depleted budgets before spawning, and use a bounded kill grace for a stage that ignores TERM. Test a half-hour lease and a subsecond lease with a fixed clock. [Deadline calculation and use](https://github.com/WillWroble/mtg-kernel/blob/e6e1c371b0/scripts/experiments/entities_gpu_v1_pod.sh#L36)

### Fixed · Medium · A failed experiment stage reports a successful pod command

The launcher saves the stage status and waits for the log-reading window, then falls through with the wait's status. In a shell check a failed child followed by the same end-of-script logic returned zero. Explicitly exit with the saved status after the wait so the shutdown trap runs and the caller sees the failure. Check both an ordinary stage error and timeout status 124. [Pod command exit](https://github.com/WillWroble/mtg-kernel/blob/e6e1c371b0/scripts/experiments/entities_gpu_v1_pod.sh#L102-L106)

### Fixed · Medium · Wide net-8 configs can fail native validation

The CLI offers net-8, but a merge of 16 with serial preparation emits a 1,280 MiB trajectory bound. The native validator permits a nondefault serial bound only for the entities learner. Generate a supported net-8 config or reject this combination before writing it. Test both arms with merge 16 against the native validation rules. [Config generator](https://github.com/WillWroble/mtg-kernel/blob/e6e1c371b0/python/tools/entities_gpu_v1/wide_v1.py#L27-L46) · [Native validation](https://github.com/WillWroble/mtg-kernel/blob/e6e1c371b0/mtg-kernel/src/native_expanded_training_run_v1.rs#L734-L744)

Fix `4d8eccf23`, for all three findings:

- **Lease:** the GPU pod script converts fractional hours to seconds before rounding, the same way the comparison pod script does. A lease with no whole second left is refused before anything starts. The work runs under `timeout --kill-after=60`.
- **Exit status:** after the reading window, the script exits with the saved work status, so the trap still stops the pod and the caller sees the failure.
- **Wide configs:** `wide_v1.py` no longer takes `--arm`; it writes entities configs only, and its docstring says why.

Check: the pod script with a fixed clock (a `date` stub at 1,000,000 s) and stubbed `timeout` and `sleep`.

| Lease | Stage status | Result |
|---|---|---|
| 0.5 h | 1 | `timeout --kill-after=60 1800`, read window `sleep 1800`, exit 1 |
| 0.5 h | 124 | the same, exit 124 |
| 0.5 h | 0 | exit 0 |
| 0.0001 h | — | exit 2, "no time left", no `timeout` call |
| 0 h | — | exit 2, "must be positive" |

`wide_v1.py --arm net8` is rejected by the argument parser. Merge 16 for entities writes one preparation worker and a 1,280 MiB bound, which the native validator admits for entities sources (`e6e1c371b0`). Its unit test runs on the GPU pod (`entities_gpu_v1_pod.sh` stage `unit`). Result: as expected.


## Follow-up review through `169ac598a5`

Confirmed in source that fractional hours are converted to seconds, the launcher reports failure if any stage fails, and the wide CLI selects the entities arm. The native driver now passes a raised serial entities bound through the prepared command and the learner accepts its single worker. The following deadline case remains open.

### Fixed · High · The checked lease can expire between the check and launch

The script reads the clock twice. With a stub clock showing one second left at the guard and zero at the timeout invocation, a stub workload printed `child-started` and the launcher exited 0. GNU timeout interprets that second reading as unlimited, including when a kill grace is supplied. Capture the remaining seconds immediately before launch, check that value, and pass the same value to timeout. Exercise a clock tick between validation and launch. [Guard](https://github.com/WillWroble/mtg-kernel/blob/169ac598a5/scripts/experiments/entities_gpu_v1_pod.sh#L43-L46) · [Launch](https://github.com/WillWroble/mtg-kernel/blob/169ac598a5/scripts/experiments/entities_gpu_v1_pod.sh#L123-L127)

### Fixed · Medium · A failed wide stage leaves its GPU server running during later stages

The stage subshell exits on a failed timed run before reaching its final kill. The parent now continues to the next stage. For a requested sequence such as `wide bench`, the orphaned server can retain GPU memory during the benchmark and distort the result or cause an out-of-memory failure. Install an exit trap in the wide stage immediately after spawning the server, terminate and reap the PID, and preserve the stage status. Test a failing wide run followed by a stage that checks the PID is gone. [Server lifetime](https://github.com/WillWroble/mtg-kernel/blob/169ac598a5/scripts/experiments/entities_gpu_v1_pod.sh#L86-L92) · [Stage loop](https://github.com/WillWroble/mtg-kernel/blob/169ac598a5/scripts/experiments/entities_gpu_v1_pod.sh#L109-L120)

Fix `72a97f7fa`, for both findings:

- **Lease:** the script reads the clock once, immediately before launch. It checks that one budget and passes the same value to `timeout`, so the check and the limit can't disagree.
- **Server:** the wide stage installs an EXIT trap right after spawning its server. The trap kills and reaps the server's PID, which is fixed into the trap string, since the stage's locals are gone by the time it runs. The trap keeps the stage's status.
- **Log line:** the script's own exit trap now logs the real status. It logged `exit 0`, because `$(date)` reset `$?` first.

Checks, with stubs: a `date` stub whose clock advances one second per reading, stub `sleep`, `git`, `cargo` and `python3`, and a fake repository whose native run fails.

| Case | Result |
|---|---|
| 0.0003 h lease, clock ticks to zero before the launch reading | exit 2 "no time left"; no stage, no `timeout` |
| `wide unit`, wide's run fails | wide fails with 1; when `unit` starts (its stub checks with `pgrep`) the server is gone; script exits 1, log says `exit 1`; no stub server left afterwards |
| Same, previous script | `unit` saw the server still running |
| `unit` alone, passing | exit 0 |

Result: as expected.


## Follow-up review through `c26f062aab`

Confirmed in source that the pod launcher passes the checked budget directly to timeout and that the wide-stage exit trap terminates and reaps its server. The launcher passed Bash syntax checking. This pass traced the new Rust-to-Python scoring path in source. PyTorch was unavailable in the review environment.

### Fixed · Medium · Packed scores bypass the server's configured batch limit

The Rust collector can pack 1,024 graphs per request. The server applies `--max-batch` to the older single-score queue, but its new `score_batch` handler sends the entire request through one forward pass. A server configured for smaller GPU memory can exceed its limit and fail collection. Split packed requests into forwards within the configured limit and concatenate outputs in request order. Check a three-graph request with a limit of two and assert both the largest forward size and output order. [Client limit](https://github.com/WillWroble/mtg-kernel/blob/c26f062aab/mtg-kernel/src/entities_remote_v1.rs#L40-L45) · [Server dispatch](https://github.com/WillWroble/mtg-kernel/blob/c26f062aab/python/tools/entities_gpu_v1/server.py#L348-L375)

### Fixed · Medium · Thread timing now chooses the scoring backend for a seeded decision

With remote scoring enabled, a process-wide counter decides whether each decision runs on CPU or GPU. Identical seeded inputs can cross the threshold differently as unrelated game threads enter or finish. The parity check allows numerical differences, so even recorded values can vary, and close action probabilities can change a sampled trajectory. For reproducible collection, select a fixed scoring backend per run or episode and record it. Keep adaptive routing explicit for throughput measurements. Test the same seeded episode with background scoring load below and above the threshold. [Scoring dispatch](https://github.com/WillWroble/mtg-kernel/blob/c26f062aab/mtg-kernel/src/entities_net_v1.rs#L816-L827) · [Parity criterion](https://github.com/WillWroble/mtg-kernel/blob/c26f062aab/python/tools/entities_gpu_v1/parity_check.py#L32-L43)

Fix `402c41faa`, for both findings:

- **Batch limit:** `score_batch` splits a packed request into forwards of at most `--max-batch` graphs and concatenates their outputs in request order. Check (`server_check.py`, CPU): three graphs with a limit of two give forwards of sizes `[2, 1]` (recorded by a pre-forward hook), and the logits and values match a direct forward in order.
- **Scoring backend:** routing scores by load is now opt-in. With remote scoring on and `MTG_ENTITIES_REMOTE_MIN` unset, which is the default, every score goes to the server, whatever the other threads are doing. The `ActiveV1` guard reports busy unconditionally then, so the load test you asked for has nothing to vary in that mode. Only with the variable set does the CPU take scores while fewer than N are in flight. The module documentation says that mode is for throughput measurements only.
- **Recording:** the GPU pod's wide stage runs pure GPU, plus one explicitly labelled `gpu-160-hybrid` run with the variable set. Each run's scoring environment is recorded in `wide.jsonl` (stub check: four runs, each with its exact variables).
- **Not claimed:** GPU scoring is not bit-reproducible even with a fixed backend, because CUDA scatter-adds are unordered and batch composition varies with timing. A seeded GPU episode is reproducible in distribution, not bitwise.

The full server check passes: 11 checks. The Rust library type-checks.


## Follow-up review through `fc4c45d306`

Confirmed in source that packed scores now honor the server batch limit and that remote scoring defaults to a fixed GPU backend when enabled. Adaptive fallback requires an explicit threshold.

### Fixed · High · Resuming silently ignores a changed learning rate or merge size

With the native driver stubbed, I created an unfinished block with merge 16 and learning rate 0.0004, then requested merge 8 and 0.0002 in the same directory. The wrapper passed the original 160-game iterations and 0.0004 rate to the driver. Its compatibility check compares worker counts and memory bounds, so the native manifest only sees the old config. Compare the requested effective recipe with the saved block before reuse and explicitly report a mismatch. Test each setting changing independently. [Resume logic](https://github.com/WillWroble/mtg-kernel/blob/fc4c45d306/python/tools/entities_compare_v1.py#L155-L180)

### Fixed · Medium · The first net-8 update can fail on a batch without edges or action references

The batched forward skips the corresponding encoder when that feature set is empty throughout the batch. Its gradients remain None, so PyTorch Adam skips those parameters and does not initialize their moments on the first step. Checkpoint serialization then indexes every parameter's state for exp_avg and exp_avg_sq. Supply zero gradients where the native dense optimizer expects them and test a first update with no edges or references, followed by a resumed update that uses both. Check parameter and moment parity in both steps. This finding is from source inspection. [Optional encoders](https://github.com/WillWroble/mtg-kernel/blob/fc4c45d306/python/tools/entities_gpu_v1/net8.py#L134-L147) · [Optimizer and serialization](https://github.com/WillWroble/mtg-kernel/blob/fc4c45d306/python/tools/entities_gpu_v1/server.py#L408-L435)

Fix `cd8b1c512`, for both findings:

- **Recipe on resume:** the wrapper builds the config this invocation's recipe would write: workers, bounds, merge, learning rate and source. It restarts an unfinished block whose saved config differs at all, reporting `"restart": "changed config"`, so the compatibility check no longer depends on a list of fields.

  Check, with a stub native driver: an unfinished block written with merge 16, rate 4e-4, 160 workers, one preparation worker and a 4096 MiB bound. Re-requesting each setting changed alone restarts it:

  | Changed setting | Result |
  |---|---|
  | merge 8 | restart |
  | rate 2e-4 | restart |
  | 80 workers | restart |
  | 8 preparation workers | restart |
  | 2048 MiB bound | restart |
  | a prepared-tensor bound | restart |
  | nothing | no restart |

- **First net-8 update without edges or refs:** before the Adam step, `net8_train` gives every parameter a gradient, zero where unused. Unused encoders get their moments created on the first step and decayed afterwards, as in the dense Rust Adam.

  Check (`net8_check.py`): a first update (step 0, zero moments) whose six decisions have no edges and no action refs, then a resumed update with both. Every parameter and both moments match the dense reference after each step. With the previous `server.py` the same check fails.

Result: as expected. The full net-8 check passes: 8 checks.


## Follow-up review through `d0861387d8`

Confirmed both preceding fixes in source. Resume compares the full requested block config with the saved one, and net-8 supplies zero gradients for unused parameters before Adam steps.

### Fixed · High · Net-8 scoring cannot recover an evicted checkpoint

The Rust client remembers every uploaded hash for the process lifetime, while the Python server retains only eight states. I exercised the server's Model cache with nine distinct entries and confirmed that looking up the first raises “server does not hold state”. Returning to that checkpoint, even with a new policy slot, skips upload and fails scoring. Reload the named parameters on a cache miss and retry the score once. Test revisiting a checkpoint after nine loads through the Rust client. [Upload decision](https://github.com/WillWroble/mtg-kernel/blob/d0861387d8/mtg-kernel/src/net8_remote_v1.rs#L56-L67) · [Server eviction](https://github.com/WillWroble/mtg-kernel/blob/d0861387d8/python/tools/entities_gpu_v1/server.py#L219-L248)

### Fixed · Medium · CPU teacher updates can be recorded as GPU updates

Setting MTG_NET8_SERVER for scoring changes the backend label on the shared update receipt. The soft-target teacher path, for example, still calls its CPU training routine before the remote-training branch is reached. Its receipt then attributes the optimizer step to PyTorch GPU. Set the label from the branch that actually performed the update. Test a CPU teacher update and a plain remote GAE update with the same server environment and assert their distinct backend labels. [CPU teacher dispatch](https://github.com/WillWroble/mtg-kernel/blob/d0861387d8/mtg-kernel/src/expanded_deck_training_v1.rs#L7570-L7588) · [Receipt construction](https://github.com/WillWroble/mtg-kernel/blob/d0861387d8/mtg-kernel/src/expanded_deck_training_v1.rs#L8112-L8116)

Fix `a57877847`, for both findings:

- **Evicted net-8:** when a score fails with the server's refusal, "server does not hold state", the Rust client (`collector_score_v1`) sends the net's parameters again, even though this process sent them before, then scores once more. Check (`net8_check.py`, against the server): after nine further net-8 loads, scoring the first returns that refusal; once it is sent again, it scores 4 decisions. The Rust retry is type-checked only: the Rust test build does not fit this session's memory.
- **Backend label:** the update receipt takes its backend from the branch that ran. `trained_remotely` is set only by the remote GAE arm; every other branch, CPU teacher updates included, keeps `native-cpu-sequential` with or without `MTG_NET8_SERVER`. Validation accepts the remote label only on a receipt that names it, in a process with the server configured. The environment now only admits the raised bound. This is a source change, type-checked; I could not run a Rust test of a teacher update under the server environment here.

## Follow-up review through `1e46f4ec6a`

Checked the evaluation CLI with checkpoint lookup and collection stubbed. Entities block 7 defaults to net-8 block 7 in `eval-block-07`. An explicit opponent block 2 selects net-8 block 2 in `eval-e07-n02`.

### Fixed · Medium · An explicit opponent block of zero silently selects a different checkpoint

With `--blocks 7 --opponent-blocks 0`, the same check selected net-8 block 7 and the ordinary milestone directory. The integer parser accepts zero and the truth-value fallback treats it as an omitted argument. Reject nonpositive checkpoint block numbers before lookup and apply the default only when the argument is absent. Cover omitted, positive, zero, and negative values and verify invalid requests never start collection. [Checkpoint selection](https://github.com/WillWroble/mtg-kernel/blob/1e46f4ec6a/python/tools/entities_compare_v1.py#L234-L243)

Fix (this merge commit): net-8's block defaults to the entities block only when `--opponent-blocks` is absent. A block number below 1, for either net, exits before any checkpoint lookup or collection.

Check, with lookup and collection stubbed, `--blocks 7`:

| `--opponent-blocks` | Result |
|---|---|
| omitted | net-8 block 7, `eval-block-07` |
| 2 | net-8 block 2, `eval-e07-n02` |
| 0 | refused: "must be positive", no lookups |
| -3 | refused: "must be positive", no lookups |

Result: as expected.


## Follow-up review through `54fab478f8`

Confirmed with stubbed checkpoint lookup and collection that opponent blocks 0 and −1 are rejected before lookup, and that entities block 7 against entities block 2 uses `eval-e07-e02`. Source inspection confirms the receipt now follows the optimizer branch and an evicted net-8 hash triggers one reload and score retry.

### Fixed · Medium · One evicted batch can trigger a checkpoint upload per scoring thread

The batch scorer returns the same missing-state error to every job in a failed batch. Each caller invokes `held_v1(..., true)`, serializes and hashes the parameters, then unconditionally uploads them under the process-wide lock. With 160 callers missing the same checkpoint, this can mean 160 serialized uploads even though the first restored it. Coalesce recovery per server and hash, or retry once for the whole failed batch. With concurrent requests for an evicted state, count the uploads and verify every caller receives its score. The existing eviction check covers one reload. This finding is from source inspection. [Upload lock](https://github.com/WillWroble/mtg-kernel/blob/54fab478f8/mtg-kernel/src/net8_remote_v1.rs#L63-L75) · [Per-caller retry](https://github.com/WillWroble/mtg-kernel/blob/54fab478f8/mtg-kernel/src/net8_remote_v1.rs#L144-L155)

Fix `8872ff0fa`: a resend now asks the server whether it holds the net, under the process-wide upload lock, and uploads only if not. When a refused batch sends all its scorers to resend, the first to take the lock uploads and the others find the net held. Each then scores once more, so every caller still gets its score. The upload count per eviction is one. That follows from the lock ordering and is type-checked; this session has no way to run the Rust client concurrently against a live server.


## Follow-up review through `386941356b`

Confirmed in source that concurrent net-8 eviction retries check whether the server already holds the state while holding the upload lock. Only the first recovery caller needs to resend the weights.

### Fixed · High · Re-selecting a previously used recipe silently trains the wrong lineage

I ran the real switch function with a stub initializer in a temporary root. Requesting `p2-capped → p2 → p2-capped` left `sources.json` pointing at the plain p2 container on the third call. The marker records that a switch happened sometime in the past. It does not identify the active source. Compare the requested recipe against the active source before returning, and use a distinct archive per transition or explicitly reject an unsupported switch before training. Test both repeated identical requests and switching back. [Recipe switch](https://github.com/WillWroble/mtg-kernel/blob/386941356b/scripts/experiments/entities_compare_v1.sh#L93-L115)

### Fixed · Medium · GPU parity can check the wrong recipe on resume

After a capped switch, an invocation that omits ENTITIES_RECIPE keeps the capped source in the manifest. When a stored game exists, the parity command independently defaults to plain p2 and can pass without exercising the capped forward used by the run. Read the parity configuration from the active pinned container. Check a capped run resumed without an environment override and assert that its parity fixture has logit cap 10 and zero leaf dropout. [Source selection](https://github.com/WillWroble/mtg-kernel/blob/386941356b/scripts/experiments/entities_compare_v1.sh#L157-L163) · [Parity invocation](https://github.com/WillWroble/mtg-kernel/blob/386941356b/scripts/experiments/entities_compare_v1.sh#L175-L184)

Fix (this commit), for both findings:

- **Recipe switch:** the active recipe is read from the entities source that `sources.json` pins, after checking the
  file against its pinned hash. `entities-initial.bin` is the original p2, and `entities-initial-RECIPE.bin` is a
  switch's. The "switched once" marker no longer decides anything. A request for the active recipe changes nothing.
  Any other request archives the lineage to the first free `before-RECIPE[-K]`, and repins the source last, so an
  interrupted switch is redone. Tests (`test_entities_compare_launcher_v1.py`, the script's functions against a stub
  initializer):
  - `p2-capped → p2 → p2-capped` ends on p2-capped, with each lineage in its own archive;
  - repeating the active recipe moves nothing;
  - a source that doesn't match its hash is refused.
- **Parity recipe:** the parity check takes its recipe from the same active source, not from `ENTITIES_RECIPE`. A
  run resumed without the variable after a capped switch reads `p2-capped` (tested). The check that the fixture then
  carries cap 10 and no leaf dropout needs the real initializer, which this session can't build: not run.

## Follow-up review through `11c43c591d0d22198dc2ace716410b08827f055d`

### Fixed · Medium · Scoring invalidates the collection’s trajectory hashes

The collector records each trajectory’s path and SHA-256 in `collection.json`. Scoring now overwrites that path before it checks the seat’s episode IDs. In a temporary game fixture, `compacted()` preserved the scoring fields across two reads, but the first read changed the file’s SHA-256. A reader verifying the original receipt will reject the game, and a panel rejected for missing IDs has already lost its detailed rows. [Collector receipt](https://github.com/WillWroble/mtg-kernel/blob/11c43c591/mtg-kernel/src/expanded_deck_training_v1/phase1_parallel_collection.rs#L394-L410) · [Compaction and validation](https://github.com/WillWroble/mtg-kernel/blob/11c43c591/python/tools/entities_compare_v1.py#L217-L238)

Validate the panel and its pins first. If disk use requires pruning, publish a separate compact scoring artifact with its own hashes before retiring the full collection. Test that a resumed evaluation reproduces the scores, every active receipt verifies, and a rejected panel retains its original files.

Fix (this commit): scoring no longer writes the collected games. A seat's panel is scored only after every pinned
game is checked against its receipt's SHA-256, and its IDs, completeness and checkpoint pair are checked. The scores
are then published as `scored.json`: each game's episode and terminal, the pair, and the games' own SHA-256. Only
after that are the full games deleted and the receipt renamed `collection.retired.json`, so no active receipt points
at a missing or changed file. A resumed evaluation reads `scored.json` if it matches its hash, pair and panel;
otherwise it sets the seat aside and collects again. A collection whose games no longer match their receipt (e.g. one
compacted in place by `11c43c591d`) is set aside whole, as `seat-K.unverified-N`, and collected again. A panel that
fails its checks stops with its files untouched. One full game, the first of the first panel retired, is kept as
`ROOT/parity-game.json`; the launcher's PyTorch/Rust parity check reads that file instead of searching for
`seat-0/episode-0000.json`, which no longer survives scoring.

Tests (`test_entities_compare_v1.py`, against a stub collector):
- scores are published and the full games retired, keeping one full game;
- a resumed evaluation reproduces the scores without collecting again;
- a tampered `scored.json` is set aside and collected again;
- a game that no longer matches its receipt hash sends the whole seat aside, its files kept;
- a wrong panel stops with every pinned file still matching its hash.

## Follow-up review through `891f81a2dd64daa93c025520d1169a4eccbdc9e0`

All nine comparison and launcher unit tests passed. The switch-back regression passes, and the launcher passes the recipe from the hash-checked source to parity on resume. I verified the parity argument in source without running CUDA. The original in-place rewrite is fixed. The wrong-panel test preserves all pinned bytes, and the resume test recovers the published scores.

### Fixed · Medium · Interrupted cleanup leaves a broken active receipt

Using the three-game collector fixture, I interrupted the second trajectory deletion and called `seat_trajectories` again. It returned all three scores, but `verified(collection.json)` returned false because the first game had been deleted. The early return on a valid score file skips unfinished cleanup. Preserve the parity fixture first, retire the receipt before deleting any pinned file, and resume pending deletions idempotently when loading published scores. Test interruption after the first deletion and verify that retry finishes cleanup. [Score reuse and retirement](https://github.com/WillWroble/mtg-kernel/blob/891f81a2dd/python/tools/entities_compare_v1.py#L212-L249)

### Fixed · High · Scoring loads a full seat of detailed games into memory

The list comprehension retains all 972 decoded trajectories for a seat until after validation. At the documented megabytes per game, the raw input alone is on the order of gigabytes, and Python also allocates objects for the decoded rows. This can exhaust memory after collection succeeds and repeat on resume. Verify the hash, decode, check the opponent, and retain only episode and terminal for each file in turn. Publish after all IDs and pins pass. Check peak memory on a representative seat. This finding is based on the allocation lifetime in source. [Trajectory loading](https://github.com/WillWroble/mtg-kernel/blob/891f81a2dd/python/tools/entities_compare_v1.py#L227-L237)

Fix (this commit), for both findings:

- **Interrupted cleanup:** retirement (`retire`) now renames the receipt to `collection.retired.json` *before* any game
  is deleted, then deletes the games it pins, ignoring ones already gone. It runs again whenever published scores are
  reused, so an interrupted retirement finishes on resume. The parity game is copied before retirement starts.
  Test: interrupting the second deletion leaves no active receipt; the retry returns the scores without collecting
  again and deletes the remaining games.
- **Memory:** each game is read, checked against its pinned SHA-256 and the opponent, reduced to episode and terminal,
  and dropped before the next is read. The scores are published only after every pin and the panel's IDs pass. Peak
  traced memory on a synthetic seat of 100 games of 2.5 MB each (250 MB): 21 MB.

## Follow-up review through `0c9a48aa09bd36899e15504201612e20ec0a5fd3`

**Verified resolutions.** All ten comparison and launcher tests passed, including interrupted retirement and resume. Scoring now releases each full trajectory before loading the next. The previous full-seat memory retention and interrupted deletion findings are resolved. The Rust combat suite and GPU training path were not run in this review.

### Open · High · Reading an archived evaluation can delete a newer run’s games

I scored the three-game fixture, moved its evaluation directory, created a replacement episode at its old path, then read the archived seat again. The read returned scores and deleted the replacement. Every score read calls `retire`, even after cleanup finished. The retired receipt keeps absolute paths into the old directory, which a recipe switch can reuse. Record completion so subsequent reads skip deletion, and confine pending cleanup to verified files inside the seat being retired. Keep the moved-directory reproduction as a regression test. [Retirement](https://github.com/WillWroble/mtg-kernel/blob/0c9a48aa09/python/tools/entities_compare_v1.py#L253-L262)

### Fixed · High · Vocabulary growth discards Adam history for existing embedding rows

MageZero replaces the embedding parameter when it grows a table. After growth, `regrow_optimizer` indexes the old optimizer by parameter identity and looks up the **new** parameter. That lookup misses, so the table loses its step counter and both moments for previously trained rows. Capture optimizer state by parameter name before growth, then transfer the existing rows and zero only the appended rows. Test a trained table across two separate vocabulary expansions. Verified by tracing the pinned upstream resize and the server’s transfer code. [Upstream resize](https://github.com/WillWroble/magezero/blob/ee6876b/src/magezero/model.py) · [Optimizer transfer](https://github.com/WillWroble/mtg-kernel/blob/0c9a48aa09/python/tools/magezero_gpu_v1/mz_server.py#L83-L102)

**Resolution.** `gpu_server.py` takes Adam's state by parameter name (`Held.moments`) before `count` grows a table and hands it to `regrow_optimizer`, which keeps the old rows' moments and step and zeroes the appended rows. `server_check.py` now trains across a growth in process and checks the leaf table's step count continues (4 after four steps; the old transfer gave 1).

### Open · Medium · The MageZero socket accepts unrestricted checkpoint deserialization

The load path checks a digest supplied by the same caller that supplies the bytes, then calls `torch.load(..., weights_only=False)`. Any client allowed to submit a checkpoint is therefore trusted to execute Python in the server process. Use the restricted weights-only loader and serialize vocabulary metadata as supported primitive or tensor types. Verify a real checkpoint round trip and rejection of unsupported object types. [Checkpoint loader](https://github.com/WillWroble/mtg-kernel/blob/0c9a48aa09/python/tools/magezero_gpu_v1/mz_server.py#L67-L76)

## Follow-up review through `a243b7b07dac0433b89e459504d398d2e29762c0`

All 13 comparison and launcher tests passed. The Adam transfer fix captures moments by parameter name before replacing the embedding. I verified that ordering in source. The archived-seat deletion and unrestricted checkpoint loader findings remain open. The Rust and CUDA paths were reviewed in source only.

### Open · Medium · Evaluation reuse ignores the requested combat rules

With the three-game seat fixture I collected a legacy panel, disabled collection, then requested XMage combat for the same pair, seat and directory. The second call returned the legacy games. The requested mode changes the episode configuration but leaves the IDs used for reuse unchanged. Include combat mode in the saved panel identity and check it on both receipt and score reuse. Treat older panels with no mode as legacy. Test both mode changes with identical checkpoint pins. [Seat reuse](https://github.com/WillWroble/mtg-kernel/blob/a243b7b07d/python/tools/entities_compare_v1.py#L233-L251)

### Open · Medium · Concurrent x-graph scoring retries can resend the same checkpoint

After a batched score misses an evicted state, each waiting collection worker can independently observe the state missing and upload a full copy before the first load completes. The server serializes those loads, so later workers can wait through repeated deserialization of identical bytes. Coordinate uploads per server and state, then repeat the held check inside that lock, as the net-8 client does. A fake server that delays the first load should observe one upload when several score requests recover together. [X-graph retry](https://github.com/WillWroble/mtg-kernel/blob/a243b7b07d/mtg-kernel/src/expanded_deck_training_v1/x_learner_v1.rs#L178-L186) · [Upload check](https://github.com/WillWroble/mtg-kernel/blob/a243b7b07d/mtg-kernel/src/expanded_deck_training_v1/x_learner_v1.rs#L237-L244)

## Follow-up review through `60e3456f9161eff168bfc8aaaf91ca6eeabcd3bb`

All 13 comparison and launcher tests passed. The findings below come from source inspection. This run did not execute GPU training or the Rust/Python parity harness. The x-graph checkpoint upload still performs its held check outside a shared upload lock.

### Open · Medium · Vectorized logits change Adam updates for absent decision heads

The previous loop selected only the heads present in the batch. The new expression always references priority, target, and use, including empty selections. With `zero_grad(set_to_none=True)`, this changes an absent head’s gradient from absent to a zero tensor. Adam then advances that head’s step and can move its weights using momentum from an earlier update. A forward-logit comparison misses this difference. Retain vectorization within each present head and omit absent heads from the autograd graph. Compare parameters, step counters, and moments against the previous loop after a mixed-head update followed by a priority-only update. [Logit assembly](https://github.com/WillWroble/mtg-kernel/blob/60e3456f91/python/tools/entity_net_gpu_v1/entity_net.py#L169-L185)

### Open · Low · Preprocessing silently truncates a surplus edge child

`prepare_v1` zips three edge arrays, then checks the resulting count against only the parent and label lengths. Two child indices with one parent and one label therefore pass validation and lose the trailing child. Check all three lengths before zipping and test each array independently with an extra element. [Edge validation](https://github.com/WillWroble/mtg-kernel/blob/60e3456f91/mtg-kernel/src/xmage_graph_v1/magezero_prepare.rs#L120-L134)

## Follow-up review through `f061497a4eaa7a91f906a0aaba90650198485a09`

### Open · Medium · Raw and preprocessed training can diverge after the parity check’s last assertion

The revised check compares input arrays and floating-point losses, all computed before Adam steps. Its float-only filter also skips the integer `leaf_rows` and `edge_rows` counts previously checked exactly. A prepared-only regression that skips the optimizer step could now pass. Keep the CUDA loss tolerance, compare vocabulary counts exactly, and check the two resulting containers for equal optimizer step counters and matching sets of parameters with Adam state. A mixed-head update followed by a priority-only update would also exercise the earlier absent-head finding, which remains open. The changed script passed Python compilation. PyTorch was unavailable here, so I did not run the CUDA check. [Parity assertions](https://github.com/WillWroble/mtg-kernel/blob/f061497a4e/python/tools/entity_net_gpu_v1/server_check.py#L134-L146) · [Training reply](https://github.com/WillWroble/mtg-kernel/blob/f061497a4e/python/tools/entity_net_gpu_v1/gpu_server.py#L208-L226)

## Run note: block-100 collapse, capped restart

The block-100 evaluation fell to 22.8% (95% CI 21.0–24.7) from 43.9% at block 80, near zero on Spy, Wildfire, CawGates and Burn. Under the standing rule (below 40% restores the score limit), the entities arm restarts from block 1 with policy logits capped at 10 (`XGRAPH_LOGIT_CAP=10`, `ENTITIES_ROLLBACK=0`), so its whole lineage is capped; the uncapped blocks 1–101 and their evaluations are kept in `compare/before-rollback-0`. Net-8 continues untouched. The `60e3456f9` preprocessing change is reverted for the run: on a profiling pod its first update did not finish in over 30 minutes. Its two findings above stand for when it returns.

## Follow-up review through `63e3e1d0df53d5205a3212a62bb27f4d41cb4a46`

All 13 comparison and launcher tests passed. The branch restored per-decision head selection and removed the Rust preprocessing path. That removes the absent-head Adam regression and the edge truncation identified at `60e3456`. The raw-versus-preprocessed parity finding is superseded. The duplicate checkpoint upload finding still applies when several workers first reach a cold replica.

### Open · High · Changing the logit cap silently changes the policy behind a checkpoint

The x-graph server applies its process-wide cap during scoring and training. The cap is absent from the saved container and the comparison’s panel identity. Restarting the same root with a different cap can therefore reuse an old panel for the same checkpoint pair while fresh games use different action probabilities. Pin the cap in the model or policy configuration, preserve zero for legacy checkpoints, and check it on resume and panel reuse. Test that changing only the cap cannot reuse the previous evaluation. [Scoring transform](https://github.com/WillWroble/mtg-kernel/blob/63e3e1d0df/python/tools/entity_net_gpu_v1/gpu_server.py#L160-L168) · [Launcher](https://github.com/WillWroble/mtg-kernel/blob/63e3e1d0df/scripts/experiments/entities_compare_v1.sh#L299-L310)

### Open · Medium · Every batch group loses its persistent socket connection

The shared batcher now starts a scoped thread for every group, even when there is one group and one replica. The socket cache is thread-local, so that thread connects, sends one request, then exits and drops the socket. The Python server also starts a handler thread for the new connection. Keep the single-group case on the batcher thread and use persistent workers for parallel groups. Verify repeated batches reuse connections with an accept counter. This follows from the thread lifetimes in source. Throughput was not measured. [Batch dispatch](https://github.com/WillWroble/mtg-kernel/blob/63e3e1d0df/mtg-kernel/src/entities_remote_v1.rs#L209-L225) · [Socket cache](https://github.com/WillWroble/mtg-kernel/blob/63e3e1d0df/mtg-kernel/src/entities_remote_v1.rs#L58-L82)

## Follow-up review through `529db60a01569ee622ad1eeba03f95ecc656ca36`

**Socket reuse partially resolved.** A single scoring group now runs on the persistent batcher thread and reuses its connection. Multiple groups still run on new threads for each batch. [Dispatch](https://github.com/WillWroble/mtg-kernel/blob/529db60a01/mtg-kernel/src/entities_remote_v1.rs#L219-L231)

### Open · Medium · A batch that exceeds the node cache can stop collection

With caching enabled, every scoring batch calls the pinned MageZero cache’s `lookup`. That cache needs a distinct slot for every unique internal-node key in the batch. For example, a one-slot cache cannot serve a graph containing both a root and a player. The lookup fails before the forward pass, and the server returns an error even though the same graph can score uncached. Fall back to uncached scoring when the batch cannot fit. Add a one-slot regression that compares logits and values against uncached scoring, then checks that a subsequent request succeeds. The existing check uses 4,096 slots. I verified the capacity behavior in source and compiled the changed Python files. CUDA parity was not run. [Scoring path](https://github.com/WillWroble/mtg-kernel/blob/529db60a01/python/tools/entity_net_gpu_v1/entity_net.py#L180-L190) · [Pinned cache implementation](https://github.com/WillWroble/magezero/blob/ee6876b/src/magezero/cache.py#L29-L62)

## Follow-up review through `c27eeb1900767cad06b4aa200bd8a7b1773606ea`

### Open · Medium · A zero batcher count disables GPU scoring without a configuration error

`MTG_ENTITIES_BATCHERS=0` parses successfully. The initialization loop then spawns no workers and drops the queue receiver. The first score request returns “GPU batcher stopped,” and the process keeps that disconnected sender in its once-initialized queue. Validate the setting as a positive count before collection starts and name the variable in the error. Cover unset, zero, and one worker. [Worker creation](https://github.com/WillWroble/mtg-kernel/blob/c27eeb1900/mtg-kernel/src/entities_remote_v1.rs#L174-L187) · [Score submission](https://github.com/WillWroble/mtg-kernel/blob/c27eeb1900/mtg-kernel/src/entities_remote_v1.rs#L305-L306)

### Open · Medium · The GPU image makes its shared Rust executables writable by every user

The image recursively grants write permission to all users on both Cargo and rustup, including the compiler and tools used by later builds. On a workstation container shared across user IDs, one user can inadvertently replace the toolchain another user relies on. Keep installed executables and toolchains root-owned and read-only for other users. Give each build user a writable Cargo home or mount a dedicated cache. Verify a non-root build can fetch dependencies while installed compiler binaries stay read-only. [Image setup](https://github.com/WillWroble/mtg-kernel/blob/c27eeb1900/docker/entities-gpu.Dockerfile#L24-L28)

The changed Python modules compiled and the diff passed its whitespace check. I traced the merged chunk offsets into vocabulary counting in source. The scoring cache still has no fallback for a batch that exceeds capacity. I did not build the Docker image or run GPU training.

## Follow-up review through `1c51f8e57da415c5cd7c1c447a86296a05faa290`

**High · A repeated mirror can evaluate a superseded checkpoint.** The downloader skips every existing path, including the mutable source manifest and block completion records. After the training pod rolls back and regenerates a block at the same path, an evaluator can keep its internally consistent old copy and report scores for the previous lineage. Refresh the manifests, verify cached artifacts against their current pins, and publish the verified snapshot before evaluating. Extend the HTTP fixture to mirror twice after replacing a completed block. [Mirror implementation](https://github.com/WillWroble/mtg-kernel/blob/1c51f8e57d/python/tools/entities_compare_v1.py#L389-L411)

**Medium · Evaluator-only mode can exit successfully without producing a report.** With `EVAL_AGAINST` set and `ARMS=entities` or `ARMS=net8`, the launcher skips training and then skips evaluation at every mark. Apply the arm filter only to training runs, or reject this combination before building and mirroring. Check that evaluator-only mode writes the requested report or exits with a configuration error. [Milestone loop](https://github.com/WillWroble/mtg-kernel/blob/1c51f8e57d/scripts/experiments/entities_compare_v1.sh#L355-L374)

**Resolved (both findings).** `mirror` now copies every file again, so a regenerated block replaces the earlier copy (the HTTP test mirrors twice after replacing a block's checkpoint), and the launcher refuses `EVAL_AGAINST` with `ARMS` set before it mirrors or evaluates.

All 14 comparison and launcher tests passed, including the first-copy HTTP mirror test. The two findings are based on source inspection. The prior combat-mode reuse finding still applies to mirrored evaluations because they use the same seat cache.

## Follow-up review through `f8106ddea178391f6c9adefbcc8fdc2735589341`

All 16 comparison and launcher tests passed, including the repeated mirror with a regenerated checkpoint. The evaluator-only launcher now rejects single-arm selection. Both findings from `1c51f8e57d` are resolved.

- **High · Existing scored panels break on resume.** I passed a valid, hash-matched game in the previous format through `scored_games`. It returned the game, then the new entropy lookup raised `KeyError: 'entropy'`. Full trajectories normally have already been retired. Version the score format and set aside and recollect panels without entropy before aggregating them. Test resume from a pre-upgrade seat. [Cache validation](https://github.com/WillWroble/mtg-kernel/blob/f8106ddea1/python/tools/entities_compare_v1.py#L359-L372) · [Aggregation](https://github.com/WillWroble/mtg-kernel/blob/f8106ddea1/python/tools/entities_compare_v1.py#L400-L409)
- **Medium · Entities self-play loses one checkpoint’s entropy.** With `--opponent-arm entities`, both sides use the dictionary key `entities`, so the opponent’s value overwrites the learner’s at every temperature. Use distinct role or checkpoint keys and test a pairing with different known entropies. [Report construction](https://github.com/WillWroble/mtg-kernel/blob/f8106ddea1/python/tools/entities_compare_v1.py#L415-L420)
- **Medium · The default entities evaluator can label a run with a temperature it never applied.** With `EVAL_AGAINST` and `XGRAPH_TEMPERATURE` set, the launcher tags the output for either architecture, but passes the temperature only to the x-graph server. Reject that setting unless x-graph is active, or implement it for the default evaluator. Test the launcher configuration before collection. [Server argument](https://github.com/WillWroble/mtg-kernel/blob/f8106ddea1/scripts/experiments/entities_compare_v1.sh#L322-L330) · [Output naming](https://github.com/WillWroble/mtg-kernel/blob/f8106ddea1/scripts/experiments/entities_compare_v1.sh#L367-L375)

**Resolved (all three).** A published panel now carries `format` (`SCORED_FORMAT = 2`); one without it, or of another version, is set aside and collected again (tested by resuming from a pre-upgrade seat). The entropy report is keyed by role (`learner`, `opponent`), so entities self-play keeps both checkpoints' values; not separately tested. The launcher refuses `XGRAPH_TEMPERATURE` without `ENTITIES_NET=xgraph`, and all evaluator setting checks now run before the build (tested for the temperature and single-arm cases).

## Follow-up review through `931d0f1f1d0e35a452a0a2511bcb5abcc4165f5a`

All three entropy findings from `f8106ddea1` are resolved. The evaluator sets aside unversioned scored panels and recollects them. Self-play reports retain separate learner and opponent entropy values at every temperature. The launcher rejects an x-graph temperature on the default evaluator before building. All 19 comparison and launcher tests passed. [Panel format check](https://github.com/WillWroble/mtg-kernel/blob/931d0f1f1d/python/tools/entities_compare_v1.py#L365-L376) · [Report keys](https://github.com/WillWroble/mtg-kernel/blob/931d0f1f1d/python/tools/entities_compare_v1.py#L421-L426) · [Launcher validation](https://github.com/WillWroble/mtg-kernel/blob/931d0f1f1d/scripts/experiments/entities_compare_v1.sh#L206-L217)

No new findings. I also checked the pod exit handler in source. A configured grace period now delays shutdown after success as well as failure, including a deadline exit. I did not run a live pod.

## Follow-up review through `5622b6b61c3b465a9b6216235adb3dc9d0c010fd`

- **High · Explicitly disabling A48 enables PPO on an ordinary x-graph run.** The launcher selects the A48 schedule only for the value `1`, but expands the server’s PPO flags for any nonempty value, including `A48_BASELINE=0`. That changes the optimizer and number of updates under the ordinary comparison configuration. Build the server argument array under the same equality check as the schedule. Assert that unset and zero produce identical server arguments and that one enables PPO. [Server invocation](https://github.com/WillWroble/mtg-kernel/blob/5622b6b61c/scripts/experiments/entities_compare_v1.sh#L389-L396)
- **Medium · PPO checkpoints report fewer Adam steps than the saved optimizer has taken.** Python increments the saved step once per minibatch, while Rust advances the checkpoint record and update receipt by one per request. With 65 physical decisions and minibatch size 64, the first container records two steps and the receipt records one. Return the cumulative step from the server and use it in both Rust records. Verify the values still agree after checkpoint reload and another update. [Minibatch loop](https://github.com/WillWroble/mtg-kernel/blob/5622b6b61c/python/tools/entity_net_gpu_v1/gpu_server.py#L286-L304) · [Checkpoint and receipt](https://github.com/WillWroble/mtg-kernel/blob/5622b6b61c/mtg-kernel/src/expanded_deck_training_v1/x_learner_v1.rs#L516-L537)

All 25 comparison, launcher, and card-database rebinding tests passed. Both findings follow from source inspection. I did not run GPU PPO or a full 1,620-game block.

**Resolved (both findings).** The launcher builds the server's PPO arguments under the same `A48_BASELINE = 1` check as the schedule, so unset and `0` start the same server (not separately tested: the server command line is built mid-workflow). The step-count finding is declined: the native driver requires every update to advance the checkpoint's `adam_step` by exactly one ("update does not advance exactly one optimizer step"), which the A48 run's first update hit when the record carried the container's count. The record therefore counts updates, as for every learner; the container keeps Adam's own per-minibatch count, which the server's train reply also returns as `adam_step` (the server check asserts it after a 2-minibatch PPO update).

## Follow-up review through `30a384a53e2c749f5316bf1ad25be66fafb5a3aa`

**High · A nested results path can leave the pod running after startup fails.** I ran the pod entry point with a fresh nested `COMPARE_DIR`, a fixture pod ID, and a local stand-in for `runpodctl`. Opening the log failed because its parent did not exist. The script exited 1 without calling the stop command because it installs the EXIT trap later. Install the fallback stop trap before log redirection and limit changes, and create the log’s parent before opening it. Test both a fresh nested path and a forced log-open failure with the stand-in. [Pod startup](https://github.com/WillWroble/mtg-kernel/blob/30a384a53e/scripts/experiments/entities_compare_v1_pod.sh#L22-L47)

The A48 flag finding is resolved. PPO flags now use the same explicit mode check as the schedule. I withdraw my earlier recommendation to put the minibatch counter in the native checkpoint: the native driver requires one increment per update, and the server returns the optimizer’s separate minibatch count. All 25 comparison, launcher, and rebinding tests passed. GPU PPO and live pod shutdown were not run. [Native update invariant](https://github.com/WillWroble/mtg-kernel/blob/30a384a53e/mtg-kernel/src/native_expanded_training_run_v1.rs#L1699)

## Follow-up review through `6cfd501fac094d6beabe41624888ad753bd9d152`

- **Medium · Persistent connections retain the previous training request.** Dropping `parts` before PPO releases the prepared chunks, but the socket handler still holds the raw `arrays` and `header` when cleanup runs. On its next loop, Python finishes receiving the entire next message before rebinding those variables. An idle trainer therefore retains its last whole-block request, and two consecutive requests on one socket can overlap in host memory. Release both references after dispatch and before receiving again. Verify with two large requests on one persistent connection and measure resident memory while idle and during the second receive. [Training cleanup](https://github.com/WillWroble/mtg-kernel/blob/6cfd501fac/python/tools/entity_net_gpu_v1/gpu_server.py#L215-L242) · [Handler loop](https://github.com/WillWroble/mtg-kernel/blob/6cfd501fac/python/tools/entity_net_gpu_v1/gpu_server.py#L336-L366)
- **Medium · An RSS logging failure can turn a committed update into an error reply.** The cleanup in `finally` reads Linux procfs unconditionally. If that read fails after the optimizer state and output file have been published, the handler sends an error and the caller loses the successful reply. A cleanup failure can also mask the original training exception. Make memory reporting best effort and test both outcomes with the procfs read unavailable. [RSS reporting](https://github.com/WillWroble/mtg-kernel/blob/6cfd501fac/python/tools/entity_net_gpu_v1/gpu_server.py#L224-L241)

Both findings follow from source inspection. Peak memory and GPU training were not measured in this review.

## Follow-up review through `5fd54b4e38d9343285da131eb752e82667264b0a`

- **Medium · An interrupted final block can skip recording and pruning on resume.** The native driver writes `completion.json` before Python publishes the fixed-game summary and prunes trajectories. On an entities mark without a panel, that native receipt alone makes the launcher skip the block. With a completion-only fixture at final mark 1, the resumed loop exited successfully without calling the runner. Require a durable postprocessing marker written after pruning, or invoke the idempotent finalization path when that marker is missing. [Resume check](https://github.com/WillWroble/mtg-kernel/blob/5fd54b4e38/scripts/experiments/entities_compare_v1.sh#L247-L256) · [Finalization](https://github.com/WillWroble/mtg-kernel/blob/5fd54b4e38/python/tools/entities_compare_v1.py#L265-L273)
- **Medium · Panel cadence counts block numbers instead of scheduled marks.** With `EVAL_EVERY=5` and the default five-mark panel interval, a shell fixture using the real arm loop and stubbed training and evaluation launched five entities panels at blocks 5 through 25. The documented cadence calls for one at block 25. Count scheduled marks, including skipped marks on resume, and test a non-unit evaluation interval. [Panel scheduling](https://github.com/WillWroble/mtg-kernel/blob/5fd54b4e38/scripts/experiments/entities_compare_v1.sh#L238-L251)

All 28 comparison, launcher, and rebinding unit tests passed. The two GPU server findings from the previous review remain open. This revision leaves that handler unchanged. GPU training was not run.

## Follow-up review through `e8034ec1491f98659d27e742d62cecf7ecf66d92`

**High · CPU-only A48 training fails on a fresh results directory.** I ran the launcher’s `--workflow` entry point with `ARMS=net8 ENTITIES_NET=xgraph A48_BASELINE=1`, one block, an empty root, and only the Cargo build stubbed. The Python runner exited 1 opening `sources.json`. X-graph mode skips ordinary source initialization, and the CPU-only path skips the GPU branch that initializes sources and adds A48. Initialize the net-8 source and add the A48 opponent on the CPU-only path before launching the arm. Cover a fresh root in the launcher tests. [Source initialization](https://github.com/WillWroble/mtg-kernel/blob/e8034ec149/scripts/experiments/entities_compare_v1.sh#L350-L366) · [A48 setup](https://github.com/WillWroble/mtg-kernel/blob/e8034ec149/scripts/experiments/entities_compare_v1.sh#L455-L460)

The previous resume and panel-cadence findings remain open. The loop still skips a non-panel mark on the native completion receipt alone and uses the block number modulo the panel interval. All 28 comparison, launcher, and rebinding unit tests passed. GPU training was not run.

## Follow-up review through `80199bfc2562c41929fa6f91e54daf282719a037`

**Shared checkout can change revision during another pod’s run.** The new `safe.directory` entry lets each pod use the volume’s checkout. If a second pod starts at a different SHA while the first is running, setup force-checks out that SHA in the same directory. The first pod can then load the second revision’s Python runner at its next mark. Overlapping setup calls also unconditionally remove the same Git index lock. Use a separate checkout and build directory per pod, or serialize use of the checkout for the full run. Verify with two overlapping launches pinned to different SHAs. This finding follows from source inspection. [Shared checkout and launch](https://github.com/WillWroble/mtg-kernel/blob/80199bfc25/scripts/experiments/entities_compare_v1_pod.sh#L59-L81)

The earlier pod-stop finding remains open. Running this revision’s entry point with a missing parent for `COMPARE_DIR` exited at line 23 while opening the log, before the stop trap was installed. The script passed `bash -n`. No live pods were started.

## Follow-up review through `5e7fe788dbd0551dbbf29933791ad1ba1b99324e`

**High · A fixed-opponent panel can report the previous checkpoint’s score after rollback.** In a shell fixture I rolled entities back to zero, recreated block 2, and called `fixed_panel entities 2` with `FIXED=g115`. It retained the old report and returned success without invoking evaluation. Rollback archives `eval-block-*` but leaves `eval-entities-02-g115.json` in place, and the new helper accepts any nonempty report. Archive the affected entities reports for every fixed opponent on rollback, or check the learner and opponent checkpoint hashes before reusing a report. Cover a retrained block requested through `ENTITIES_PANEL_BLOCKS`. [Rollback](https://github.com/WillWroble/mtg-kernel/blob/5e7fe788db/scripts/experiments/entities_compare_v1.sh#L189-L203) · [Panel reuse](https://github.com/WillWroble/mtg-kernel/blob/5e7fe788db/scripts/experiments/entities_compare_v1.sh#L243-L252)

The earlier CPU-only source initialization, interrupted finalization, and panel cadence findings remain open on source inspection. All 28 comparison, launcher, and rebinding unit tests passed. The rollback fixture used local files and did not run GPU training.

**Resolution (rollback and fixed-opponent panels).** `rollback_entities` now also archives every `eval-entities-NN-*` report and folder past the rollback block, whatever its opponent, so a retrained block is evaluated again. Checked with a local fixture: rolling back to block 1 archived `eval-entities-02-g115.json` and its folder, and kept block 1's report and net-8's reports. The same revision adds Basilisk 1 (`basilisk1`) as a release the launcher can fetch and `PANEL_AGAINST`, which points the `ENTITIES_PANEL_BLOCKS` evaluations at another release without changing the training opponent.

## Follow-up review through `e1e8f698519fe40ed15ccd927e5f8c68eb5ad6de`

Verified the rollback fix with a local fixture. Rolling entities back to block 1 archived the block-2 Basilisk report and collection directory and preserved the block-1 entities and block-2 net-8 reports. With `FIXED=g115` and `PANEL_AGAINST=basilisk1`, requesting block 2 again invoked the evaluator with Basilisk as its opponent. The stale-score finding is resolved. No new findings in this change. All 28 comparison, launcher, and rebinding tests passed. The fixture stubbed the evaluator. Release download and GPU evaluation were not exercised. [Rollback](https://github.com/WillWroble/mtg-kernel/blob/e1e8f69851/scripts/experiments/entities_compare_v1.sh#L198-L206) · [Panel selection](https://github.com/WillWroble/mtg-kernel/blob/e1e8f69851/scripts/experiments/entities_compare_v1.sh#L268-L273)

**Resolution (shared checkout).** `entities_compare_v1_pod.sh` now takes `REPO`, the checkout path, so overlapping pods can each use their own checkout (`REPO=/workspace/mtg-kernel-e2` for the two-epoch side run). The default stays `/workspace/mtg-kernel`, so a pod launched without it still shares the checkout; overlapping launches must set it. The same revision adds `--epochs` to the GPU server (`PPO_EPOCHS` in the launcher; default 1, unchanged), checked by `server_check.py` on the CPU: two passes over two decisions take four Adam steps.

## Follow-up review through `7fc383bf5d4b7daa6b32e0401d34c34f0f6dae2f`

- **A resumed run can silently skip a scheduled second opponent.** A block-5 fixture had a completion receipt and the g115 report but lacked the Basilisk report. With `PANEL_AGAINST_EVERY=5`, the arm loop returned success without calling the evaluator. Determine both panels due at a mark before the early exit and run each missing panel independently of training. [Arm loop](https://github.com/WillWroble/mtg-kernel/blob/7fc383bf5d/scripts/experiments/entities_compare_v1.sh#L273-L293)
- **PPO minibatches cross epoch boundaries.** The trainer concatenates all permutations before batching. For 65 decisions, minibatch 64 and two epochs, it takes three Adam steps. Two separate passes take four (64+1 each). The existing two-epoch check uses minibatch 1 and misses the difference. Batch each permutation separately and add a non-divisible case. Reject zero or negative epochs at startup too, since an empty order reaches division by zero during training. [PPO batching](https://github.com/WillWroble/mtg-kernel/blob/7fc383bf5d/python/tools/entity_net_gpu_v1/gpu_server.py#L309-L331)

Confirmed by source inspection that distinct `REPO` paths let overlapping pods use separate checkouts. The default path is still shared. All 28 comparison, launcher, and rebinding tests passed. GPU training, live pods, and the run-volume scores in the findings document were not independently verified.

**Resolution (second-opponent panels on resume, PPO epoch batching).** The arm loop no longer skips a finished entities mark whose `PANEL_AGAINST` report is due and missing; the training call for a finished block is a no-op and `fixed_panel` then runs only the missing report. Not yet covered by a fixture. `gpu_server.py` now batches each pass's shuffle separately, so no minibatch spans two passes, and refuses `--epochs` or `--minibatch` below 1 at startup. `server_check.py` covers the non-divisible case: two decisions, minibatches of four, two passes take two Adam steps (one batching of both passes would take one). The running two-pass side run (`compare-e2`) started before this fix; in it one minibatch per update (of about 3,700) spans the two passes. The same revision adds `NET8_PPO`: net-8 trained by PPO on the GPU server, checked in `net8_check.py` (one minibatch equals the GAE step; minibatches of 10 over 25 decisions take three steps and record the true Adam count). Its test rows now share their group's advantage, as Rust sends them.

## Follow-up review through `cd1b0b1b94cfb2d94eb787fe2bb25049e7d0fa67`

- **A restored net-8 PPO checkpoint can silently resume with the wrong Adam count.** If its moments are restored but the matching entry in `net8-adam-steps.json` is missing, the server uses the native update count for Adam bias correction. A PPO run can take many optimizer steps per native update. Persist the count with the optimizer state, or require a matching sidecar entry for a resumed PPO checkpoint and distinguish intentional imports from native GAE. Test a restart after removing the entry for a multi-minibatch checkpoint. [Count restoration](https://github.com/WillWroble/mtg-kernel/blob/cd1b0b1b94/python/tools/entities_gpu_v1/server.py#L344-L360)
- **A results path with spaces breaks net-8 PPO startup.** The launcher builds the server arguments as an array but passes them through unquoted command substitution. A path such as `/tmp/trial one/net8-adam-steps.json` becomes two arguments, so the server’s argument parser exits. Select the arguments for each server in an array and expand it quoted. [Server launch](https://github.com/WillWroble/mtg-kernel/blob/cd1b0b1b94/scripts/experiments/entities_compare_v1.sh#L464-L473)

Verified the second-opponent resume fix with the earlier block-5 fixture. With the g115 report present, the launcher requested only the missing Basilisk evaluation. Source inspection confirms that x-graph PPO now batches each epoch separately and rejects nonpositive epochs. All 30 comparison, launcher, and rebinding tests passed. PyTorch was unavailable for the net-8 CPU check. Rust and GPU tests were not run.

**Resolution (Adam count on resume, server arguments, matched panels).** The net-8 server now refuses a PPO update whose moments have no recorded Adam count in `--adam-steps`, instead of falling back to the native update count; `net8_check.py` covers the refusal. The live run (`compare-n8ppo-fix`) was resumed after block 6 with all six counts present (6,034 to 33,062). The launcher passes each server's arguments as a quoted array. Separately, both arms now evaluate on the same schedule: every `PANEL_EVERY` marks (default 5) against `FIXED`, and every `PANEL_AGAINST_EVERY` against `PANEL_AGAINST`. Before this, net-8 evaluated every mark and never played the second opponent.

## Follow-up review through `e17d3188e52efe688175913b18f8dade2c53e233`

**Panel cadence now affects net-8 as well.** With marks at blocks 5, 10, 15, 20 and 25 and both panel intervals set to 5, a fixture running the actual net-8 arm loop requested ten panels. The documented every-fifth-mark schedule calls for two, both at block 25. Count scheduled marks from one, including completed marks on resume, and use that count in both the skip check and the dispatch for each opponent. Keep the block number for checkpoint selection. Add a non-unit mark-spacing case for both arms. [Arm loop](https://github.com/WillWroble/mtg-kernel/blob/e17d3188e5/scripts/experiments/entities_compare_v1.sh#L279-L299)

Source inspection confirms both previous fixes. A resumed PPO update with a nonzero step and no recorded Adam count now fails before the optimizer update. The launcher also passes the sidecar path as one quoted array element. All 30 comparison, launcher, and rebinding unit tests passed. The cadence fixture stubbed training and evaluation. GPU execution and the reported live resume were not independently verified.

## Follow-up review through `dcd96bc98547627e80d85a2ee7bc80638c9dcbfb`

No new findings. The launcher maps `basilisk2` to `basilisk-2-pauper`. I verified that the published manifest lists the pinned weights file and independently hashed the downloaded file. Its SHA-256 matched the launcher pin. Bash syntax passed. This change only adds release metadata, so it leaves the open panel cadence finding unaffected. [Launcher mapping](https://github.com/WillWroble/mtg-kernel/blob/dcd96bc985/scripts/experiments/entities_compare_v1.sh#L216-L222) · [Release manifest](https://huggingface.co/mtg-kernel/basilisk-2-pauper/resolve/main/SHA256SUMS)

## Follow-up review through `c8b924f0b337030f81894d908c3125064df5f0ba`

- **Two scoring failures in one second overwrite the first diagnostic.** I called the new dump helper with two distinct states, a fixed clock, and a temporary directory. Both calls reported success, but only the second state's archive survived. Replicas sharing a socket directory also share this filename. Create each archive exclusively with a unique name and test that both remain readable. [Archive creation](https://github.com/WillWroble/mtg-kernel/blob/c8b924f0b3/python/tools/entity_net_gpu_v1/gpu_server.py#L224-L233)
- **A dump failure masks the original out-of-memory error.** If the socket volume fills up, NumPy's write raises before the handler can re-raise the scoring error. The client then receives the filesystem error, hiding the reason scoring failed. Make the dump best effort, log its failure separately, and test that a failed write still produces an out-of-memory reply. The earlier training RSS diagnostic has the same unresolved error-reporting issue. [Scoring error path](https://github.com/WillWroble/mtg-kernel/blob/c8b924f0b3/python/tools/entity_net_gpu_v1/gpu_server.py#L211-L217)

The archive fixture used NumPy with a stubbed node classifier. No GPU out-of-memory event was induced.

## Follow-up review through `8f9e961d95a2f71ee721cfde12921de78b8c62e0`

- **Qualify the claim about every shared block.** The g115 table gives entities a 1.3 percentage point lead at block 5 (24.0% versus 22.7%) and 2.4 at block 10. At block 25 the Basilisk leads are 8.7 and 6.9 points. The displayed rows support a lead at each listed checkpoint, but the summary overstates its early size. Give the checkpoint ranges explicitly and describe the result as a comparison of these two training runs. [Results tables](https://github.com/WillWroble/mtg-kernel/blob/8f9e961d95a2f71ee721cfde12921de78b8c62e0/docs/entities-matched-ppo-findings.md#against-g115-archon-3)
- **Narrow the proposed scoring fix.** Splitting a batch can prevent the 83 shorter states from being padded to 5,234 tokens. A single state that exceeds device capacity still fails even in a batch of one. Describe the fix as protection against excess padding and specify how to handle an oversized singleton. [Crash analysis](https://github.com/WillWroble/mtg-kernel/blob/8f9e961d95a2f71ee721cfde12921de78b8c62e0/docs/entities-matched-ppo-findings.md#the-block-181-crash)

This commit adds the findings report only. Both previously reported diagnostic issues remain open. I checked the arithmetic against the published tables. The underlying run-volume results were outside this diff.
