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
