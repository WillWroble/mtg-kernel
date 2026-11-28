# Entities vs net-8 comparison review

The original review covered `a1dd15b..4c6a5f9`. The three findings below were rechecked through `3f9c2122c`. When addressing one, update its status here with the fix commit and the regression check and result. Keep deferred decisions with their rationale.

### Open · High · Training failures can reach evaluation

The launcher starts both training arms in the background. Its bare `wait` discards their individual exit statuses. Bash returned zero in a check with two failing children. At the original revision this could report a successful run. Since `7f643aff3`, the launcher proceeds to evaluation after a trainer fails, leaving evaluation to discover missing outputs. Capture both PIDs, wait for each and identify the failed arm before invoking evaluation. Check each arm failing independently, including a timeout, and verify that evaluation runs only when both succeed. [Launcher](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/scripts/experiments/entities_compare_v1.sh#L40-L49)

### Open · High · Leaf cache eviction can panic during scoring

Inference computes the missing keys before testing capacity. When it clears the map, any current keys that were hits disappear. Only the original misses get inserted before the code indexes every requested key. Recompute the keys to populate after eviction. Exercise a capacity crossing with one hit and one miss in the same decision and compare the score with a cold-cache run. [Cache implementation](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/mtg-kernel/src/entities_net_v1.rs#L887-L905)

### Open · Medium · Worker count changes leaf dropout

The update seeds each chunk's dropout stream from the optimizer step and chunk index. Changing the worker count repartitions the groups, so the same trajectory can receive a different mask. Seed dropout by optimizer step and stable group ordinal. Compare per-group masks for an identical batch with one and several workers. Floating-point gradient reduction order is a separate source of variation. [Training update](https://github.com/WillWroble/mtg-kernel/blob/7f643aff3/mtg-kernel/src/expanded_deck_training_v1/e_learner_v1.rs#L495-L509)

The two Rust findings come from source inspection. Runtime regression checks and end-to-end training remain outstanding.
