# Entity net vs net-8 under the same PPO recipe: findings

Covers the runs of 2026-12-05 to 2026-12-07, which come after the [first findings](entities-findings.md). Both
matched runs were stopped on 2026-12-07 at about 20:10 UTC (Will). Numbers come from the result files on the run
volume (`compare-ent-fix/`, `compare-n8ppo-fix/`, `compare-g115fix/`, `compare-n8legacy/`). Net-8's evaluations stop at
block 275 here; it trained a few blocks past that before the stop, and those later results were not collected.

## Summary

- **The first findings were confounded by combat.** Every game used XMage-style combat questions, which net-8 and the
  released nets (A48, g115, Basilisk 1) never trained on, and net-8's encoder could not see earlier blockers' choices
  under them. A per-seat adapter now asks each net in the format it was built for.
- **The confound was worth about 2-3 points.** Re-evaluating the old entities nets against g115 with each seat in its
  own format lowered every score by 1.9-3.5 points. Those nets peaked at about 63-64% (blocks 165-225), not 65-66%.
- **Under one shared recipe, entities still wins clearly.** Both nets trained from scratch with the same PPO setup
  (2 passes), the same opponents and g115 as the fixed opponent. At every shared block entities leads by about 7-10
  points against g115 and about 12-13 points against Basilisk 1 and Basilisk 2.
- **Entities at block 175 beats net-8 at block 275** against every opponent: g115 67.8% vs 60.9%, Basilisk 1 60.8% vs
  53.0%, Basilisk 2 43.2% vs 33.2%. Neither reached even with Basilisk 2.
- **The entities run crashed at block 181** on a trigger-ordering decision with 7 triggers: 5,040 options in one
  state, which ran the GPU out of memory. The [port spec](entities-faithful-port-spec.md) (§3) says to take the first
  trigger with no decision; the port did not follow it.
- **The entities encoder has four additions beyond a faithful port** (listed below). Two go against the spec.

## The combat confound

Under XMage combat, each creature is asked once: "which defender does this attack?" and "which attacker does this
block?". Under the kernel's own (legacy) combat, the questions are include/exclude, one attacker at a time, and net-8
reads earlier blockers' choices from `private_blockers.accumulated`. XMage combat stores that progress in fields only
the x-graph encoder reads, so under it net-8 played blocks without knowing which attacker its other creatures were
already blocking. The released nets never saw XMage combat at all.

The fix keeps the combat format per player (`CombatDecisionsV1` per seat, `policy_surface_v5.rs`; `seat_combat` in
`entities_compare_v1.py`). The x-graph seat gets XMage questions; a net-8-family seat (net-8, A48, g115, Basilisk 1
and 2) gets legacy ones, in the same game.

### Old entities nets vs g115, re-evaluated with per-seat combat

1,944 games per point. These nets were trained before the combat fix and before the encoder audit.

| Block | 50 | 75 | 100 | 125 | 130 | 150 | 175 | 200 | 215 |
|---|---|---|---|---|---|---|---|---|---|
| Per-seat combat | 57.7% | 58.5% | 58.5% | 60.0% | 61.3% | 62.1% | 61.0% | 63.6% | 63.6% |
| Earlier (both seats XMage) | 59.6% | 60.9% | 60.6% | 62.8% | 63.5% | 64.4% | 64.4% | 65.2% | 66.0% |

All 32 marks from 50 to 265: the highest is 63.8% (block 210); from 220 on, 60.7-63.7%.

### Net-8 on Jack's CPU trainer, legacy combat, vs A48

A rerun from scratch with legacy combat for every seat (`compare-n8legacy/`), to block 95 of 100 (its pod was stopped
from outside). It reached 48.5% at block 10, 53.2% at block 20, 57.4% at block 40, 60.7% at block 80 and 58.8% at
block 95. The earlier run, with XMage combat for both seats, reached about 59-60% at block 100. Under XMage combat A48
was handicapped as much as net-8, so this matchup was not much affected.

## The matched runs

Both arms: from scratch; PPO with lr 1e-4, minibatches of 64 whole decisions, clip 0.2, **2 passes** per update, one
update per 1,620-game block; opponents self 30%, previous block 50%, g115 20%; 9 decks, both seats; each net on a GPU
server (`gpu_server.py` for entities, `server.py` for net-8). The only differences are the net, its encoder and the
combat format its encoder reads. Both arms evaluate against g115 every 5 blocks and against a second release every 25
(Basilisk 1, then Basilisk 2 from 2026-12-07, filled in at every earlier 25-block mark).

The entities encoder here is the audited one (commit 5ece807bc): see
[changes beyond the spec](#encoder-changes-beyond-the-spec).

### Against g115 (Archon 3)

1,944 games per evaluation; 95% interval in brackets. "Train" is the block's 324 training games against g115.

| Block | Entities | Train | Entropy | Net-8 | Train | Entropy |
|---|---|---|---|---|---|---|
| 5 | 24.0% | 17.6% | 0.944 | 22.7% | 20.4% | 0.939 |
| 10 | 37.9% [35.7-40.0] | 37.6% | 0.830 | 35.5% [33.4-37.7] | 35.2% | 0.767 |
| 15 | 47.3% [45.1-49.5] | 46.6% | 0.731 | 41.5% [39.3-43.7] | 41.4% | 0.663 |
| 25 | 56.3% [54.1-58.5] | 56.2% | 0.522 | 48.1% [45.9-50.3] | 46.6% | 0.502 |
| 50 | 62.6% [60.5-64.8] | 64.2% | 0.359 | 51.5% [49.3-53.7] | 55.9% | 0.336 |
| 75 | 63.6% [61.4-65.7] | 64.2% | 0.242 | 54.2% [52.0-56.4] | 57.4% | 0.301 |
| 100 | 65.4% [63.3-67.5] | 63.3% | 0.261 | 55.4% [53.1-57.6] | 53.4% | 0.245 |
| 125 | 65.1% [63.0-67.2] | 66.4% | 0.262 | 56.9% [54.7-59.2] | 55.2% | 0.218 |
| 150 | 67.3% [65.2-69.4] | 70.7% | 0.187 | 57.6% [55.4-59.8] | 57.4% | 0.176 |
| 175 | 67.8% [65.7-69.8] | 66.7% | 0.229 | 58.6% [56.4-60.8] | 61.4% | 0.175 |
| 180 | 66.9% [64.8-69.0] | 73.2% | 0.227 | 59.4% [57.2-61.6] | 60.5% | 0.172 |
| 200 | | | | 58.9% [56.7-61.0] | 58.3% | 0.184 |
| 225 | | | | 59.7% [57.5-61.9] | 62.0% | 0.174 |
| 250 | | | | 60.1% [57.9-62.3] | 61.7% | 0.135 |
| 275 | | | | 60.9% [58.7-63.0] | 63.6% | 0.157 |

Highest: entities 68.5% (block 170), net-8 61.3% (block 240).

### Against Basilisk 1 and Basilisk 2

| Block | Entities vs B1 | Net-8 vs B1 | Entities vs B2 | Net-8 vs B2 |
|---|---|---|---|---|
| 25 | 45.3% | 36.6% | 28.0% | 21.1% |
| 50 | 53.9% | 41.0% | 35.4% | 25.7% |
| 75 | 56.6% | 43.2% | 38.5% | 27.4% |
| 100 | 57.7% | 45.7% | 40.1% | 28.1% |
| 125 | 57.9% | 46.5% | 40.0% | 28.6% |
| 150 | 58.6% | 46.8% | 41.6% | 29.5% |
| 175 | 60.8% | 48.9% | 43.2% [41.0-45.4] | 30.1% |
| 200 | | 49.4% | | 30.2% |
| 225 | | 51.0% | | 32.1% |
| 250 | | 51.0% | | 33.2% |
| 275 | | 53.0% | | 33.2% [31.1-35.3] |

Basilisk 2 (`basilisk-2-pauper`) has the same architecture, inputs and initialization files as Basilisk 1 and was
trained in legacy combat, so its seat gets legacy questions; its rebind matched the other releases' feature digests.

### Training health

- **Clip fraction** (share of decisions clipped, over both passes): entities rose from 3.5% at block 1 to 15-16% around
  blocks 12-30, then eased to about 9-10% by blocks 150-160. Net-8 stayed at 6-7.5%, easing to about 5.5%.
- **Entropy** fell at about the same rate in both (table above). Neither collapsed.
- **Speed:** net-8 covered about 1.5 blocks for every entities block.

### Rough placement

From 400·log10(p/(1-p)) against each release's Nov 26 Spellbench rating (g115 1365, Basilisk 1 1444, Basilisk 2 1548):

| | vs g115 | vs Basilisk 1 | vs Basilisk 2 |
|---|---|---|---|
| Entities, block 175 | ~1,495 | ~1,520 | ~1,500 |
| Net-8, block 275 | ~1,440 | ~1,465 | ~1,425 |

The same caveats apply as in the [first findings](entities-findings.md#caveats): our nine decks, our engine commit and
rebound releases, so these are placements from our own games, not ratings.

## The block-181 crash

The entities run failed twice at block 181 with a CUDA out-of-memory error: one scoring request asked for 16.3 GiB,
then 26.9 GiB, on a 24 GiB card. A diagnostic (commit c656d864c) saved the largest state of the failing batch:

- **The batch:** 84 states. The median state has 108 global tokens (MageZero's internal nodes); the largest has 5,234.
- **The state:** a trigger-ordering decision in the combat damage step, with a Faeries board (four Ninja of the Deep
  Hours, three Moon-Circuit Hacker, Faerie Miscreants and others). Seven combat-damage triggers went off together.
- **Why it is huge:** the kernel lists every full order of the pending triggers as one option (7! = 5,040), and the
  port gives each option its own ABILITY node. 5,040 of the 5,234 tokens are those options.
- **Why it runs out of memory:** the server scores a batch as one padded sequence per state, so every state in the
  batch is padded to 5,234 tokens; the attention grows with the square of that. Scored alone, the state needs about
  0.5 GiB. Training already splits its batches by a token budget; scoring does not.

This is the only decision the entity net sees that the kernel lists as every combination. Attack and block subsets
are also listed that way by the kernel, but combat reaches both nets as one-creature-at-a-time questions.
Discard and Fireblast's Mountain sacrifice are asked one object at a time by the kernel itself.

## Encoder changes beyond the spec

The [port spec](entities-faithful-port-spec.md) is Will's design. The x-graph encoder departs from it in these ways:

| Change | Where it came from | Against the spec? |
|---|---|---|
| Trigger order: the net picks among every full order | the original port (2026-12-01) | **Yes.** §3: take the first trigger, no decision. |
| `TriggerOrder@k` edges from each order option to its triggers' sources | encoder audit (5ece807bc) | Builds on the deviation above. |
| `library` edge, full card subtree and `LibraryPosition` leaf for known library cards (either player) | encoder audit | **Yes.** "Library order is never encoded, as in XMage." |
| `revealed` edge and `Revealed` leaf for the opponent's revealed hand cards | encoder audit | No: the spec does not cover it. |
| Effect-choice decision text: the choice's kind plus stable fields, not the kernel's debug text with object ids | encoder audit | No: a port bug fix. |
| Per-seat combat format | combat fix | No: the XMage questions follow §7; the per-seat split is an adapter. |

The audit additions were not reviewed with Will before they were built. The [port spec](entities-faithful-port-spec.md)
records them in "Changes after the encoder audit".

What MageZero's flattening (`flatten_zones("entities")`) leaves of some XMage structure, for reference: the Stack and
Exile zones and the main exile pile stay as tokens but lose every containment edge, so Exile and the main pile are
the same constant token in every state and Stack carries only `StackSize`. A per-card exile pile keeps its `exiled`
edge from the card that made it but is cut from the cards in it. ROOT is a token with the step, turn, decision type
and decision text, linked to entities only through `OptionPile` and `DecisionSource`.

## Mistakes in this stretch

- **The combat confound went unflagged** when the encoder and decision surface were rewritten for XMage combat.
- **Trigger order did not follow the spec**, and a later note in the spec recorded the deviation instead of raising it.
- **Evaluation cadence differed between the arms** at first: net-8 was evaluated every block and never against the
  second release. Fixed before most of the run (commit 306ff3267); both arms then followed one schedule.
- **Scoring had no memory budget**, unlike training, so one large state stopped the run.

## Open items

- **Trigger order.** Will: for now, take the first order automatically for the entity net's seat; later, the same
  interface as scry (a sequence of target picks, each choosing the next trigger). Not implemented; the run stays
  stopped at block 181.
- **Scoring memory.** Splitting scoring passes by a token budget would make the run immune to large states without
  changing any score. Not implemented.
- **The encoder additions above**, two of which go against the spec: keep, change or remove.
- **Open review findings**, including two on the out-of-memory diagnostic, are in the
  [comparison review](entities-comparison-review.md).
