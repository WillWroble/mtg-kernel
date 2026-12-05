# Entity net vs net-8: findings

Status as of 2026-12-05, about 22:00 UTC. The entities main run is at block 247 and still training. A two-pass side
run is at block 206. Net-8 finished at block 100. Numbers come from the result files on the run volume
(`compare-a48/` and `compare-e2/`), the commits on this branch and the session record.

Related docs: the [port spec](entities-faithful-port-spec.md), the [encoder mapping](entities-xmage-encoder-mapping.md)
(written against the first, unfaithful port) and the [living code review](entities-comparison-review.md), which holds
every code finding and its fix.

## Summary

- Will's entity net ("xgraph": MageZero's `NetGraph` fed by a port of his XMage graph encoder) beats net-8 clearly when
  each net trains under its own recipe. Against the same fixed opponents it scores about 13 points higher against A48
  (Archon 1) and about 17 points higher against g115 (Archon 3).
- Entities reached about 73% against A48 and has held about 65% against g115 since block 150. Net-8 reached about 59-60%
  against A48 and 47-49% against g115.
- Block 135 beat Basilisk 1, the strongest public mtg-kernel net, 57.7% of 1,944 games.
- Our rough placement on the Nov 26 Spellbench board is about 1,475-1,500 for entities and about 1,350-1,360 for
  net-8. These are estimates from our own games, not Spellbench ratings.
- Getting there took three things: a faithful port of the input, Will's own network code imported unchanged, and a
  training recipe that suits the net (PPO on whole 1,620-game blocks), plus a lot of plumbing.
- About four days went into dead ends. Several were my mistakes: an unfaithful first port, a logit cap and a learning
  rate change applied to one arm only, and calling the run "flat" too early more than once.

## What was compared

The final design (Will, 2026-12-03) runs each net under its own algorithm. The comparison is "net plus its recipe",
not "net alone with one shared recipe".

| | Net-8 (Jack's baseline) | Entities (xgraph) |
|---|---|---|
| Network | `kernel-policy-value-net-8`, unchanged | MageZero `model.NetGraph` at `ee6876b`, imported |
| Input | net-8's own tensor | Rust port of the XMage graph encoder ([`xmage_graph_v1.rs`](../mtg-kernel/src/xmage_graph_v1.rs)) |
| Trainer | Jack's native CPU trainer, config unchanged | GPU server ([`gpu_server.py`](../python/tools/entity_net_gpu_v1/gpu_server.py)), PyTorch |
| Update | A2C, one Adam step per 10 games (162 per block) | PPO, one update per 1,620-game block |
| Optimizer | Adam, lr 1e-4 | Adam, lr 1e-4, minibatch 64 decisions, 1 pass, clip 0.2 |
| Advantage, loss | GAE gamma 1, lambda 0.9; value coef 0.5; entropy 0 | same |
| Opponents | self 30%, block-start copy 50%, fixed 20% | self 30%, previous block's net 50%, fixed 20% |
| Fixed opponent | A48, then g115 from block 76 | A48, then g115 from block 128 |
| Regularisation | none | leaf dropout 0.1 |
| Start | fresh initialization, seed 1 of this comparison | fresh initialization |

Both arms use XMage-style combat (each attacker picks a defender, each blocker picks an attacker), Will's chosen
standard. With one update per block, the "block-start copy" would be the current net, so entities' 50% slot plays the
previous block's net instead.

Entities' net settings ([`entity_net.py`](../python/tools/entity_net_gpu_v1/entity_net.py) `ARCH`): P2-1 with
`flat_zones="entities"` and leaf dropout 0.1. That is d128, 4 heads, FF 256, two "down" passes, 2 global layers,
legal-only policy, value from the two player tokens, values scaled by 1/20, embed std 0.02, no logit cap. The
"entities" flattening (MageZero `dataset.flatten_zones`) removes the zone nodes and cuts the containment hierarchy
(player to zone to card). Each object keeps its abilities, gets a zone token and, if the decider owns it, an owner
token. Pointer edges (targets, blockers, attachments) stay.

The PPO loss is `ppo_terms` in [`gpu_wire_v1.py`](../python/tools/gpu_wire_v1.py). The ratio is per decision: a
decision with several steps (several targets, blockers one by one) shares one advantage, so a minibatch of 64
decisions holds about 70 states.

## What it took to make the entity net work

**1. A faithful input.** The first port (2026-11-28) built the graph from net-8's feature tensor, with one policy head
and net-8's combat questions. Will rejected it as not his design (2026-12-01). The replacement ports
`StateEncoder.processState` from `WillWroble/mage` branch `graph-encoder` (`9bf6e5ae0c`) rule for rule, with XMage's
exact strings and hash wherever the kernel has the same concept (commit `15f9a5db4`). Where the kernel has no rules
text, names are stable substitutes such as card name plus ability kind and index. Will's choices: hide the opponent's
hand, keep shared leaves, turn kernel-only choices (modes, colors, numbers, options) into ABILITY candidates scored
by the priority head, and add exact per-turn counters (life gained, life lost, tokens created) to the kernel. The
spec lists every gap.

**2. Will's code, not a rewrite.** The GPU server imports `model`, `dataset` and `vocab` from a read-only checkout of
`WillWroble/magezero` at `ee6876b`: hiding the hand, the entities flattening, id mapping, the append-only vocabulary
and `NetGraph` itself. My earlier Rust net and its logit cap were retired. Nothing was pushed to MageZero.

**3. A recipe that suits the net.** Under net-8's recipe the entity net was unstable (see below). Will chose PPO
with MageZero's optimizer settings and one update per block, close to MageZero's 1,600-game generations (commit
`f62862b8a`). Clipping stayed healthy: about 4% of decisions in block 1, about 10-12% in later blocks.

**4. A real fixed opponent.** Every run before 2026-12-03 used an untrained net-8 as the fixed 20% opponent, because
A48 was thought unavailable. A48 turned out to be public (`huggingface.co/mtg-kernel/archon-1-pauper`). Its card list
matches ours, but the card database hash also covers generated rules code, so it would not load.
[`rebind_card_db_v1.py`](../python/tools/rebind_card_db_v1.py) rebinds it to this build, keeping every weight and Adam
value bit for bit. g115 and Basilisk 1 load the same way. They now play under today's rules, not the ones they were
rated under.

**5. Plumbing.** Each item below fixed a real failure or limit:

| Change | Why | Commit |
|---|---|---|
| One GPU process scores games and trains (the "GPU server") | batched scoring; the net stays in memory between update and play | `fffa0667b` and later |
| Trajectory batch cap 4,096 → 16,384 MiB | a whole block is about 4.3 GiB in one update | `e3b5aef37` |
| Episodes per iteration 1,024 → 2,048 | a block is 1,620 games | `5622b6b61` |
| Soft open-file limit raised to the hard limit | "Too many open files" after block 1's update | `aad55e7e5` |
| Checkpoint step count back to one per update | my change to count minibatch steps broke Jack's driver check | `30a384a53` |
| Free prepared chunks and memory after each update | out-of-memory kill in block 14 | `fade8f5f9` |
| Each arm runs its own train-evaluate loop; entities records its fixed-opponent training games | entities waited about 5 min a block for net-8 | `69db3ec1d` |
| Net-8 alone on a CPU pod (`ARMS=net8`) | its GPU sat idle after entities finished block 100 | `e24c9f2f0` |
| git `safe.directory`, then one checkout per pod | a second pod failed on the shared checkout (git status 128) | `629a232b6`, `e22df9508` |
| Choice of fixed opponent, extra panels (`FIXED`, `PANEL_AGAINST`, `PANEL_AGAINST_EVERY`) | switch to g115, Basilisk 1 checks | `4c7a38879`, `e1e8f6985`, `81fdaf8db` |

## Dead ends, confounds and mistakes

1. **The first port was not faithful** (2026-11-28 to 12-01). Graph from net-8's features, one head, net-8's combat
   and partial-decision encoding. Under a shared A2C recipe it lost to net-8 at block 20 (34.6%). These runs were
   stopped and are not comparable with anything later.
2. **Logits blew up, and I capped them.** On that port, logit gaps reached the thousands on about 11% of decisions,
   and leaf dropout at training only seemed to feed it. At my recommendation the entities arm restarted with no
   dropout and logits capped at `10·tanh(x/10)` ("p2-capped", 2026-11-30). The cap was my patch, not Will's design.
3. **The faithful port under net-8's recipe swung and collapsed.** Both arms then shared A2C with 160-game updates
   at lr 4e-4 (16 of Jack's updates merged, lr scaled by √16). That GPU setting departed from Jack's recipe for both
   arms, and I never flagged it as a departure. Entities vs net-8 at the same block, uncapped: 63.9%, 40.8%, 42.1%,
   43.9%, then 22.8% at block 100. Under Will's rule (cap back if below 40%), entities restarted from block 1 with the
   cap: 53.0%, 48.6%, 42.4%, 42.1%, 36.3%. The cap flattened the policy: entropy never fell below 0.54 even at
   temperature 0.05, against net-8's 0.24. Uncapped, entities' entropy swung between 0.22 and 0.50 from block to
   block, while net-8 stayed at 0.14-0.24. Will stopped it: a cap on one arm confounds the comparison.
4. **I then changed the learning rate for entities only** (1e-4, 2026-12-03) and told Will this kept the comparison
   fair. It did not. Adam does not rescale the step for batch size, so entities would have learned about 4× slower
   per block than net-8. Will stopped everything after about one block.
5. **I answered the wrong question on temperature.** Will asked to match the entities policy's sharpness to net-8's
   during training. I only re-evaluated saved checkpoints at other temperatures. Useful as a diagnostic, but not
   what he asked for.
6. **Launch errors** cost three restarts of block 1 or 14: the open-file limit, my untested step-count change (an
   untested change shipped right before launch), and the memory leak.
7. **I read the results badly at times.** Against A48 I called entities "flat since about block 30" and suggested
   stopping. A48 had lost its resolving power: once entities won about 72%, real gains hardly moved it. g115 later
   showed a gain of about 4 points over blocks 100-150. I also called a dip at blocks 79-83 a likely decline (it
   recovered), and read the per-deck split of the 100-vs-50 match as a "skill shift" between blocks (it was deck
   strength: the same pattern shows in every pairing).
8. **My first rating estimate used an older board.** I first anchored on the Nov 15 ladder board (Basilisk 1 at
   1,504), giving 1,525-1,560. The Nov 26 board is the current one, and all ratings there sit lower.

## Results

All full evaluations are 1,944 games: all 81 deck pairings, both seats, a fixed panel of deals. The 95% range is
about ±2.2 points. Training-game records (324 games against the fixed opponent per block) are about ±5 points and
are used only where noted.

### Against A48 (Archon 1)

Entities, every block to 53, then every 5 (from block 54 it recorded its A48 training games instead):

| Blocks | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 | +9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–9 | | 20.9 | 23.8 | 26.5 | 28.1 | 31.7 | 35.0 | 40.3 | 42.6 | 46.9 |
| 10–19 | 50.9 | 54.4 | 54.1 | 55.3 | 58.7 | 61.4 | 62.7 | 63.3 | 63.7 | 64.3 |
| 20–29 | 65.7 | 66.5 | 67.8 | 68.6 | 68.0 | 68.4 | 69.0 | 68.4 | 69.2 | 69.3 |
| 30–39 | 69.2 | 69.9 | 70.2 | 70.2 | 70.5 | 70.2 | 70.7 | 70.8 | 70.9 | 70.2 |
| 40–49 | 71.5 | 70.3 | 71.4 | 70.9 | 70.2 | 70.4 | 69.5 | 71.5 | 71.5 | 71.0 |
| 50–53 | 70.9 | 71.4 | 72.0 | 73.2 | | | | | | |

| Entities block | 55 | 60 | 65 | 70 | 75 | 80 | 85 | 90 | 95 | 100 | 105 | 110 | 115 | 120 | 125 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs A48 (%) | 72.1 | 70.1 | 70.7 | 73.1 | 73.8 | 69.8 | 72.6 | 71.6 | 71.4 | 72.2 | 73.5 | 73.9 | 73.4 | 73.2 | 73.0 |

Net-8, every block to 74 (block 75's A48 training games: 61.7%; from block 76 it trained against g115):

| Blocks | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 | +9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–9 | | 24.8 | 31.7 | 36.4 | 41.4 | 43.6 | 44.2 | 46.7 | 48.3 | 48.4 |
| 10–19 | 49.1 | 49.3 | 50.5 | 48.7 | 50.3 | 51.1 | 50.9 | 52.1 | 46.4 | 51.4 |
| 20–29 | 52.3 | 54.0 | 50.9 | 54.7 | 54.7 | 55.2 | 54.1 | 56.1 | 55.0 | 54.3 |
| 30–39 | 56.1 | 55.1 | 54.9 | 56.3 | 54.9 | 56.0 | 56.5 | 55.8 | 56.2 | 55.9 |
| 40–49 | 57.0 | 57.2 | 58.4 | 58.4 | 57.8 | 57.2 | 56.9 | 58.2 | 57.5 | 58.2 |
| 50–59 | 58.4 | 58.7 | 57.6 | 59.0 | 57.8 | 59.4 | 59.6 | 57.5 | 59.4 | 59.3 |
| 60–69 | 58.6 | 59.4 | 58.5 | 58.7 | 60.5 | 58.3 | 60.5 | 60.2 | 59.6 | 57.9 |
| 70–74 | 60.3 | 59.6 | 60.2 | 59.3 | 59.8 | | | | | |

Net-8 led for the first 9 blocks. Entities' policy stayed near uniform early (entropy 0.99 at block 3, against
net-8's 0.80), then passed net-8 at block 10 and stayed ahead. At equal training games (entities block 75 vs net-8
block 74, each about 120,000 games) the gap is 14 points.

### Against g115 (Archon 3)

The fixed opponent switched to g115 at entities block 128 and net-8 block 76 (Will, 2026-12-05). Entities blocks 50,
75, 100 and 125 were evaluated against g115 retroactively.

| Entities block | 50 | 75 | 100 | 125 | 130 | 135 | 140 | 145 | 150 | 155 | 160 | 165 | 170 | 175 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs g115 (%) | 59.6 | 60.9 | 60.6 | 62.8 | 63.5 | 65.0 | 63.5 | 62.5 | 64.4 | 65.3 | 64.7 | 64.8 | 65.0 | 64.4 |

| Entities block | 180 | 185 | 190 | 195 | 200 | 205 | 210 | 215 | 220 | 225 | 230 | 235 | 240 | 245 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs g115 (%) | 64.5 | 65.2 | 64.9 | 65.4 | 65.2 | 65.9 | 66.4 | 66.0 | 64.8 | 65.6 | 65.0 | 64.6 | 64.9 | 63.6 |

| Net-8 block | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs g115 (%) | 47.7 | 47.0 | 47.2 | 47.0 | 48.0 | 47.6 | 47.9 | 46.7 | 46.9 | 47.4 | 47.4 | 47.1 | 47.1 |

| Net-8 block | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vs g115 (%) | 46.9 | 47.5 | 46.8 | 47.5 | 48.2 | 47.9 | 48.7 | 48.4 | 47.4 | 47.4 | 48.9 | 48.6 | 49.0 |

Reading: blocks 50-100 show no gain (head-to-heads agree, below). Blocks 100-150 gained about 4 points, mostly after
g115 became the training opponent. Blocks 150-245 average 65.0%, every evaluation within 63.6-66.4%. Net-8 averaged
47.6% over blocks 75-100 and may have gained a point at the end.

### Against Basilisk 1

Entities block 135: **57.7%** (55.5-59.9%). By the deck entities piloted (216 games each, about ±6.5 points):
Rally 86.6, Terror 74.5, Elves 59.7, Burn 56.9, Affinity 54.6, Faeries 49.5, CawGates 48.6, Spy 46.8, Wildfire 42.1.
Basilisk 1 trained on all nine decks, so this is the cleanest anchor we have. Net-8 was not evaluated against it.

### Entities head-to-heads (PPO run, 1,944 games each)

| Match | Later block wins | Entropy, later vs earlier |
|---|---|---|
| 75 vs 50 | 51.1% (48.9-53.3) | 0.34 vs 0.39 |
| 100 vs 75 | 50.0% (47.8-52.2) | 0.23 vs 0.34 |
| 100 vs 50 | 50.9% (48.7-53.2) | 0.23 vs 0.39 |

Blocks 50 to 100 sharpened the policy without making it stronger.

### Rating estimate

Gap = 400·log10(p / (1 − p)), added to the anchor's rating on the Spellbench snapshot of 2026-11-26 (Basilisk 3
1,619.5, Basilisk 2 1,547.6, Basilisk 1 1,444.3, Archon 3/g115 1,365.1; A48 is not on that board).

| Net | Anchor | Win rate | Gap | Estimate |
|---|---|---|---|---|
| Entities | Basilisk 1 | 57.7% (block 135) | +54 | ~1,498 |
| Entities | g115 | 65.0% (mean, blocks 150-245) | +108 | ~1,473 |
| Net-8 | g115 | 47.6% (mean, blocks 75-100); 49.0% at block 100 | −17; −7 | ~1,349-1,358 |

So entities sits between Basilisk 1 and Basilisk 2, about 50-75 below Basilisk 2 and 120-145 below Basilisk 3, after
about 324,000 training games at block 200. Basilisk 1 itself trained for 118,584 ten-game steps. The Nov 20 blog puts
the runs after it at 1.59-2.1M steps, about 16M games. Which checkpoint Basilisk 2 is, the blog doesn't say.

## Caveats

- **Estimates, not ratings.** Our panel uses our nine decks and today's engine commit, with every released net rebound
  to our card database. Spellbench's deck set, engine commit and match format differ, and its own ratings carry about
  ±50-60 Elo. Our sampling error is about ±15 Elo per evaluation.
- **Elo is not transitive here.** In our games g115 is only about 80 Elo stronger than A48 (entities at block 125:
  +172 against A48, +91 against g115), while Spellbench's Oct 28 board puts them about 200 apart (1,381 vs 1,179).
- **The anchors have blind spots.** A48 and g115 never trained on Spy or CawGates, both in our panel. Basilisk 1 did.
- **Different recipes on purpose.** The gap measures net plus recipe. We did not test net-8 under PPO, or entities
  under Jack's 10-game A2C. Entities also trained on a GPU, net-8 on a CPU.
- **Fixed-opponent changes mid-run.** The A48 and g115 results are separate series and can't be joined. Net-8 was
  measured against g115 only from block 75; it never trained past block 100.
- **Net-8 is a fresh lineage** (seed 1 of this comparison), not Jack's released lineage, though its recipe is his.
- **Saturating opponents.** Near 70-75% a fixed opponent stops showing gains; g115 at 65% may already be doing the same.

## Open questions and ongoing work

- **Two-pass PPO side run** (`compare-e2/`, from block 200, `PPO_EPOCHS=2`, everything else the same). Block 205:
  **67.1%** (65.0-69.2%) against g115, against the one-pass run's 65.9% at the same block. That is inside the noise.
  Its training-game records for blocks 201-206 are 66.4, 65.1, 64.5, 65.1, 66.0 and 71.9% (block 201 was played by
  the shared block-200 net).
- **Basilisk 1 every 25 blocks** on the main run (`PANEL_AGAINST_EVERY=25`), from block 250 to 400. None has landed
  yet. A closer opponent should show progress that g115 may hide.
- **Exploration bonus (RND).** Will raised it. Entities' entropy fell from about 0.36 to about 0.15 while its g115
  result held, so exploration may be the limit. Deferred at Will's request.
- **Trigger ordering** still goes through option nodes (the net picks the order), where Will's XMage player always
  takes the first trigger. Never decided.
- **Open review findings** are listed in the [comparison review](entities-comparison-review.md).
- **Not yet tested:** whether entities keeps its lead under a bigger budget, as net-8's lineage did over millions of
  steps; and the separate transition-prediction net Will proposed on 2026-12-01.
