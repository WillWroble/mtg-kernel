# Faithful port of the MageZero entity net: spec for review

Will's settings:
- the P2-1 recipe with leaf dropout 0.1;
- `flat_zones: "entities"`;
- the opponent's hand hidden;
- shared leaves kept;
- GPU only.

Sources followed:
- the XMage encoder: `WillWroble/mage` branch `graph-encoder` at `9bf6e5ae0c`, files `StateEncoder.java`,
  `FeatureGraph.java`, `LabeledStateWriter.java`, `ComputerPlayer.java`, `ComputerPlayerMCTS.java`, `MCTSPlayer.java`,
  `MCTSNode.java`;
- the network and preprocessing: `WillWroble/magezero` branch `graph-encoder-test` at `ee6876b`, files `model.py`,
  `dataset.py`, `vocab.py`.

## 1. Design: run Will's own code wherever possible

| Piece | Where it runs | What it is |
|---|---|---|
| State encoder | kernel (Rust), at the point each decision is encoded, where the full `GameState` is available | a rule-for-rule port of `StateEncoder.processState`. It emits exactly the arrays `LabeledStateWriter` writes: node ids `indexFor(hash64(name))`, values, child/parent edges with hashed labels, and the candidate nodes. The XMage hash is reimplemented and checked against `vocab.feature_id` on a list of strings. |
| Node types, hiding the opponent's hand, entity flattening, id → row | GPU server (Python) | **imported from MageZero**: `dataset.node_types`, `hide_opponent_hand`, `flatten_zones(mode="entities")`, `map_ids` |
| Network | GPU server | **MageZero's `model.NetGraph` itself**, imported, not rewritten (settings in §5) |
| Vocabulary | GPU server | MageZero's `FeatureVocab`: append-only. An id gets a row the first time it is seen, initialised from its own per-id stream (`initial_rows`) |
| Training | GPU server | Basilisk's A2C/GAE settings as before (γ 1, λ 0.9, lr 4e-4, 160 games per update, value coefficient 0.5, entropy 0), with MageZero's heads (§4) |

Each training row stores its graph and the decision type, in place of net-8's tensor. The current entities code, my
Rust NetGraph and the graph built from net-8's features, is retired.

## 2. The encoder, rule for rule

Wherever the kernel has the same concept, the port emits **XMage's exact string**: `PERMANENT`, `Tapped`, `Power`,
`CREATURE`, card names, `{R}`, and so on. The ids then match XMage's. Where it doesn't, a substitute is used, marked **sub**.
**gap** means the kernel has no such data.

**ROOT** (`processState`):
- step name: same string as XMage's `getTurnStepType()`;
- Day/Night: none in these decks;
- `TurnNumber`: yes;
- decision type: `PRIORITY` / `CHOOSE_TARGET` / `CHOOSE_USE` / `MAKE_CHOICE` / `CHOOSE_NUM` (§3);
- decision text: **sub**. XMage's text is the source's rules text plus `":Choose a target:"` plus the target's name.
  The kernel has no rules text, so the same pattern is built from the source card's name, the ability's kind and
  index, and the kernel's target-spec kind;
- `StopChoosing` CARD node: yes;
- Exile zone and its sub-zones, from `exile` and `linked_exile_records`: yes;
- both PLAYERs;
- Stack zone;
- `OptionPile` cards (cards looked at, e.g. while scrying): from the kernel's pending choice when it shows cards from
  a hidden zone;
- `DecisionSource`: the decision's source object.

**PLAYER**:
- `InPayManaMode` and `Activating`: from the kernel's pending cast or activation;
- the micro-decision sequences (§2a);
- the Pass ABILITY node;
- `IsActivePlayer`, `IsDecisionPlayer`, `LifeTotal`, `CanPlayLand`, `LibrarySize`, `HandSize`, counters (poison):
  yes;
- attachments: yes;
- mana pool per color: yes; conditional mana: from `restricted_mana_pool`;
- Graveyard, Hand, CommandZone and Battlefield ZONE nodes. Flattening for "entities" then removes them, as in
  MageZero;
- `SpellsCastThisTurn`: yes;
- `LifeGainedThisTurn`: **gap**. The kernel only records the first gain;
- `LifeLostThisTurn`: **gap**. The kernel only records whether any life was lost. I'll add exact per-turn counters
  to the kernel unless you say otherwise;
- `TokensCreatedThisTurn`: **gap**, same plan.

**PERMANENT** (`processPermBattlefield`):
- the card attributes: counters, `PermanentType`, printed types, colors, subtypes, mana value, mana symbols, the
  name marked `static`;
- `Tapped`;
- current types and subtypes;
- creatures:
  - `SummoningSick`, `CanAttack`, `CanBlock`, `PassedInCombat`;
  - `Damage`, `Power`, `Toughness`;
  - `Attacking`, with a `defender` link to the player or planeswalker attacked, and `blocker` links;
- `attachment` links;
- the `exiled` ZONE for linked exile;
- `Monstrous`: yes;
- flipped, renowned, and the other flags: none in these decks.

**ABILITY nodes, every ability of every object**:
- **Shape:** each ability is an ABILITY node whose `name` leaf is a **sub** for XMage's rules text: the card name plus
  the ability's kind and index, e.g. `Kird Ape#activated0`.
- **Activated:** one node per `activated_abilities` entry. Leaves:
  - cost leaves, one per `CostComponent`, named by its variant (**sub** for cost text), plus mana symbols and mana
    value;
  - effect leaves, named by the `EffectOp` variants (**sub** for effect text);
  - `CanActivate`, from the kernel's activation check, made crate-visible.
- **Mana:** each mana ability is a node with `ManaAbility` and `CanActivate`.
- **Triggered:** one node per `triggers_for` entry. Leaves:
  - the trigger condition variant (**sub** for the trigger event name);
  - `UsedAlready` and `ReachedTriggerLimit`, from `trigger_uses_v1` and the per-turn cap;
  - effect leaves.
- **Static:**
  - one node per keyword in the card's keyword set, named by the keyword, as XMage names keyword abilities;
  - one node per static rule field the card defines, named by the field;
  - **sub**: the kernel has no list of statics, so I list every such field the nine decks use.
- **Spell:** a cast ability for each card in hand, plus graveyard and exile casts (flashback, escape, …) where legal.
  A land gets a play-land ability. This is what XMage's `getPlayableAbilities(zone)` gives a card.

**CARD in hand, graveyard or exile**: the card attributes and their ABILITY nodes, as above.

**STACK_OBJECT**:
- `StackSize` and `Depth`;
- `isController`;
- the source CARD node with its subtree;
- the rule leaf: **sub**, the ability's name as above;
- `TARGET@i` links;
- `Kicks`, from `kicked`;
- cost tags: **sub**, one per optional additional cost paid;
- the chosen modes' effect leaves;
- `XValue`.

**Hidden information**: the opponent's hand is cut by MageZero's own `hide_opponent_hand`, which leaves `HandSize`.
Library order is never encoded, as in XMage.

### 2a. Partial progress (`processMicroDecisions`)

The kernel keeps the deciding player's choices for the cast, activation or effect in progress. They're encoded as
XMage does:
- targets chosen: `TARGET@k` links from the PLAYER, k = how many times that target has been chosen;
- options chosen: a numeric leaf named by the choice, valued by position;
- yes/no answers: a numeric leaf `true` or `false`, valued by position;
- numbers chosen: a numeric leaf named by the number, valued by position.

XMage clears these sequences when the action completes. The kernel's pending context gives the same scope.

## 3. Decisions: kernel action → MageZero decision type and candidates

| Kernel decision | MageZero type | Candidates (graph nodes) |
|---|---|---|
| Pass, PlayLand, CastSpell, PlotSpell, ActivateAbility, ActivateManaAbility | PRIORITY | the matching ABILITY nodes, including the Pass node |
| ChooseTarget, ChooseCostTarget, ChooseEffectTarget, ChooseSpellCopyRetarget, Discard | CHOOSE_TARGET | the target entities (objects or players); `StopChoosing` when the minimum is met (FinishTargetSelection / FinishEffectSelection) |
| Attack (new standard, §7): "which defender does X attack?" | CHOOSE_TARGET, source = X | the defenders X can attack (PLAYER, planeswalkers, battles), plus StopChoosing |
| Block (new standard, §7): "which attacker does B block?" | CHOOSE_TARGET, source = B | the attackers B can block, plus StopChoosing |
| ChooseEffectBoolean, ChooseOptionalCostUse, ChooseMadnessCast, ChooseKicker | CHOOSE_USE | UseFalse / UseTrue |
| ChooseCastMode, ChooseSpellMode, ChooseEffectOption, ChooseEffectColor, ChooseOptionalCostWhich, ChooseSpellCopyPayment | MAKE_CHOICE (ROOT leaf) | one ABILITY node per option, as in Jack's action list, under the decision's source object (else under the deciding player). Its leaves: the option kind, plus the option's value (mode index, color name, cost name). Scored by the **priority** head (Will, 2026-12-01: this fills a gap in the XMage encoder) |
| ChooseEffectNumber | CHOOSE_NUM (ROOT leaf) | one ABILITY node per number, with a numeric leaf for its value; priority head |
| OrderTriggers | none: XMage always takes the first trigger | first trigger, no decision recorded |

A single legal option is taken without a recorded decision, as XMage skips one-option choices.

## 4. Heads and losses

MageZero's heads:
- **priority:** a per-node score over ABILITY candidates;
- **target:** a per-node score over CARD, PERMANENT, STACK_OBJECT and PLAYER candidates, StopChoosing included;
- **use:** `binary_head` on CLS;
- **value:** from the PLAYER tokens.

Each decision trains the head of its type. The policy is a softmax over that decision's legal candidates, the GAE
policy-gradient term. Value is MSE to the return.

## 5. Network settings (P2-1, from MageZero's `arch`)

| Setting | Value |
|---|---|
| `d_model` | 128 |
| `n_heads` | 4 attention heads |
| `d_ff` | 256 |
| `dropout` | 0 |
| `n_passes` | 2 (per-entity rounds) |
| `local` | sequential |
| `directions` | [down, down] |
| `pointers` | down |
| `global_layers` | 2 |
| `global_tokens` | internal |
| `policy_domain` | legal |
| `value_token` | players |
| `value_loss` | mse |
| `value_encoding` | scaled (÷ 20) |
| `embed_std` | 0.02 |
| `leaf_dropout` | **0.1** |
| `flat_zones` | entities |
| `hide_decider` | false |

The player names are dropped as by `--drop-player-names`, as in P2-1. The policy logits are not capped; the earlier
cap was my fix to my port, not part of your net.

## 6. Checks before any run

1. The XMage hash matches `vocab.feature_id` on a list of strings.
2. Hand-built kernel states for each decision type are encoded, and you get a printed graph for each:
   - priority with a castable spell and an activated ability;
   - a spell with two targets, after the first is chosen;
   - attacks after one attacker has been decided;
   - blocks;
   - a yes/no decision.
3. Your `dataset.py` and `model.py` run unmodified on those graphs.
4. A short GPU smoke run: one update of 160 games, the losses finite, and the server's `NetGraph` output equal to a
   fresh `NetGraph` forward of the same checkpoint.

## 7. Decisions (Will, 2026-12-01)

1. **XMage combat as the kernel's standard** for new runs (Will: "I did combat a lot better"), for both arms, so
   net-8 also restarts from block 1:
   - **Attacks:** one decision per eligible attacker, sorted by id: which defender (the player, a planeswalker or a
     battle) it attacks, or none (StopChoosing). This is XMage's `selectAttackersOneAtATime`.
   - **Blocks:** one decision per possible blocker, sorted by id: which attacker it blocks, or none. This is
     `selectBlockersOneAtATime`.
   - Only options that can still finish as a legal declaration are offered.
   - It's built in the kernel's policy layer. The engine's rules and the reference-game replays are unchanged.
   - Saved runs, whose configs lack the new field, keep the old order, so they can still resume.
2. **Choose decisions with no XMage head:** each option is an ABILITY node, scored by the priority head (§3).
3. **Per-turn counters:** exact life gained, life lost and tokens created this turn are added to the kernel's state.
   They change no rules.

## Changes after the encoder audit (2026-12-06)

Will asked that neither net miss information the other gets. Three changes depart from a strict port:

- **Combat style by seat.** The x-graph seat is asked XMage's combat questions; a net-8-family seat (net-8, A48, g115, Basilisk 1) the legacy ones it reads, in the same game (`CombatDecisionsV1` per player, `policy_surface_v5.rs`; `seat_combat` in `entities_compare_v1.py`). Under XMage blocks net-8's pairing input saw no earlier blocker's choice.
- **Trigger order.** The net still chooses the order (§3 had XMage take the first trigger), and each order option now links to its triggers' source objects by position (`TriggerOrder@k` edges); before, every order option looked alike.
- **What the decider knows.** The opponent's revealed hand cards get a `Revealed` leaf and a `revealed` pointer from their player, which MageZero's hand hiding keeps; known library cards (either player's) a `library` pointer and a `LibraryPosition` leaf, as net-8's observation has them.

And one port bug: an effect choice's decision text (target and yes/no purposes) was the purpose's full `Debug` text, whose object ids, fingerprints and paths made it new in every game. It is now the purpose's kind plus stable fields (the scry stage, the cards left to put back, the amount to pay).
