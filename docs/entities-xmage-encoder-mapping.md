# Entities port vs the XMage graph encoder

Source read: `WillWroble/mage` branch `graph-encoder` at `9bf6e5ae0c` (2026-11-13, "encoder changes"):
`StateEncoder.java`, `FeatureGraph.java`, `ActionEncoder.java`, `LabeledState.java`. Port read:
`mtg-kernel/src/entities_graph_v1.rs` (builds the graph from net-8's decision tensor) and
`entities_net_v1.rs` (the network).

Status words: **same** (the port does what the encoder does), **differs**, **missing** (the port has nothing for it).

## 1. How the encoder builds a state

### Nodes and leaves

- Every node has a type: ROOT, PLAYER, ZONE, STACK_OBJECT, PERMANENT, CARD, ABILITY, or LEAF.
- `addNode` makes an entity node whose own id is its type name, and gives it a `name` leaf: the card name, or the
  ability's text.
- `addFeature(name, parent)` links `parent` to the leaf node keyed by `name`. **One node per name per state**: every
  tapped permanent links to the same `Tapped` node.
- `addNumericFeature(name, n, parent)` does the same, keyed by `name@n`: every power-3 creature links to the same
  `Power@3` node, which carries the value 3.
- Every link has a text label: `NONE` (plain containment), `name`, `static`, `attachment`, `imprinted`, `paired`,
  `exiled`, `defender`, `blocker`, `TARGET@i`, `OptionPile`, `DecisionSource`.

### ROOT (`processState`)

- current step;
- day / night;
- `TurnNumber`;
- the decision type: PRIORITY, CHOOSE_TARGET, CHOOSE_USE, MAKE_CHOICE or CHOOSE_NUM;
- the decision text: the question being asked, as text;
- a `StopChoosing` CARD node: the "choose nothing" option;
- the Exile zone with its exile zones and their cards;
- both PLAYERs;
- the Stack zone;
- `OptionPile` cards (e.g. the cards looked at while scrying);
- the `DecisionSource` card.

### PLAYER (`processPlayer`)

- flags: `InPayManaMode`, `Activating`, `IsActivePlayer`, `IsDecisionPlayer`, `CanPlayLand`;
- numbers: `LifeTotal`, `LibrarySize`, `HandSize`, counters, and mana pool per color (plus conditional mana);
- this turn: spells cast, life gained, life lost, tokens created;
- attachments (e.g. curses), linked as `attachment`;
- the Pass ABILITY node: one fixed id, so both players link to the same Pass node;
- progress through the current multi-step decision (see below);
- zones as ZONE nodes: Graveyard, Hand, CommandZone, Battlefield.
- The opponent's hand cards are encoded when `perfectInfo` is true, which is the default. MageZero's
  `hide_opponent_hand` can cut them at training time.

### PERMANENT (`processPermBattlefield`)

- Card attributes: counters, `PermanentType`, card types, colors, subtypes, mana value and mana symbols. The printed
  card name, printed types and colors are linked as `static`.
- Current attributes: `Tapped`, current types and subtypes; `flipped`, `Monstrous`, `Renowned`, `morphed`,
  `RingBearer`, room doors, …
- Creatures:
  - flags `SummoningSick`, `CanAttack`, `CanBlock`, `PassedInCombat`;
  - numbers `Damage`, `Power`, `Toughness`;
  - while attacking: an `Attacking` leaf, a `defender` link to the player or planeswalker it attacks, and a `blocker`
    link to each creature blocking it.
- **Every ability is an ABILITY node** under the permanent: static, activated and triggered, legal right now or not.
  An ability's leaves:
  - cost texts and mana value;
  - each effect's text;
  - met watcher conditions;
  - `ManaAbility` and `CanActivate` (activated abilities);
  - `ReachedTriggerLimit`, `UsedAlready` and the trigger event (triggered abilities).
- Links to `attachment`, `imprinted` and `paired` permanents and cards, and an `exiled` ZONE for "exile until…"
  cards.

### CARD in hand, graveyard or exile (`processCardInZone`)

- the card attributes as above;
- an ABILITY node for each static, activated and triggered ability usable in that zone;
- in the graveyard and exile, also the cast and play abilities, for cards castable from there.

### STACK_OBJECT (`processStack`)

- `StackSize` on the Stack zone, and `Depth` on each stack object;
- `isController`;
- the source CARD node with its full card subtree;
- the rule text;
- a `TARGET@i` link to each target;
- `Kicks`, cost tags, the selected modes' effect texts, `XValue`.

### Progress through a multi-step decision (`processMicroDecisions`, on each PLAYER)

- **Targets chosen so far:** a `TARGET@k` link from the player to each chosen object or player; k counts how many
  times that target has been chosen.
- **Choices made so far:** a numeric leaf per choice, keyed by the choice's text, with its position in the sequence
  as the value.
- **Yes/no answers so far:** a numeric leaf `true` or `false`, valued by position.
- **Numbers chosen so far:** a numeric leaf per number, valued by position.

### What the policy chooses between (`LabeledState.actionMap`: node id → MCTS visits)

| Decision | Choices |
|---|---|
| PRIORITY | ABILITY nodes, Pass included |
| CHOOSE_TARGET | entity nodes (cards, permanents, stack objects, players), `StopChoosing` included |
| CHOOSE_USE | UseTrue / UseFalse |

## 2. The port against it

| Encoder | Port | Status |
|---|---|---|
| Leaves: one shared node per attribute name (per name and value for numbers), linked from every entity that has it | One private leaf per entity per nonzero column; no leaf is ever updated, so in effect also context-free | differs |
| Leaf vocabulary: the encoder's feature names (rules texts, card types, counter names, …) | net-8's FlatV4 columns, plus a card-id leaf | differs |
| Numbers: raw integer on the leaf | FlatV4's integer ÷ its column scale; the network then scales again | differs |
| Card name leaf on every entity | Card-id leaf on objects; no ability text | differs |
| Every ability of every object is an ABILITY node with cost and effect leaves | ABILITY nodes only for legal actions, leaves from net-8's action columns | **missing** (the abilities a card has but can't use now) |
| Pass: one ABILITY node, linked from both players | one Pass candidate under the deciding player | differs |
| Zones as ZONE nodes; "entities" mode flattens them, with owner and zone leaves | no ZONE nodes; zone and controller are columns | differs |
| Combat: `Attacking` leaf, `defender` link to the player or planeswalker, `blocker` links | attacking / blocking columns, plus net-8's combat relation links (label kept, numbers dropped) | differs |
| Stack object: source card subtree, rule text, `TARGET@i` links, X, kicks, modes | stack objects with net-8's columns and relation links; no rule text | differs |
| Targets chosen so far: `TARGET@k` links from the player | a self-link on the object labelled only "pending" or "private"; **which role it plays is dropped** (port bug) | **missing** |
| Choices, yes/no answers and numbers chosen so far | net-8's ÷ 32 counts on ROOT (selected, remaining, …) | differs |
| Decision type and decision text on ROOT | net-8's step columns on ROOT; no text | differs |
| `StopChoosing` as a choosable node | none: choosing nothing is an action like any other | **missing** |
| `OptionPile` and `DecisionSource` links | not encoded | **missing** |
| Policy: ABILITY nodes at priority; entity nodes for targets; yes/no from CLS | one head over action nodes for every decision; a target is an action node pointing at its entity | differs |
| Value from the PLAYER tokens (`IsDecisionPlayer` picks the sign) | same | same |
| Network: two down passes, sequential local layers, global layer over [CLS + non-leaf nodes], d128 | same | same |

## 3. What a faithful port needs

1. **A graph builder from the kernel's game state that follows `StateEncoder` rule for rule**, in place of the one
   built from net-8's tensor. Its vocabulary is the encoder's: card names, ability texts, effect texts, cost texts,
   counter names. The kernel would have to produce those strings, or ids for them.
2. **The three decision types** with their own choices:
   - PRIORITY over ABILITY nodes (Pass included);
   - CHOOSE_TARGET over entity nodes (StopChoosing included);
   - CHOOSE_USE.
3. **Progress through a multi-step decision** as `TARGET@k` links and position-valued leaves on the player.
4. **The decision text.** The kernel needs its own equivalent of XMage's prompt text, or a structured stand-in.

## 4. Open questions

1. **Declaring attackers and blockers.** This encoder only shows combat *after* declaration (`Attacking`, `defender`,
   `blocker`). In MageZero's MCTS player, is declaring attackers a CHOOSE_TARGET per creature over defenders plus
   StopChoosing? That's the "target decision over players / null" you described. I haven't found the player code
   yet.
2. **Shared leaves for the transition head.** With one shared `Tapped` node, a head on leaf tokens can't say which
   permanent untaps. For self-attention inside each entity, should each entity get its own copy of each of its
   leaves (shared embedding row, separate token)? I read "attributes can no longer be singleton" as yes.
3. **Hidden information.** `perfectInfo` is true by default. Should the port hide the opponent's hand, like
   `hide_opponent_hand`?
