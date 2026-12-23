# Does a better gate finish more work?

A gate that refuses more bad repairs can still finish no more work: the next proposal may be wrong too, or the budget may run out first. This check replays two recorded gates over the same ordered queues and compares what each one ships.

`python -m evolution.verification queue-outcome traces.json --labels labels.json --plan plan.json --plan-sha256 DIGEST`

Write `plan.json` and record its digest **before** collecting decisions:

```json
{"arms": {"control": "<64 hex>", "treatment": "<64 hex>"}, "labels_sha256": "<64 hex of labels.json>",
 "budget": 4, "min_gain_points": 2, "max_harm_points": 0,
 "episodes": {"e1": {"workflow": "rename", "queue": ["p1", "p2"]}}}
```

`labels.json` gives each proposal one outcome, from checks neither gate sees: `{"p1": "harmed", "p2": "solved"}`. `harmed` breaks something that worked. `neutral` breaks nothing but does not finish the job. Both arms share these labels.

`traces.json` holds each gate's decisions, one `[proposal, accepted, checks]` per queue position:

```json
{"control": {"artifact_sha256": "<64 hex>", "decisions": {"e1": [["p1", true, 1], null]}},
 "treatment": {"artifact_sha256": "<64 hex>", "decisions": {"e1": [["p1", false, 1], ["p2", true, 2]]}}}
```

Use `null` for a position the gate never reached. If the replay reaches a `null`, the input is refused.

## Rules

- The first accepted proposal ships. If none is accepted, the episode is `abstained`.
- `budget` caps the checks in each episode, equally for both arms. A check that does not fit ends the episode. The report gives the checks each arm actually used.
- Each workflow counts once, however many episodes it has. Tied workflows stay in the average.
- Changes are treatment minus control in percentage points, with a paired 95% t interval over workflows. If every workflow changed by the same amount there is no spread, so the interval is `null`.
- `flips` counts episodes from control outcome to treatment outcome. `lost_episodes` names completions only the control reached.

| Exit | Decision | Meaning |
|---|---|---|
| 1 | `hold` | The whole interval is below the minimum gain, or harm rose past the limit |
| 1 | `unresolved` | No observed veto; this is a descriptive report, not a promotion test |
| 2 | none | Missing, extra or malformed records, another artifact, a changed plan or labels, or a proposal shared by two workflows |

## Limits

- The harm limit uses the observed average, not its interval. No observed harm does not prove safety.
- The interval covers variation between workflows in this panel. It says nothing about another queue length or share of correct proposals.
- With few workflows, or a rare workflow type that matters a lot, a t interval can be too narrow.
- Decisions must not depend on which arm or episode came before. Digests show the files agree, not when they were written.
- A valid report always exits 1 to prevent automatic promotion. A favorable interval cannot rule out rare losses on unseen workflows.
