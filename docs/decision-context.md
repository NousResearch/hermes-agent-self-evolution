# Which missing observations could resolve conflicting decisions?

Run `python -m evolution.verification decision-ceiling panel.json`. Keep the existing
`cases` list with `id`, `observation` (SHA-256) and `accepts` (nonempty list of
acceptable actions). Optionally add `context`, keyed by exactly those case IDs:

```json
{
  "cases": [
    {"id":"x","observation":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","accepts":["split"]},
    {"id":"y","observation":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","accepts":["join"]}
  ],
  "context": {"x":{"columns":"4"},"y":{"columns":"3"}}
}
```

Supply 1–10 aligned fields as canonical nonblank strings on at most 512 cases.
Use only information available before acting, never IDs, expected outputs or
labels. Encode absence explicitly when absence itself is observable. Only field
names appear in the report, not their values. The base observation is always
retained. Without `context`, the original output is unchanged.

`base_min_errors` counts unavoidable errors without the fields. The regular
counts describe all fields together. `minimum_sets` lists every smallest field
set reaching that same error floor, even when it is nonzero. `[[]]` means the
extra fields didn't help. Refining groups cannot worsen the bound: the old
action is still available to every subgroup. Count the most widely accepted
action in each whole group; pairwise compatibility alone isn't enough.

Exit 1 holds when conflicts remain; 2 rejects malformed panels. Exit 0 only
permits screening. A unique field per case could memorize all answers. Freeze
field selection, test new cases, and verify consumer behavior before proposing
a change. Ties are not evidence of interchangeable semantics.

## Discover fields from structural differences

Instead of `context`, pass `records` keyed by case ID, each value a JSON object
observed before the decision. `discover(records)` derives columns without reading
labels. It distinguishes absent fields from null, true from false, integers from
floats, and empty from populated strings, objects and arrays. Numeric magnitudes,
string contents and nested keys are ignored. Constant columns are discarded.
At most 128 distinct input names and 10 varying columns are supported. Identical
shapes need no additional field; the original error bound still applies.

Use only trusted schema keys: names can appear in the output. For sensitive
payloads run discovery locally and supply the resulting nonempty `context` only.
Screening labels still select the best subsets. Recheck selected names against
other inputs: an optional completion hint is not a reliable success indicator.
## When a reread is always allowed

Add `"recheck": "read"` to the panel if every case accepts `read` as an
alternative to a direct decision. A group with alternatives `edit/read`,
`edit/read`, `leave/read` has zero errors but **three** required rereads:
no direct action is common to all three and a policy cannot identify the
minority from the shared input. A singleton that only accepts `read` also
requires a reread. A missing fallback in any case rejects the panel.

In this mode `min_rechecks` counts cases, not groups. With extra fields,
`base_min_rechecks` is the floor before adding them and `minimum_sets`
minimizes field count at the full panel’s reread floor. Error metrics and
CLI exit status still describe accepted decisions, including the fallback.
The bound uses hindsight on the supplied panel: it does not infer the rule,
prove that rereading resolves a task, measure actual savings, or justify
skipping verification on new data. Use only fields available before acting.
