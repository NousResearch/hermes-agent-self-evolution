# Can a three-arm pilot separate the intervention from its predecessor?

Run before spending: `evolve verify three-arm-order plan.json` checks direct contrasts under pair-specific carryover. Use execution order, one consecutive triple for each distinct case on each route. Every row is `[case, route, arm]` with three nonempty, non-whitespace-only strings. Each triple must keep one exact `(case, route)` pair, contain three distinct arms, and use the same sorted arm set as the first triple. Cases may not repeat on a route, and all routes need the same cases. For example, for a no-skill / pointer / embedded-skill pilot:

```json
{"losses": 0, "rows": [
  ["edit", "route", "none"], ["edit", "route", "pointer"], ["edit", "route", "skill"],
  ["move", "route", "pointer"], ["move", "route", "skill"], ["move", "route", "none"],
  ["read", "route", "skill"], ["read", "route", "none"], ["read", "route", "pointer"]
]}
```

The panel requires exactly `rows` and `losses`. `losses` accepts any nonnegative 64-bit JSON integer (`0..=u64::MAX`, matching the strict JSON parser); booleans, floats, strings, and negative integers are invalid. The rows form a nonempty array whose length is divisible by three. Duplicate JSON keys are rejected.

Per route, assume a separate intercept per case, common effects of position and arm, and arbitrary extra effects for each ordered pair of successive arms. The first position starts clean. Do not use this rule when cache or treatment effects cross case boundaries, cases have different treatment effects, or only part of a triple is lost. This is an offline design diagnostic, not a correction for missing outcomes.

`distance` is the fewest whole cases whose deletion makes at least one direct pairwise contrast unidentifiable. It is zero if this is already true. `identified` requires positive distance on every route. `robust` requires every distance to exceed `losses`. The output reports `blocks` and `distance` for each route with deterministically sorted JSON keys. Exit 0 for robust, 1 otherwise, 2 for malformed input or a read error. The example has distance one: to tolerate one lost case, add three independent cases in the same three orders. Repeating measurements of the same case does not add independent evidence. Distinct labels alone do not establish independence. Passing does not certify power, transfer, execution order, route identity or measured savings.
