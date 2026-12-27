# P122B_LEARNING_JOURNAL

## Reactive Recalculation & State Synchronization
Implementing reactive recalculation required a shift from "request-response" to "revision-aware" state.
- **Challenge:** A user might reject a damage and immediately add a manual price. If the pricing calculation for the rejection arrives after the manual price request started, the UI might flicker between stale and new totals.
- **Solution:** Every state-mutating action in `hitl_store` increments a monotonic `revision`. The frontend tracks the `lastRevisionRef` and discards any network response that has a lower revision than what has already been seen.

## Mutually Exclusive Scenarios
The engine must never sum Repair and Replace for the same detail, but it should allow seeing alternatives when no selection is made.
- **Challenge:** If no scenario is selected, the UI should show both options as possibilities. If one is selected, the other must disappear from the "totals" but the buttons must remain for the user to change their mind.
- **Logic:** `build_repair_cost_estimate` always calculates both `REPAIR` and `REPLACE` scenarios (plus `DIAGNOSTICS` if needed). However, if a selection exists (e.g., `d1: "replace"`), it filters out all repair operations for `d1` from the `REPAIR` scenario. This ensures that the scenarios remain strictly alternative and the "known subtotal" of each scenario only includes its relevant operations.

## Manual Price Applicability
A manual price isn't just a number; it's a commitment to a specific (damage, operation, part) triple.
- **Observation:** When a user changes the damage type from "breakage" to "scratch", a manual price for "replace_part" becomes physically impossible to apply (scratches don't have replace operations).
- **Implementation:** Instead of deleting the manual price (which would lose history), we keep it but the engine returns an `excluded_manual_prices` list with a reason (`operation_not_applicable_after_change`). The UI renders this as a specialized badge, keeping the user informed why their previously entered price is no longer affecting the total.

## UI Phrasing for Alternatives
Interviews and tests showed that users often confuse "Repair" and "Replace" as additions.
- **Refinement:** Added a persistent note: "Ремонт, замена и диагностика — альтернативные варианты: они никогда не суммируются между собой." (Repair, replace and diagnostics are alternative options; they are never summed together). This clarification reduces cognitive load and prevents misinterpretation of the total estimate.
