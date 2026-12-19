import Std

-- Fixed specification. The charge excludes presentation (footer and line snapping).
def charge (xs : List Nat) (c : Nat) := (xs.map (min c)).sum

theorem monoCharge (xs : List Nat) {a b : Nat} (h : a ≤ b) : charge xs a ≤ charge xs b := by
  induction xs with
  | nil => simp [charge]
  | cons x xs ih =>
    change min a x + charge xs a ≤ min b x + charge xs b
    omega

theorem shareFits (xs : List Nat) (s : Nat) : charge xs s ≤ xs.length * s := by
  induction xs with
  | nil => simp [charge]
  | cons x xs ih =>
    change min s x + charge xs s ≤ (xs.length + 1) * s
    rw [Nat.add_mul, Nat.one_mul]
    omega

-- Upper midpoint; the interval shrinks on either branch.
def cap (xs : List Nat) (budget lo hi : Nat) : Nat :=
  if lo < hi then
    let m := (lo + hi + 1) / 2
    if charge xs m ≤ budget then cap xs budget m hi
    else cap xs budget lo (m - 1)
  else lo
termination_by hi - lo
decreasing_by all_goals omega

theorem greatestFit (xs : List Nat) (b l u : Nat) (order : l ≤ u) (fits : charge xs l ≤ b) :
    l ≤ cap xs b l u ∧ cap xs b l u ≤ u ∧ charge xs (cap xs b l u) ≤ b ∧
    ∀ k ≤ u, charge xs k ≤ b → k ≤ cap xs b l u := by
  induction l, u using cap.induct xs b with
  | case1 l u lt m ok ih =>
    rw [cap, ite_eq_left lt, ite_eq_left ok]
    obtain ⟨h1,h2,h3,h4⟩ := ih (by omega) ok
    exact ⟨Nat.le_trans (by omega : l ≤ m) h1, h2, h3, h4⟩
  | case2 l u lt m bad ih =>
    rw [cap, ite_eq_left lt, ite_eq_right bad]
    obtain ⟨h1,h2,h3,h4⟩ := ih (by omega) fits
    refine ⟨h1, Nat.le_trans h2 (by omega : m - 1 ≤ u), h3, ?_⟩
    intro k _ hk
    have h : k < m := by
      apply Nat.lt_of_not_ge
      intro nh
      exact bad (Nat.le_trans (monoCharge xs (by omega : m ≤ k)) hk)
    exact h4 k (by omega) hk
  | case3 l u stop =>
    rw [cap, ite_eq_right stop]
    exact ⟨by omega, order, fits, by intros; omega⟩

theorem summaryBudget (xs : List Nat) (share ceiling : Nat) (h : share ≤ ceiling) :
    let c := cap xs (xs.length * share) share ceiling
    share ≤ c ∧ c ≤ ceiling ∧ charge xs c ≤ xs.length * share ∧
    ∀ k ≤ ceiling, charge xs k ≤ xs.length * share → k ≤ c :=
  greatestFit xs _ _ _ h (shareFits xs share)

#print axioms summaryBudget

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    match (line.trimAscii.toString.splitOn " ").map String.toNat! with
    | s :: u :: xs => IO.println (cap xs (xs.length * s) s u)
    | _ => throw (IO.userError "expected share ceiling lengths")