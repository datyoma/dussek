# Contact stability and the `stable_hardness` shortcut

`Voice::strike` calls `stable_hardness` before starting the real hammer contact. A
hammer contact is integrated explicitly sample by sample (`Contact::sub_step`), so a
felt that is too stiff for the step size can make the hammer/string coupled system
diverge before the contact ends. Previously, any strike with `hardness > 1` or
`dp > 0` ran a complete scratch contact (`Voice::probe`) up to `BACKOFF_TRIES = 24`
times, backing the stiffness off by `STIFFNESS_BACKOFF = 0.7` until the scratch
contact held.

In the live plugin (default Condition 10 %) this probe ran on the main audio thread
even though the felt stiffness was only slightly above 1, because Condition 10 %
sets `voicing_wear = 0.05`: keys with a positive per-key voicing draw get
`hardness > 1`, which triggered the probe. The probe was a noticeable serial part of
the attack stage.

## Stability bound already used by the contact step

`Contact::start` computes `contact_ratio` and chooses the number of sub-steps from
it. For a felt with exponent `p` and scaled hardness `H`:

- The maximum possible compression on rigid strings follows from hammer kinetic
  energy:
  `delta = ((p + 1) * M_H * speed^2 / (2 * sum_i H K_i))^(1/(p+1))`.
- The maximum tangent felt stiffness at that compression, including the stiff core
  term, is
  `k_i = p H K_i delta^(p-1) + p H K_c,i max(delta - d_c, 0)^(p-1)`.
- An upper bound on the squared highest coupled contact frequency is
  `Lambda = max_i(k_i) phi^2 / M_mod + sum_i(k_i) / M_H`.
- Define the dimensionless explicit-step ratio:
  `ratio = dt * sqrt(Lambda) / 2`.
- `Contact::start` uses
  `substeps = clamp(ceil(ratio / CONTACT_RATIO_MAX), 1, MAX_SUBSTEPS)`
  with `CONTACT_RATIO_MAX = 0.5` and `MAX_SUBSTEPS = 64`, and integrates the
  contact at `h = dt / substeps`.

The sub-step size is therefore chosen so that the effective ratio

`rho = ratio / substeps`

is at most `0.5`, unless the sub-step count hits the cap of 64. The explicit
central-difference contact is stable while this ratio is below 1 (the original
design notes put the instability threshold around 0.8 and use 0.5 with margin).
The bound uses the peak tangent stiffness at the energy-bounded maximum
compression. For physical felt (`p > 1`, positive core stiffness), the tangent
stiffness increases with compression, so compression cannot exceed `delta` and this
is a conservative stiffness bound.

For any `ratio <= CONTACT_RATIO_MAX * MAX_SUBSTEPS = 32`, the cap is not active:
`substeps >= ratio / 0.5`, so `rho = ratio / substeps <= 0.5`. In that region the
first probe would necessarily succeed; running the full scratch contact only
repeats a stability check that the sub-step selection already guarantees.

## Shortcut

`Voice::stable_hardness` keeps the existing immediate return when
`hardness <= 1.0 && dp <= 0.0`, then computes the same `contact_ratio` that
`Contact::start` will use:

```rust
let scaled = hardness * 5e-4f64.powf(-dp);
let p = note.felt_p + dp;
let ratio = contact_ratio(note, self.kn, speed, scaled, p, self.dt);
if p > 1.0
    && ratio.is_finite()
    && ratio <= CONTACT_RATIO_MAX * MAX_SUBSTEPS as f64
{
    return hardness;
}
// fallback: run the scratch contact and back off as before
```

`p > 1.0` guards the monotone felt-force argument; non-finite values fall back to
the probe. When the shortcut returns, the real `Contact::start` later uses the same
formula and chooses the same sub-step count.

The shortcut is **bit-exact** relative to the old behavior whenever the first
probe would have succeeded: the probe only writes to the scratch `self.probe` and
returns the unchanged hardness; the real voice/contact/mode state is not modified
until `Contact::start`. The fallback probe and backoff remain in place for:

- `ratio > 32` (the 64-substep cap is active and `rho > 0.5`),
- `p <= 1` or non-finite bounds,
- future contact models or extreme custom felt/core combinations that violate the
  assumptions above.

The extra cost on the shortcut path is one `contact_ratio` evaluation: a few
per-string operations plus the `phi_h^2` sum over `kn` partials. That is tiny
compared with the full probe's `substeps × contact_samples × strings × partials`
updates.

## Validation

During development the probe result was swept across all 88 keys of Grand A at
33075 Hz:

- Grand A, speeds 0.5–8, hardness 0–24 dB, `dp` 0–0.6:
  24,816 active cases, zero first-try failures, zero backoffs, max `ratio` 3.80.
- 15 hammer-piano instruments (Grand A–I, Uprights A–D, Italian, French),
  speeds 0.5–10, hardness 0.1–24 dB, `dp` 0–0.6:
  42,240 cases, zero failures, max `ratio` 5.34 (`upright_a`), max substeps 11.
- Grand A extreme range, hardness up to +48 dB, speed 16, `dp` 1.0:
  7,392 additional cases, zero failures, max `ratio` 11.88.

Thus every realistic/valid plugin configuration is far below the 32 threshold,
while genuinely extreme cases still reach the probe fallback. The unit tests in
`engine/src/voice.rs` compare `stable_hardness` with the original full-probe loop
over a representative grid and assert the fallback path is exercised above the
substep cap.
