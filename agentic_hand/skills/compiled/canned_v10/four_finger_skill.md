---
layer: compiled_four_fingers
bundle: canned_spat_v10
task: canned_food_tray_arrangement
embodiment: dexterous_robot_hand
version: v10
parent_bundle: /mnt/hwdata/zly/agentic_hand/skills/compiled/canned_spat_v9
---
# Four-Finger Private Skill — Exterior Access and Retained Support

## Contract and tactile checks
- Control I/M/R/L roles and forces, finger_spread_deg, preload_bump_deg and hold_tighten_deg only; F tuples are I/M/R/L in N.
- Bounds: F=0.2–3.8 N; spread=-12–15°; preload=12–26°; hold=0–6°. Use at least two non-retract_avoid fingers.
- Default roles: I/M=primary_oppose, R/L=cradle_support; overrides follow.
- J4 mapping for spread s: I/L=-s, M/R=-0.35s; positive fans, negative narrows.
- Preload adds flexion to current commands with J4 fixed; hold adds held flexion. Keep hold=0° when firm.
- Seat on accessible exterior patches; clear interiors, tapered walls, rims, folds, tray walls and neighbors.
- Read all 12 phalanges at closure and lift; track radial I+M versus ulnar R+L without forcing equal sums.
- Rescue gate: fewer than two opposing fingers at >=0.30 N; or max finger >12 N carrying >=75% of total 4F load; or max finger >45 N.
- Distributed firm wraps fast-path to lift; apply no three-finger minimum or universal 10 N wedge cutoff.
- [TACTILE-ATTESTED] Acquisition requires positive lift with retained contact; closure pressure and fast-path status alone are insufficient.
- [TACTILE-ATTESTED] Zero retained force requires refreshed exterior access, depth or sector before recapture, not stiffness-only repetition.

## Master Chef can — left
- Phase-1 INITIAL: F=(3.4,3.4,3.0,2.8), spread=6°, preload=22°, hold=0°; default roles.
- Preserve the working initial sidewall wrap below rims and initial supported-release settings.
- Recovery: use the same numeric tuple only after remapping pads around the observed body axis onto a fresh accessible sidewall sector.
- Place I/M distal pads on accessible radial sidewall patches and little on a separated exterior patch; keep unloaded fingers off rim edges.
- [TACTILE-ATTESTED] Retained recovery can use I/M/little distal contact with negligible ring load; index-only distal contact is insufficient.
- [TACTILE-ATTESTED] Multi-finger retention through correction does not establish uprightness. Keep hold=0° when firm and report persistent inversion/tilt conflict.

## MSG bottle — left
- Phase-1 INITIAL body band below shoulder: F=(3.8,3.8,3.6,3.2), spread=8°, preload=26°, hold=0°; default roles.
- Keep radial and ulnar patches on the exterior, outside shoulder and edge envelopes.
- Necessary held correction: F=(3.0,3.0,2.8,2.6), spread=8°, preload=20°, hold=0°.
- Preserve retained support; localize rising little pressure without adding flexion to a firm wrap.
- Fallen recovery: remap the body band to the current bottle axis, clear shoulder/table/tray interference and seat separated radial and ulnar patches on a new exposed sector.
- Use the INITIAL tuple on that refreshed geometry; require retained lift before any held correction.

## Milk box — right
- Phase-1 INITIAL opposing panels below folds: F=(3.0,3.0,2.6,2.4), spread=6°, preload=22°, hold=0°; default roles.
- Keep R/L on broad panels away from corners and carton gaps.
- Use the same tuple for necessary held correction; keep hold=0° when firm.
- Fallen recovery remaps opposing panels to the observed carton attitude.

## Potted meat can — right
- Phase-1 INITIAL: F=(2.7,2.8,0.2,1.2), spread=6°, preload=12°, hold=0°.
- Roles: I/M=primary_oppose, R=retract_avoid, L=cradle_support.
- Seat I/M pads on accessible broad exterior patches, retain separated little support and clear ring from edge interference.
- [TACTILE-ATTESTED] Retained lifts can become ring/little-dominant with I/M unloaded; retract_avoid does not guarantee zero ring contact.
- Inspect actual retained support and concentration; do not force four loaded tips, equal group sums or mandatory radial retention.
- Preserve capture settings through necessary held correction; hold=0° when firm.
- After slip, veto or empty lift, remap patches to current attitude and expose a genuinely fresh sector before recapture.

## Supported unloading and efficiency
- Release: F=(2.1,2.1,2.1,2.1), spread=0°, preload=18°, hold=0°; default roles.
- Maintain exterior support until the upright base is supported in a separated tray footprint; clear finger envelopes from rims and neighbors and unload without a unilateral push.
- Persistent post-placement contact means still held: preserve the wrap and report the spatial discrepancy rather than increasing clamp.
- [TACTILE-ATTESTED] Free pads and zero release load require corroborating base support, tilt <=25°, boundary clearance, spacing and settling.
- Preserve verified placements; continue concrete geometry-refreshed captures for unfinished/displaced objects while budget remains.
- Skip redundant retract_arm, zero-displacement move_held, move_held before open-space placement and repeated unchanged level/unloaded corrections.

## Eliminated hypotheses
- Exclude unchanged-access chef/MSG fallen retries using force, spread or preload changes alone; preserve their working INITIAL recipes on initial geometry.
- Exclude chef recovery-release certification from retained force or unchanged correction loads; require actual upright support.
- Exclude meat active-ring four-distal/heel/upper wraps at spread=15°, preload=20° and force escalation without structural access change.
- Exclude meat little-retracted unchanged-access recovery; retain little support while clearing ring interference.
- Exclude MSG narrow/negative spread, acquisition preload=12–18°, radial-only recovery and closure-only acceptance.
- Role labels, held flags, balanced group sums and zero release load do not prove clearance or stable placement.
