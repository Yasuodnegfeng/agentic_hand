---
layer: compiled_thumb
bundle: canned_spat_v10
task: canned_food_tray_arrangement
embodiment: dexterous_robot_hand
version: v10
parent_bundle: /mnt/hwdata/zly/agentic_hand/skills/compiled/canned_spat_v9
---
# Thumb Private Skill — Retained Pads, Full-Axis Gates, Supported Release

## Ownership and runtime geometry
- Left: master-chef can and MSG; right: milk box and potted-meat can. Control thumb anchors, opposition, clamp, depth, radial/lateral seat, yaw and wrist only.
- Refresh object axis, exposed face normal, reachable pad corridor and support plane; use object-relative geometry.
- Grasp opposition 30–58°; clamp 1.2–3.8 N; radial inward −3.5 to +3.5 cm; lateral −3 to +3 cm. Default radial/lateral=0.
- Depth: upright top_center 0.8–4.5 cm; rim or low-profile elongated objects with half-height <3.5 cm 0.8–3.0 cm.
- In cm: upright top_center z=max(cz+0.5,top−depth); low-profile z=cz+0.2−(depth−1.8); rim z=z_rim−depth. Select the actual branch first.
- Yaw: left top_center −50 to +20°; right top_center −20 to +50°; rim −45 to +45°. Use the exposed corridor within bounds.
- Wrist pitch −15 to +45°, roll −25 to +25°. Inspect clamped_params; correct geometry instead of increasing saturated commands.

## Master-chef can — source sidewall [TACTILE-ATTESTED]
- INITIAL: exterior sidewall, opposition 44°, clamp 2.0 N, depth 2.4 cm, local-normal yaw starting at 0°, pitch −4°, roll +3°.
- Preserve this 8/8 source acquisition and working first-placement recipe; later disturbance does not justify stronger source squeeze.
- If failed acquisition leaves the can upright: refresh sidewall seat; start opposition 48°, clamp 2.2 N, depth 3.6 cm, yaw 0°, pitch +8°, roll −3° on upright top_center.
- For fallen recovery, rebuild exposed sidewall anchor and support clearance before applying the source preload; recompute branch height and reachable local-normal yaw, rather than repeating the old descent.
- Middle-pad retention is valid: diagnostic recovery 2.14→13.62 N retained an inverted can. Check its full axis before transfer.

## MSG — broad-body preload [TACTILE-ATTESTED]
- Seat broad body below the shoulder, clear of cap and silhouette edges.
- INITIAL: opposition 58°, clamp 3.8 N, depth 2.9 cm, local-normal yaw starting at 0°, pitch 0°, roll 0°. Preserve the 8/8 initial acquisition.
- When base alignment needs correction: opposition 47.8°, clamp 3.8 N, depth 2.9 cm; apply one measured signed wrist correction.
- Carry corrected loaded wrist through descent; check its reachable yaw/corridor before releasing near wrist limits.
- After a fall, reconstruct an exposed broad-body pad corridor clear of cap and support; recompute branch height before reusing broad-body preload. Change anchor/azimuth after zero retention, not squeeze alone.

## Milk box — broad face below flap [TACTILE-ATTESTED]
- Seat distal-to-middle pads on the broad face below the flap, clear of corners and proximal edges.
- INITIAL: opposition 53°, clamp 1.4 N, depth 3.0 cm, face-normal yaw starting at 0°, pitch 0°, roll 0°.
- For tilt >25° or necessary base alignment: opposition 53°, clamp 2.1 N, depth 3.0 cm and one measured wrist correction; verify retention and tilt ≤25°.
- Preserve corrected loaded wrist during supported descent; refresh posture and height after a fall.

## Potted-meat can — rescue-seeded distal corridor [TACTILE-ATTESTED]
- INITIAL: opposition 40°, clamp 1.7 N, depth 3.0 cm, inward +0.4 cm, lateral 0, yaw −5°, pitch 0°, roll 0°.
- Seat broad distal pad on the exposed broad side, clear of rolled rim and support-plane obstruction; retain this successful negative-yaw corridor.
- Current lifts retain 7.49–11.39 N over 17.3–18.3 cm; preserve the recipe despite logged descent errors when retention and lift are healthy.
- Nearby rescue seats: opposition 37–40°, clamp 1.7 N, depth 3.0 cm, inward 0–0.4 cm, yaw −10 to −5°, neutral wrist.
- At depth 3.0 cm low-profile z=cz−1.0 cm; rim z=z_rim−3.0 cm. Reconstruct posture after disturbance; accept healthy pad migration without mandatory middle/proximal contact.

## Probe, full-axis orientation and recovery
- Pre-lift rescue triggers: thumb <0.35 N or >9.5 N, shift >2.8 cm, tilt delta >12°. Preserve healthy fast paths; retained loads may exceed probe thresholds.
- Zero contact: realign anchor/height. Edge spike: change pad corridor, azimuth or height. Closure-to-zero retention requires geometry refresh, not another unchanged force/depth sweep.
- Accept acquisition only with held=True, positive lift beyond noise and retained thumb load >0 N.
- Before transfer/release, inspect full-axis tilt ≤25°, not merely small droop/roll components; near-180° inversion can have small components.
- For non-inverted retained objects, positive forward droop needs increased pitch; positive right roll needs increased roll; reverse for negative components.
- Avoid wrong-sign deltas >6° and roll overshoot >10° when |right_roll|<6°. Reobserve after one correction.
- For inversion or correction beyond wrist travel, restore stable support and rebuild a sidewall regrasp with a changed object-relative seat/wrist; dispatch a support-assisted orientation sequence, not repeated saturated leveling or a nominal completed release.

## Supported release and efficient continuation
- Preserve working first placements; protect their footprints during every later approach with reachable thumb yaw/wrist and rim/neighbor clearance throughout descent.
- Preserve loaded opposition/wrist until full-base tray support. Then release: opposition 43°, clamp 2.1 N, depth 1.8 cm, radial/lateral 0, inherited reachable yaw/wrist.
- On large IK error, drift, wrist-limit proximity or PLACE_IK_UNREACHABLE, reobserve actual support and load; replace failed yaw/wrist/corridor geometry before retrying.
- Verify released state, contained separated footprints, tilt ≤25° and unchanged pose across successive observations; zero thumb force is not completion.
- Leave confirmed stable upright tray items untouched. Skip redundant leveling, zero-displacement staging, move_held before open-space placement and retracts after auto-retraction.
- Continue concrete geometry-refreshed attempts on unfinished required objects while budget remains; never abandon after one or two failures.

## Eliminated Hypotheses
- Retire unchanged shallow/positive-yaw meat rim sweeps, pitch +10° loops, force-escalated wedges, proximal-heel/opposite-face-wrap claims and mandatory pad dominance.
- Retire unreconstructed fallen-chef/MSG yaw-depth-force sweeps, unchanged MSG low-body/recenter or roll-in recipes, and nominal depth escalation past branch ceilings.
- Retire inverted-can small-component leveling/release loops and repeated unreachable placement geometry; require full-axis orientation and changed support/regrasp structure.
- Never certify acquisition from closure peaks or held=True alone, nor upright supported completion from release force alone.
