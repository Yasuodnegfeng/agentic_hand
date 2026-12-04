---
layer: compiled_thumb
bundle: canned_food_tray_arrangement_v0
task: canned_food_tray_arrangement
embodiment: dexterous_robot_hand
version: v0
---
# Compiled Thumb Agent Private Skill (Video-Derived v0): `canned_food_tray_arrangement_v0`

> PRIVATE anatomical skill distilled exclusively from observing the **THUMB** in the demonstration video (object-surface contact anchors, fulcrum roles, THJ5 opposition, approach depth, and anti-tilt cues). Entries marked `[OCCLUDED · HYPOTHESIS]` were visually blocked in the demo and MUST be verified against live 3-phalange thumb tactile feedback.

## Thumb Behavior Overview
Across the demonstration, the thumb behaves as a side-wall opposition fulcrum for cylindrical cans and a broad-face stabilizer for the milk box: it closes for lift, maintains moderate palmar opposition and wrist counter-roll during transport, then unloads only after the object base contacts the tray. The exact thumb patches are often occluded, so cylindrical side-wall and box-face anchors remain rollout hypotheses to be attested by distal/mid/proximal tactile loading and absence of slip. Final posture should be open/retracted, with all four objects upright and undisturbed.

## Phase-by-Phase Thumb Contact Anchors
### 1. `01_place_master_chef_can` — target: `obj_002_master_chef_can_2` [PARTIALLY OCCLUDED · VERIFY VIA TACTILE]
- **Visual Evidence Cue**: The left hand visibly approaches and the can is later shown upright in the near image-right tray region, but the final thumb pad on the can wall is partly blocked by the hand/object overlap; the exact pad patch is not directly visible.
- **Contact Surface Anchor**: Hypothesis: thumb pad anchors on the can's outer curved cylindrical side wall, roughly mid-to-upper height, opposite the finger-side clamp; avoid relying on the top lid as the primary load surface.
- **Fulcrum Role**: `primary_oppose`
- **Opposition & Clamp Force Strategy**: Active palmar opposition, THJ5 42-46 deg; target clamp 1.8-2.2 N, increasing briefly if slip is detected, while preserving vertical axis.
- **Approach Depth & Yaw/Rim Cue**: Approach the master chef can from above and slightly camera-near, then seat the thumb pad on the outer curved side wall about 2.0-2.5 cm below the top edge; keep yaw neutral to the can axis and place in the tray's image-right near region.
- **Anti-Tilt & Wrist Orientation Cue**: During the left-hand lift and tray insertion, pitch the wrist slightly toward the object base and roll away from the tray's near rim; keep the thumb fulcrum opposed to the lateral wall so the can does not lean. Suggested ShadowHand transfer: wrist_pitch about -4 deg, wrist_roll about 3 deg, rim/yaw aligned to the can's cylindrical axis.
- **Cross-Embodiment Adaptation (→ ShadowHand)**: Use THJ5 opposition about 44 deg and clamp force about 2.0 N, with a compliant increase only after distal contact is detected; translate this surface anchor to ShadowHand thumb-pad contact rather than copying the human posture.
- **Tactile Verification Target (3-Phalange Private)**: Require distal phalanx pad load to rise first, followed by mid-phalange support; proximal thumb load should remain a stabilizing baseline. Verify opposition engagement without distal slip during lift, then confirm load drops only after base contact on the tray.
- **Failure Modes to Avoid**: Do not anchor on the rim or lid edge alone; avoid excessive near-rim roll, lifting with the thumb too high, tray-rim collision, or release before the can base is flat and stable.

### 2. `02_place_msg_bottle` — target: `obj_171_msg_3` [OCCLUDED · HYPOTHESIS — VERIFY VIA TACTILE]
- **Visual Evidence Cue**: The bottle is visible before and after placement and ends upright behind the can, but the thumb-side wall is hidden by the hand and bottle geometry in the keyframes; side-wall anchoring is an explicit hypothesis inferred from pre-shaping and stable post-placement response.
- **Contact Surface Anchor**: Hypothesis: thumb pad anchors on the MSG bottle's outer curved side wall just below the shoulder/cap transition, not on the cap; the anchor should oppose the finger-side wall contact while preserving upright orientation.
- **Fulcrum Role**: `firm_clamp`
- **Opposition & Clamp Force Strategy**: Moderate palmar opposition, THJ5 44-48 deg; target 1.5-1.9 N clamp, with slight wrist counter-roll if the bottle begins to yaw or lean.
- **Approach Depth & Yaw/Rim Cue**: Approach the MSG bottle from above its near side, align yaw with the bottle's vertical axis, and place the thumb pad on the bottle's curved side wall about 1.8-2.4 cm below its top/shoulder, positioning it in the tray's image-right far region behind the can.
- **Anti-Tilt & Wrist Orientation Cue**: After the master chef can is placed, maintain a short clearance arc over it; keep the wrist slightly pitched toward the MSG bottle and roll outward to prevent brushing or tipping the can. Suggested wrist_pitch about -3 deg and wrist_roll about 4 deg during approach.
- **Cross-Embodiment Adaptation (→ ShadowHand)**: Use THJ5 about 46 deg and clamp force about 1.5-1.9 N because the bottle is lighter; map the soft human side-wall support to a ShadowHand pad contact and regulate force from tactile engagement rather than joint imitation.
- **Tactile Verification Target (3-Phalange Private)**: Check distal thumb contact for a stable side-wall patch, mid-phalanx engagement during transport, and low proximal load. Detect any distal slip or cap-edge contact; after tray-base contact, confirm the side load decays before opening.
- **Failure Modes to Avoid**: Avoid squeezing the cap, contacting only the sloped shoulder, colliding with the already placed can, or releasing while the bottle base is still crossing the tray rim.

### 3. `03_place_milk_box` — target: `obj_151_milk_box_4` [PARTIALLY OCCLUDED · VERIFY VIA TACTILE]
- **Visual Evidence Cue**: The right hand visibly closes around and later places the white box at the image-left near tray position, but the thumb pad's exact broad-face contact is partly hidden by the hand; upright post-placement response is visible.
- **Contact Surface Anchor**: Hypothesis: thumb pad anchors on the milk box's broad side face below the top flap, with the pad centered away from the vertical corner so the box remains supported against tipping.
- **Fulcrum Role**: `primary_oppose`
- **Opposition & Clamp Force Strategy**: Broad-face palmar opposition, THJ5 40-45 deg; target 2.0-2.5 N clamp, with wrist counter-roll maintained through descent to keep tilt under 25 deg.
- **Approach Depth & Yaw/Rim Cue**: Approach the box from its upper side, align the thumb with the broad lateral face rather than a corner, and anchor about 2.4-3.2 cm below the top edge; keep yaw near 0 deg to the box face and place in the image-left near tray region.
- **Anti-Tilt & Wrist Orientation Cue**: For the right-hand milk-box lift, use a slight inward wrist roll to keep the broad box face vertical and a small pitch toward its base; during placement roll away from the tray near rim. Suggested wrist_pitch about -5 deg, wrist_roll about -5 deg relative to the right-hand frame.
- **Cross-Embodiment Adaptation (→ ShadowHand)**: Use THJ5 about 40-45 deg and clamp force about 2.0-2.5 N, distributing thumb pressure over the broad face; ShadowHand should use tactile force regulation to compensate for the box's larger flat surface and possible compliant packaging.
- **Tactile Verification Target (3-Phalange Private)**: Seek a broad distal-to-mid thumb load across the flat face, with proximal load only for stabilization. Verify no edge concentration or distal slip during lift; release when the base load transfers to the tray and the box's vertical response is static.
- **Failure Modes to Avoid**: Avoid corner-only contact, pressing the top flap, over-rolling the box onto a face, scraping the tray rim, or opening before the bottom face is fully supported.

### 4. `04_place_potted_meat_can` — target: `obj_010_potted_meat_can_5` [OCCLUDED · HYPOTHESIS — VERIFY VIA TACTILE]
- **Visual Evidence Cue**: The can is visibly lifted by the right hand and ends upright in the image-left far tray region, but the thumb contact patch is hidden by the can/hand; the side-wall anchor is inferred from the cylindrical object response and stable final placement.
- **Contact Surface Anchor**: Hypothesis: thumb pad anchors on the potted meat can's outer cylindrical side wall below the lid/rim, opposing the finger-side clamp; the lid is a visual reference, not the primary thumb contact.
- **Fulcrum Role**: `anchor_hold`
- **Opposition & Clamp Force Strategy**: Firm cylindrical opposition, THJ5 43-47 deg; target 1.8-2.2 N clamp during transport, then taper below active-grasp level only after the can is upright and static.
- **Approach Depth & Yaw/Rim Cue**: Approach the can from above/near side, anchor the thumb on the outer curved wall about 2.0-2.6 cm below the top edge, and align yaw to the cylinder; place in the remaining image-left far tray region without contacting the milk box.
- **Anti-Tilt & Wrist Orientation Cue**: For the potted meat can, keep the right wrist slightly pitched toward the can base and roll outward during tray insertion; maintain cylindrical-axis yaw and a low side-wall fulcrum to resist roll. Suggested wrist_pitch about -4 deg and wrist_roll about -3 deg.
- **Cross-Embodiment Adaptation (→ ShadowHand)**: Use THJ5 about 43-47 deg and clamp force about 1.8-2.2 N; reproduce the side-wall fulcrum with ShadowHand tactile control, then smoothly lower opposition after base support is confirmed.
- **Tactile Verification Target (3-Phalange Private)**: Confirm distal thumb pad contact on the curved wall, mid-phalange counterload during lift, and proximal stabilization during descent. Watch for distal slip/yaw; verify the thumb load transfers to the tray and then retract clear without disturbing either neighboring object.
- **Failure Modes to Avoid**: Avoid lid-only or rim-only purchase, excessive force that rotates the can, collision with the milk box or tray wall, and premature release while the can is still tilted.

## General Thumb Priors
- Transfer contact geometry rather than human joint angles: use the thumb pad against the object's lateral wall while the opposing fingers provide the complementary side force.
- For upright placement, maintain a low-to-mid side-wall anchor below the top edge, use wrist pitch/roll to keep the object vertical, and release only after the base is supported by the tray.
- Treat hidden thumb contacts as hypotheses; verify distal/mid/proximal thumb loading and slip during rollout.
- Use a moderate palmar opposition posture for active grasps, then reduce opposition and retract clear after stable release.

## Bilateral Force-Closure Reconciliation (Offline Cross-Check)
- **`02_place_msg_bottle`**: Treat the hidden body-wall anchor as unverified. Before lifting, use private pad-pressure and slip evidence to confirm a broad below-shoulder patch and stable opposition without axial migration or yaw; do not compensate for unstable contact by increasing clamp. If opposition cannot be established, unload and reacquire. Release only after independently confirmed base support and stable pose.
- **`04_place_potted_meat_can`**: Replace the mandatory cylindrical-wall assumption with a tactile-confirmed exterior face below the sealed rim, flat or gently rounded as actually encountered. Choose a patch whose inward normal opposes the grasp across the solid can body, away from narrow corners; align wrist and yaw to observed geometry rather than an assumed cylinder. Use private pad-pressure distribution and slip/torsion evidence to reject edge-only purchase before lifting. Maintain support until verified tray touchdown, then unload and retract without sweeping the carton.
