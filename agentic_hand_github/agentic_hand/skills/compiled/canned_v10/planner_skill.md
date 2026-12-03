---
layer: compiled_planner
bundle: canned_spat_v10
task: canned_food_tray_arrangement
embodiment: dexterous_robot_hand
version: v10
parent_bundle: /mnt/hwdata/zly/agentic_hand/skills/compiled/canned_spat_v9
---
# Planner Skill: Canned Food Tray Arrangement

## Ownership, sequence and reservations
1. Left owns chef `obj_002_master_chef_can_2` and MSG `obj_171_msg_3`; right owns milk `obj_151_milk_box_4` and meat `obj_010_potted_meat_can_5`. Destination: `obj_130_tray_1`.
2. Default transfer order: MSG front-left → chef rear-left → meat front-right → milk rear-right. Front means the nearer approach side, not an assumed world-axis sign.
3. Place the near item FIRST with generous flat-interior clearance, then the rear item behind it; verify both swept corridors. Change inter-pair scheduling only for a measured obstruction or safer corridor, never demonstration order.
4. Refresh live boxes, body axes, support, occupants and arm clearance before dispatch. Track unfinished, retained, released-pending-check and complete separately.
5. Inset tray OUTER XY bounds by 4 cm; refine inward from visible sloped rims. Fit full projected footprints inside the flat interior with >=1 cm neighbor edge gaps.
6. For interior center C and half-widths A,B, seed four reservations at C+(±0.5A,±0.5B); fit them to actual footprints, landing drift and full hand corridors before acquisition.
7. Reserve all four vacancies and preserve distinct centers as occupancy changes. Include wrist, carried object, hand-minus-object offset and auto-retraction sweep, not just object-center paths.
8. Transfer an intersecting required obstruction to its final vacancy when dependencies allow; require an observed envelope intersection before changing the scene.
9. Prefer left X<=0 and right X>=0; respect left [-90,25] cm and right [-25,90] cm. Avoid deep cross-midline extension at high +Y; preserve task-arm ownership in recovery.

## Initial acquisition: preserve successful profiles
10. Chef: left `grasp_object`, cylindrical_grasp/top_center on its live upright box with the established initial hand profile; direct place at retained tilt <=22°.
11. MSG: left `grasp_object`, cylindrical_grasp/top_center with the established initial MSG hand profile; level retained tilt >22° before place.
12. Milk: right `grasp_object`, ellipsoid_pinch/top_center with the established initial hand profile; level retained tilt >22° before place.
13. Meat: right `grasp_object`, spherical_wrap with the hand agent's distilled winning Touch-Check rescue profile as INITIAL closure. Reconstruct body/chime and keep the full closing envelope above support.
14. All carries require held_ok=True, positive object lift and hand/object co-motion. Small descent IK error or a stale held flag alone is insufficient.

## Minimal calls and recovery gates
15. Open tray transfer is `grasp_object -> place_object`: eight baseline manipulation calls, plus necessary leveling/recovery. Reserve observations after the last release.
16. Use `reorient_held` only for securely retained upright-type objects at tilt >22°; never for an empty hand, flat horizontal object or tilt <=20°.
17. Recheck retention and actual body-axis tilt after leveling. Release only at tilt <=22°; a recovered inverted chef remains unfinished after a partial 160°→150° correction.
18. Continue leveling only while retention persists and the previous call measurably improves tilt. Never bypass the release gate to perform a speculative supported setdown.
19. Fallen chef/MSG/meat acquisition uses reconstructed rotated body axes, exposed opposing surfaces and support geometry. Request a pose-specific hand profile with a physically changed seating interval and approach.
20. After no-lift/zero contact, change the actual contact envelope or exposed approach, not merely world endpoints or grasp labels. Keep the successful upright INITIAL recipes unchanged.
21. Lost retention returns the item to unfinished. Continue concrete geometry-refreshed attempts while budget remains; interleave safe unfinished transfers when helpful, without abandoning required objects.
22. Place retained objects directly into final vacancies; no speculative off-tray staging, open-space move_held, or release/retract suffix.

## Placement coordinates, height and drift
23. Use container-relative target_container_id + dx,dy with absolute XY zero, OR absolute desired OBJECT-center XY with dx=dy=0. Never default to an occupied center.
24. For measured tray floor Z>10 cm, set target_z_cm=floor Z+0.5 cm and dz_cm=0: target_z specifies object BOTTOM, not hand or object center.
25. L1 adds obj_hz+hmb_z; container default instead releases bottom at bbox top+2.5 cm+dz. Use measured flat-floor support for low release.
26. Let place_object handle open-space transport clearance; independently verify final descent and retraction corridors against every occupant.
27. Estimate landing drift d=actual object XY-commanded XY from comparable supported placements; command desired vacancy-d, then refit the full footprint inside the flat interior.
28. Refresh d after each transfer. Observed frontward milk drift was often 1.5–2.2 cm; compensate only measured consistent drift, never chase topple/collision outliers.
29. If front/rim placements crowd a rear occupant or a rear landing drifts toward the front, retain front-first sequencing and enlarge interior/corridor clearance before the next release.
30. Recheck all nearby occupants after each placement; a supported chef is not permanently complete if a later wrist sweep disturbs it.

## Reach diagnostics and safe advancement
31. Evaluate actual hand target=object target+live hand-minus-object XY, clamped by L1 to ±15 cm per axis. Own-side object coordinates alone do not prove hand reachability.
32. Read released, ik_unreachable, final_xy_err_cm, ik_max_err_cm, final_ori_err_deg, clamped_params, joint_limit_near and target_vs_actual_xy_cm.
33. The release guard uses final HAND XY error >5 cm, not maximum intermediate IK error or actual object drift. released=True does not certify collision-free transport or upright support.
34. After guarded abort, recheck retention/co-motion; if retained, next call is place_object at a distinct closer reachable own-side tray vacancy fitted using live hand offset, joint limits, support and occupants.
35. Growing error or contralateral hand drift invalidates the target basin. Recompute rather than applying 1–3 cm jitter; do not force release or use reorientation as an IK reset.
36. After release require full flat-interior containment, supported base, tilt <=25°, >=1 cm neighbor gaps and static settling across successive observations.
37. Compare actual object placement with the tray floor and vacancy, not original tabletop height or final hand error. Preserve valid occupants; repair measured failed gates only.
38. Gather pending-placement observations during subsequent safe transfers. After the LAST release obtain post-release geometry/orientation and a later settling observation before completion.
39. Finish only when all four required items pass and both arms are clear. place/open/close auto-retract; failed grasp leaves an open clear hand. retract_arm is only for a real shared-workspace switch with the prior arm still nearby.

## Eliminated hypotheses
- Rear chef before front MSG without a clear wrist corridor: MSG first placement 2/8, five collateral disturbances. Use front-first sequencing, not changed successful initial grasps.
- Upright-recipe/endpoint-only fallen recovery: chef 11/46, MSG 2/21. Inverted chef recovery releases: 0/11. Use pose-specific contact geometry and enforce upright release.
- Unchanged meat top-center/nominal heel/spherical-wrap retries: prior 8/43, 12/46, 2/28 and 2/14. Preserve rescue-initial dispatch and real contact-envelope changes.
- Same-basin placement retries after escalating joint-limit aborts: prior 0/22 releases. Recompute hand reach, retention and a distinct feasible vacancy.
- Occupied-center defaults, stale/speculative tray coordinates or relocation, and off-tray meat staging.
- Redundant retracts, zero moves, open-tray move_held/release chains, benign-drift re-grasps and leveling already-upright objects.
- Completion inferred from lift, partial leveling, release flags or hand IK alone. Finger/thumb forces and joint settings remain private to hand agents.
