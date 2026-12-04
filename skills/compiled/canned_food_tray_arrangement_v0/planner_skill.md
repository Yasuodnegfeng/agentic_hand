---
layer: compiled_planner
bundle: canned_food_tray_arrangement_v0
task: canned_food_tray_arrangement
embodiment: dexterous_robot_hand
version: v0
---
# Compiled Planner Skill (Video-Derived v0): `canned_food_tray_arrangement_v0`

> Automatically compiled from demonstration video (`26_canned_food_official_upright.mp4`, detected embodiment: `dexterous_robot_hand`). Zero privileged evaluator flags; judge all phase progress strictly from live RGB views, observable 3D bounding boxes, articulation `qpos`, and tactile forces.

## Demonstration Overview
Two dexterous robot hands place four food containers individually into a stationary shallow tray. In the front-facing view, the anatomical left hand places the blue master chef can and then the green-capped MSG bottle on the image-right half; the anatomical right hand places the milk box and then the potted meat can on the image-left half, leaving all four upright and the hands clear.

## Macro Phase Topology & Action Dispatch
### 1. `01_place_master_chef_can` (F01-F05)
- **Goal**: Use the anatomical left hand to place the master chef can upright in the image-right, camera-near region of the tray.
- **Arm / Target / Container**: arm=`left` | object=`obj_002_master_chef_can_2` | container=`obj_130_tray_1`
- **Dispatch**: actions=[`grasp_object`, `place_object`] | affordance=`top_center` | general_skill=`cylindrical_grasp`
- **Preconditions**: Tray is open and stationary; blue master chef can is upright on the tabletop to image-right of the tray; destination footprint is vacant and right hand is clear.
- **Spatial Clearance Cues**: Use live can and tray bounds; place the entire base inside the inner rim on the image-right, camera-near portion. Leave space behind it for the MSG bottle and on image-left for the two remaining items. Clear the rim before lowering.
- **Failure Risks to Avoid**: Misassigning the image-right hand as anatomical right; dragging the can against the tray rim; releasing with the base overhanging the tray or the can tilted.

### 2. `02_place_msg_bottle` (F06-F09)
- **Goal**: Use the anatomical left hand to place the MSG bottle upright behind the master chef can in the image-right, camera-far tray region.
- **Arm / Target / Container**: arm=`left` | object=`obj_171_msg_3` | container=`obj_130_tray_1`
- **Dispatch**: actions=[`grasp_object`, `place_object`] | affordance=`top_center` | general_skill=`cylindrical_grasp`
- **Preconditions**: Master chef can is released and supported on the tray; green-capped MSG bottle remains upright on the tabletop immediately image-right of the tray; rear-right destination is vacant.
- **Spatial Clearance Cues**: Lift and carry above the rim and occupied can envelope, then lower into the camera-far, image-right region. Maintain a positive base-footprint gap from the can and rim; allow the hand to withdraw without clipping either item.
- **Failure Risks to Avoid**: Knocking the already placed can while lowering the bottle; confusing overlapping image silhouettes with actual separation; placing the bottle on the rear rim.

### 3. `03_place_milk_box` (F09-F12)
- **Goal**: Use the anatomical right hand to place the milk box upright in the image-left, camera-near tray region.
- **Arm / Target / Container**: arm=`right` | object=`obj_151_milk_box_4` | container=`obj_130_tray_1`
- **Dispatch**: actions=[`grasp_object`, `place_object`] | affordance=`top_center` | general_skill=`none`
- **Preconditions**: Both left-hand objects are released on the tray; left hand has withdrawn from the active corridor; milk box is upright on the tabletop near the tray's image-left, camera-near corner.
- **Spatial Clearance Cues**: Approach the carton from above its body and carry across the near-left rim with vertical clearance. Fit the complete base inside the vacant camera-near, image-left region, leaving a gap from the can and reserving the rear-left region for the potted meat can.
- **Failure Risks to Avoid**: Starting right-hand tray entry before the left hand clears; tipping the carton; colliding with the master chef can or leaving the carton base across the near rim.

### 4. `04_place_potted_meat_can` (F13-F16)
- **Goal**: Use the anatomical right hand to place the potted meat can upright in the remaining image-left, camera-far tray region and leave all four objects released and stable.
- **Arm / Target / Container**: arm=`right` | object=`obj_010_potted_meat_can_5` | container=`obj_130_tray_1`
- **Dispatch**: actions=[`grasp_object`, `place_object`] | affordance=`top_center` | general_skill=`none`
- **Preconditions**: Milk box, master chef can, and MSG bottle are supported upright on the tray; potted meat can remains on the tabletop image-left of the tray; rear-left destination and withdrawal corridor are clear.
- **Spatial Clearance Cues**: Clear the tray rim and milk box during transport, then descend into the rear-left vacancy without contacting the bottle or carton. Keep the full base within the inner tray footprint and withdraw upward away from the packed objects. Observe settling after automatic release and retraction.
- **Failure Risks to Avoid**: Catching the milk box during placement or withdrawal; supporting the potted meat can on the rim or another item rather than its base; claiming static completion from a single release frame.

## Bimanual Coordination & Clearance Rules
- The camera is third-person front-facing: the demonstrator's anatomical left hand appears on image-right, and anatomical right appears on image-left. Preserve these anatomical assignments throughout.
- Execute serially: left master chef can, left MSG bottle, right milk box, right potted meat can. The inactive hand stays clear of the tray and active transport corridor; no simultaneous tray entry or handoff is demonstrated.
- Use grasp_object -> place_object for each item: this is an open shallow tray, not a constrained cavity insertion. Each place_object already releases and retracts; do not append a retraction or insert move_held.
- Complete left-hand withdrawal after the MSG placement before right-hand entry into the shared tray workspace. A separate retract_arm is warranted only if the previous arm actually remains obstructing that workspace, not as a routine extra action.
- Maintain upright carriage and lift bases clear of the tabletop, tray rim, and occupied object envelopes. Reserve four separate tray regions and approach each placement from above without sweeping through previously placed objects.
- No separate reorient_held is demonstrated or routinely needed. Use it only if live observation shows an upright item significantly tilted beyond 22 degrees; verify the final task limit of 25 degrees independently.

## Observable Physical Milestones (Attested Evidence — Never Trust Unverified Intent)
- **[HARD | 01_place_master_chef_can | vision]** During F02-F04-equivalent execution, anatomical left hand encloses obj_002_master_chef_can_2 and the can base visibly clears the tabletop while moving with that hand. *(Pitfall: Calling a reach or closed-hand pose a successful pick without evidence the object left its support.)*
- **[HARD | 01_place_master_chef_can | multi_modal]** After release, the master chef can's entire base footprint lies inside the tray inner rim, its base is at the tray support surface, and the withdrawn hand is no longer supporting it. *(Pitfall: Treating an object hovering over the tray or resting across its rim as placed.)*
- **[HARD | 02_place_msg_bottle | vision]** The anatomical left hand visibly lifts obj_171_msg_3 from the tabletop and carries it to the tray; the right hand does not perform the bottle transfer. *(Pitfall: Inferring left-arm compliance merely from the bottle's final destination.)*
- **[HARD | 02_place_msg_bottle | multi_modal]** MSG bottle is released with its full base inside the tray inner rim and at the tray support surface, without hand support; the previously placed can remains supported. *(Pitfall: Assuming bottle release guarantees tray support even when it is perched on the rim or leaning on the can.)*
- **[HARD | 03_place_milk_box | multi_modal]** At the left-to-right transition, observed hand and wrist envelopes are disjoint from the incoming right-arm transport corridor and the left hand has no contact with the placed items. *(Pitfall: Switching hands while the left wrist still occupies the right hand's tray-entry path.)*
- **[HARD | 03_place_milk_box | vision]** Anatomical right hand, appearing image-left, visibly lifts obj_151_milk_box_4 clear of the tabletop and carries it onto the tray. *(Pitfall: Confusing viewer-left with anatomical left or counting contact with the carton as a completed lift.)*
- **[HARD | 03_place_milk_box | multi_modal]** Milk box is released, its complete base lies within the inner tray boundary at the support surface, and the hand has separated from it. *(Pitfall: Accepting an upright carton whose base still straddles the rim or is held by the hand.)*
- **[HARD | 04_place_potted_meat_can | vision]** Anatomical right hand visibly lifts obj_010_potted_meat_can_5 from its image-left tabletop location and transfers it onto the tray. *(Pitfall: Claiming the last object was handled by the required arm based only on the final arrangement.)*
- **[HARD | 04_place_potted_meat_can | multi_modal]** Potted meat can is released with its complete base within the tray inner boundary at the tray support surface, and no hand or neighboring item is carrying its weight. *(Pitfall: Mistaking a can wedged between neighbors or supported by the rim for a valid placement.)*
- **[HARD | 04_place_potted_meat_can | multi_modal]** Measured body upright axes for all four tracked food items each have tilt no greater than 25 degrees relative to the observed tray/tabletop normal after release. *(Pitfall: Checking only the final item, or assuming a visible top face proves uprightness.)*
- **[HARD | 04_place_potted_meat_can | multi_modal]** Live spatial estimates show positive pairwise gaps between all four item footprints and positive clearance from the tray inner rim, with no stacking or interpenetration. Do not invent an unobserved numeric spacing threshold. *(Pitfall: Calling crowded, touching objects well spaced because their centers are distinct; using projected silhouette overlap alone to infer contact.)*
- **[HARD | 04_place_potted_meat_can | multi_modal]** Across successive post-release observations, all four items and the tray maintain positions and orientations within sensor resolution, without sliding, rocking, tipping, or hand contact; both hands are clear. *(Pitfall: Declaring static completion at the instant of release or from F16 alone without a temporal observation.)*
- **[SOFT | 04_place_potted_meat_can | vision]** Final arrangement approximately preserves the observed layout: from the camera view, milk box front-left, potted meat can rear-left, master chef can front-right, and MSG bottle rear-right. *(Pitfall: Treating the demonstration's exact layout as a hidden requirement rather than checking actual spacing and support.)*
