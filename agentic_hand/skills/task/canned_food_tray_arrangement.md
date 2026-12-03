---
layer: task
uses_general: cylindrical_grasp, ellipsoid_pinch, spherical_wrap, bimanual_coop
uses_primitives: approach, grasp, lift, place_release
---
# Task Skill: 双臂罐头与食品托盘整齐摆放 (`canned_food_tray_arrangement`)

## 任务目标（Official Bench2Dex `26_canned_food_tray_line_arrangement`）
使用**统一双臂 Agentic Harness 的通用原语动作（`grasp_object` / `place_object` / `reorient_held` / `retract_arm`）**，将桌面上的 4 件直立食品容器全部稳妥、**直立（倾角 `<= 25°`）且静止**地摆放到中央木托盘（`obj_130_tray_1`）的**内平底区域**上（系统不提供任何裁判真值布尔标签，请由 Planner 直接结合 `OVERVIEW` 画面、各物体 `offset_from_obj_130_tray_1` 与 `tilt` 自主判断哪些物体已摆好、哪些仍待搬运）：
- **左手负责（左侧 2 件）**：`obj_002_master_chef_can_2`（蓝罐头，直径 `8.2 cm` × 高 `12.6 cm`）、`obj_171_msg_3`（味精瓶，直径 `6.7 cm` × 高 `9.5 cm`）
- **右手负责（右侧 2 件）**：`obj_151_milk_box_4`（牛奶盒，`5.8 × 5.9 cm` × 高 `12.0 cm`，偏重 `1.0 kg`）、`obj_010_potted_meat_can_5`（方型午餐肉罐，`10.2 × 6.0 cm` × 高 `8.3 cm`）

## 官方示范验证的阶段顺序与防碰撞策略
1. **单侧「先放后排、再放前排」，换手前先撤臂**（严格防止机械臂越过已立罐头碰倒，或双臂在托盘上相撞）：
   - **第 1 步（左手后排）**：`grasp_object(arm="left", object_id="obj_002_master_chef_can_2", affordance="top_center")` → `place_object(arm="left", object_id="obj_002_master_chef_can_2", target_x_cm=..., target_y_cm=..., target_z_cm=...)` 放托盘**左后方**；
   - **第 2 步（左手前排）**：`grasp_object(arm="left", object_id="obj_171_msg_3", affordance="top_center")` → `place_object(...)` 放托盘**左前方**；
   - **第 3 步（清空左臂）**：调用 `retract_arm(arm="left")` 让左臂彻底撤回待命角；
   - **第 4 步（右手后排）**：`grasp_object(arm="right", object_id="obj_151_milk_box_4", affordance="top_center")` → `place_object(...)` 放托盘**右后方**；
   - **第 5 步（右手前排）**：`grasp_object(arm="right", object_id="obj_010_potted_meat_can_5", affordance="top_center")` → `place_object(...)` 放托盘**右前方**。
2. **托盘内平底安全落点与轻放高度（由 Planner 结合画面自主决策 `target_x_cm, target_y_cm, target_z_cm`）**：
   - 木托盘四周带有高起的倾斜围边，只有内圈平底完全水平。放置时请避开托盘外圈斜边（保持物体中心相对托盘中心 `|dx| <= 8.5 cm, |dy| <= 7.2 cm`），并确保相邻两件物体留出足够间距（`>= 10 cm`）以免碰倒。
   - **轻放高度 `target_z_cm`（物体底面释放高度）**：由于托盘外围边高于内底板约 `1.8 cm`，不要按 `top_z` 从高处丢下（易弹跳翻倒）；请把 `target_z_cm` 设在 **`bottom_z + 2.5~3.0 cm`** 左右（即略高于内底板约 `0.8 cm`），让高罐子轻柔落盘站稳。
   - 参考 2×2 布局（按实时托盘中心 `(tx, ty)` 与已放物体画面灵活调整）：左手后排约 `(tx - 6.5, ty + 4.5)`、左手前排约 `(tx - 7.0, ty - 6.5)`；右手后排约 `(tx + 5.5, ty + 6.5)`、右手前排约 `(tx + 4.0, ty - 6.5)`。

## 拇指 ↔ 四指双边协商与各物体抓持要点
1. **绝对禁止用张开手参数抓物体**：
   - `grasp_object` 必须使用真实闭合抓力（`clamp_force_n >= 2.0 N`）和充分对掌（`thumb_opposition_deg = 42–50°`），**严禁把 `clamp_force_n` 设为 `0.25 N` 或 `thumb_opposition_deg = 0°`**！
2. **四指 Agent 独立控制分指力度与 `J4` 外展角（`finger_spread_deg`）**：
   - **宽圆柱大罐（`obj_002_master_chef_can_2`，直径 `8.2 cm`）**：四指适当**展宽** `finger_spread_deg = +6°..+10°` 以增大包络跨度防滑，拇指与主夹指 `2.4–2.8 N`，抓深 `3.0–3.5 cm`，`preload_bump_deg = 20–22°`。
   - **中等圆柱瓶（`obj_171_msg_3`，直径 `6.7 cm`）**：`finger_spread_deg = +2°..+6°`，抓力 `2.0–2.5 N`，抓深 `2.6–3.2 cm`，`preload_bump_deg = 18–20°`。
   - **高瘦重牛奶盒（`obj_151_milk_box_4`，`5.8 cm` 宽，`1.0 kg` 重）**：四指略**并拢** `finger_spread_deg = -4°..0°` 集中压力，食/中主夹力 `2.6–3.2 N`、无名/小指 `2.0–2.6 N`，抓深 `3.2–3.8 cm`，`preload_bump_deg = 22–24°`。
   - **矮长方午餐肉罐（`obj_010_potted_meat_can_5`，`10.2 × 6.0 cm`）**：根据系统提示的 `R_yaw` 旋转 `rim_angle_deg` **跨夹其 `6.0 cm` 窄边**，`finger_spread_deg = -3°..+2°`，抓力 `2.2–2.8 N`，抓深 `2.4–3.0 cm`，`preload_bump_deg = 20–22°`。
3. **直立把关与异常恢复**：
   - 只要抓起后物体在手里倾角 `<= 20°`，直接调用 `place_object` 轻放上盘（无需多余 `reorient_held`）；仅当手内倾角 `> 22°` 时才先调 `reorient_held` 缓慢扶正。
   - 若上一轮对同一物体抓取 `lift ≈ 0 cm` 失败，拇指与四指必须结合私有触觉反馈调整 `grasp_depth_cm`（加深 `0.3–0.5 cm`）、`clamp_force_n`（提升至 `2.6–3.0 N`）或 `rim_angle_deg / finger_spread_deg`，不要原样重复失败参数。
