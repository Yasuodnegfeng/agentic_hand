---
layer: general
uses_primitives: approach, grasp, lift, place_release
---
# General Skill: 双手协同交互控制 (bimanual_coop)

## 适用场景与底层编排
- 适用：需要左右手分工协作的场景（如一手扶稳容器/开门、另一手抓取放置，或双手空中交接物体）。
- 编排调用底层原语：辅助手先执行 `approach` → `grasp`（轻力扶稳/约束自由度）；主操作手执行 `approach` → `grasp` → `lift` → `place_release`；交接时遵循“接手侧先建立双边接触、交出侧再 `place_release`”。

## 协同分工原则
1. **主辅手时序解耦**：主手大范围移动时，辅手保持 `anchor_hold` 避开主手运动包络，防止双臂干涉。
2. **交接防掉落铁律**：在双手交接中，只有当接收手确认 ≥ 2 指有效接触力后，原持有手才允许降低力控上限并张开释放。
