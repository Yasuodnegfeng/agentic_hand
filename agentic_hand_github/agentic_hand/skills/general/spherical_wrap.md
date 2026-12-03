---
layer: general
uses_primitives: approach, grasp, lift
---
# General Skill: 球形与凸面物体对称包络 (spherical_wrap)

## 适用场景与底层编排
- 适用：球体（网球、苹果等）及圆润凸面中小型物体。
- 编排调用底层原语：`approach`（顶部中心预对位）→ `grasp`（对掌轴线 + 多指包络力闭合）→ `lift`（托底保压抬升）。

## 形态适配原则（不含死角度）
1. **对掌平面**：大拇指正向旋转 `THJ5` 并立起 `THJ4`，使拇指指腹正面朝向食指与中指之间。
2. **多指分工**：食指 + 中指作为 `primary_oppose` 主对抗面，无名指 + 小指作为 `cradle_support` 适度增大中远节屈曲向球体下半球兜底，防止两指点捏在抬升时滑脱。
3. **防滚铁律**：球体易滚，任意一侧先接触即锁角 `anchor_hold`，等对侧快速合拢形成对称夹持。
