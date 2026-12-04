---
layer: general
applies_to: near_center_rim_blocked, rim_partially_occluded
uses_primitives: ik_move, execute_tactile_grasp
---
# General Skill: 无遮挡右近侧碗沿对切抓取 (`side_rim_pinch` / `near_right_rim`)

## 适用场景与分工
- **空碗初始抓取** → 使用正中近侧技能 [`rim_pinch`](file:///mnt/hwdata/zly/agentic_hand/skills/general/rim_pinch.md)（`affordance="near_rim"`），五指沿正 `-y` 切线对称夹持。
- **碗内近侧（6 点钟方向）内壁有物体（如香肠/法棍）贴壁遮挡时** → 使用本技能 **`side_rim_pinch`（`affordance="near_right_rim"`，约 `+30°~+35°` 弧度处）**，即使内容物躺在碗内没有伸出碗口，只要贴着 6 点钟内壁就会挡住下探约 2.3 cm 的四指，必须切到无遮挡的右近侧碗沿（或空旷一侧的 `rim_angle_deg`）夹持。

## 核心几何与力学原理（不含任务专用数值，由拇指 Agent ⇄ 四指 Agent 依据实况自主协商）
1. **弧形边缘切线对位与避障**：
   - 当正近侧边缘被内容物遮挡时，结合**实时腕部预抓取特写图**确认无遮挡侧缘，沿无遮挡侧缘（通过 `affordance="near_right_rim"` 及 `rim_angle_deg` 微调）使掌面与边缘切线正交，拇指落于外壁、四指顺弧面落于内壁并保持四指中立平行 `finger_spread_deg ≈ 0°`。
   - **首次尝试保持中立对位与充分贴壁深度**：`rim_angle_deg` 已将手掌旋转并对准右近侧边缘，首次尝试保持 `radial_inward_cm=0, lateral_shift_cm=0`（不要额外加 `lateral_shift_cm` 造成重复偏移把手推离碗沿）；容器壁高出桌面较多，抓深应足以贴实内外壁（约 `2.0–2.6 cm`）而不是仅蹭到光滑上沿。
   - **区分两种失败归因，切勿乱加 `radial_inward_cm`**：
     - 仅当四指受力而 `thumb ≈ 0 N`（大拇指悬在边缘外侧空气中）时，才小幅增加 `+radial_inward_cm`（约 `+0.4~+0.8 cm`）。
     - 若五指闭合力很大（尤其某指 `> 4 N`）却 `lift ≈ 0 cm`，说明当前 `rim_angle_deg` 仍顶到了内容物，**绝不要往碗心硬加 `radial_inward_cm > 0`**（只会把碗拖走），应保持 `radial_inward_cm = 0.0` 并进一步切换 `rim_angle_deg` 到完全空旷的碗沿方位。
2. **全手充分接触与防斜壁挤滑夹持**：
   - 除被内容物物理阻挡的手指外，不要轻易收回无名指/小指；大拇指顶住外壁形成支点（`firm_clamp`），食指 + 中指 `primary_oppose`，无名指 + 小指 `cradle_support` 顺弧形内壁一并贴合以提供足够抗倾覆力矩。
   - 斜壁光滑容器闭合阶段须避免过猛挤压（`>= 3.0 N` 易把斜壁碗在抬起前斜向挤跑或弹脱食指）；采用**中等稳态闭合力（约 `1.6~2.3 N`）+ 适度预紧（`16°~20°`）** 贴实内外壁，抬起后关节锁紧自然承力；若仍倾斜则优先手不松、慢速手内调平，达到基本直立即平滑搬运，若腕角达限位不再改善切忌原地空转。
