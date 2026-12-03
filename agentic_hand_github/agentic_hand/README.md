# Agentic Dexterous Hand

A **task-agnostic, training-free, end-to-end zero-GT** hierarchical multi-agent framework for bimanual dexterous manipulation on **ShadowHand + UR5** (20 active hand DOFs + 15-phalange tactile sensing), evaluated on official **Bench2Dex** generalization suites (`none` / `spat` / `vis` / `full`).

![Architecture Overview](./docs/architecture_overview.svg)

```text
Calibrated 4-View RGB-D + SAM 3 (Zero-GT 3D Perception)
                       │
                       ▼
Planner ──► Thumb Agent (3-phalange private tactile) ⇄ Four-Finger Agent (12-phalange private tactile)
   ▲                                          │
   │                                          ▼
   │                                       Verify ──► L1 Primitives (Frozen IK + Unfiltered-Net Tactile)
   │                                                                   │
   └──────────── Multi-View Annotated Observation + Raw Tactile ◄──────┘
```

## Core Design Principles

1. **100% End-to-End Zero-GT Perception & Tactile Sensing**:
   - **Vision (`sam3_multiview`)**: Calibrated 4-view RGB-D point-cloud fusion + open-vocabulary SAM 3 segmentation (`multiview_geometry.py`, `multiview_sam3_perception.py`, `sam3_perception_server.py`) with rotation-invariant 3D size-consistency clutter filtering, bottom-occlusion topple guarding, and lossless same-step deduplication. Zero simulator ground-truth poses or dimensions are exposed to the agents.
   - **Tactile (`unfiltered_net`)**: Raw 15-phalange contact forces with ShadowHand thumb self-collision filtering during open release — zero privileged object-mask contact filtering.
2. **Task-Agnostic 3-Agent Split with Private Tactile Firewall**:
   - **Planner**: selects arm, target object, semantic action (`grasp_object`, `place_object`, `reorient_held`, etc.), and target coordinates.
   - **Thumb Agent ⇄ Four-Finger Agent**: negotiate grasp equilibrium (`econ_tactile_equilibrium`) with strictly separated private tactile views (3 thumb phalanges vs. 12 index/middle/ring/little phalanges) plus pre-lift tactile handshake verification.
3. **Frozen L1 + Frozen Zero-GT Vision + Strict `seen`/`unseen` Autonomous Skill Evolution**:
   - Low-level kinematics/tactile primitives (`bimanual_primitives.py`, `bimanual_runtime.py`, `l1_contract.py`) and zero-GT RGB-D vision (`multiview_geometry.py`, `multiview_sam3_perception.py`, `sam3_perception_server.py`) stay permanently frozen across all `UR5 + ShadowHand` tasks; per-object open-vocabulary text queries live strictly as data in `configs/object_prompts.json`.
   - For any new task `<task>`, `v0` role skills are compiled from a single demonstration video (`video_skill_compiler.py`) or cold-start blank init (`--init-empty`), then autonomously evolved (`skill_evolver.py` + `visuo_tactile_diagnostics.py`) on Bench2Dex **`full + seen`** dev seeds (`100000000+`), SHA-256 frozen (`--freeze-bundle`), and evaluated strictly on held-out **`full + unseen`** test seeds (`200000000+`).
   - **Included Benchmark Task #1**: `canned_food_tray_arrangement` (Bench2Dex Task #26), with its video-compiled `v0` bundle (`skills/compiled/canned_food_tray_arrangement_v0`) and milestone `v10` bundle (`skills/compiled/canned_v10`).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `agentic_hand/bimanual_runtime.py` | Task-agnostic bimanual closed-loop runtime, active pre-grasp visual hover, strict hands-empty gate, and trace logging |
| `agentic_hand/bilateral_negotiation.py` | Thumb ⇄ Four-Finger bilateral equilibrium negotiation & pre-lift tactile handshake |
| `agentic_hand/bimanual_primitives.py` | Frozen L1 bimanual kinematics/tactile execution primitives (`unfiltered_net` safe release) |
| `agentic_hand/multiview_geometry.py` | Frozen task-agnostic calibrated 4-view RGB-D point-cloud fusion, 3D size-consistency clutter filter, and orientation estimator |
| `agentic_hand/multiview_sam3_perception.py` | Zero-GT SAM 3 client, temporal tracking, occlusion guards, and lossless same-step deduplication |
| `agentic_hand/l1_contract.py` | L1 parameter bounds, clamping, and action-contract definitions |
| `agentic_hand/verify.py` | Safety & physical feasibility verifier (range, step, workspace, contact checks) |
| `agentic_hand/perception.py` | Annotated multi-view visual cards + tactile force/phalange telemetry |
| `agentic_hand/kinematics.py` | Pure-Python quaternion & DLS inverse kinematics |
| `agentic_hand/llm_client.py` | OpenAI `/chat/completions` & `/responses` VLM client with concurrency semaphore, dirty-channel guard & usage accounting |
| `agentic_hand/protocol.py` | Length-prefixed JSON-RPC client/server transport |
| `agentic_hand/skill_manager.py` | Hierarchical skill loader (compiled role skills + general + primitive + task skills) |
| `agentic_hand/video_skill_compiler.py` | Demonstration-video → `v0` role skill (`planner`/`thumb`/`four_finger`) + physical rubric compiler |
| `agentic_hand/skill_evolver.py` | Offline autonomous role-skill evolution (Surrogate Verifier + Role-GRPO, SHA-256 bundle freezing) |
| `agentic_hand/visuo_tactile_diagnostics.py` | Observable disturbance & failure hotspot miner + role-private visual diagnostic sheets |
| `agentic_hand/timeline_viz.py` | Episode timeline & telemetry visualization |
| `agentic_hand/runtime.py`, `agents.py`, `harness.py`, `primitives.py`, `sdk_spec.py`, `mock_backend.py` | Single-hand runtime, SDK spec, and CPU dry-run mock backend |
| `bench2dex_server/sim_hardware_server.py` | Isaac Sim / Bench2Dex hardware-endpoint wrapper supporting `none` / `spat` / `vis` / `full`, `seen`/`unseen` splits, `sam3_multiview`, and `unfiltered_net` |
| `configs/default_config.example.json` | Sanitized config template (copy to `configs/default_config.json` and configure your OpenAI-compatible endpoint) |
| `configs/object_prompts.json` | Data-only open-vocabulary SAM 3 text query ladders per object ID |
| `skills/general/`, `skills/primitive/`, `skills/task/` | Reusable biomechanical, primitive, and task markdown skills |
| `skills/compiled/` | Compiled & evolved role-skill bundles per task (Task #1 `v0` & `v10` included) |
| `scripts/` | Multi-GPU zero-GT evolution (`run_evolution_loop.sh`, `run_dev_ep0.sh`), held-out eval (`run_profile_eval.sh`), SAM 3 server (`sam3_perception_server.py`), video compiler, and API probes |
| `tests/` | Zero-GPU regression tests for frozen RGB-D perception (10 checks) and ShadowHand `unfiltered_net` release (7 checks) |

## Quick Start

### 1. Configuration & Zero-GPU Regression Tests

```bash
# 1) Copy the sanitized template and set your endpoint / model / wire_api
cp configs/default_config.example.json configs/default_config.json
export OPENAI_API_KEY="sk-..."

# 2) Run zero-GPU frozen perception & tactile release regression tests (17 checks)
python tests/test_rgbd_frozen_perception.py
python tests/test_unfiltered_release_fix.py

# 3) Optional: zero-GPU upstream API channel probe
python scripts/test_llm_api.py --check-channel 5
```

### 2. End-to-End Zero-GT Autonomous Self-Evolution (`full + seen`, 7 GPUs + GPU 7 SAM 3)

```bash
# Compile v0 role skills from a single demonstration video (or use --init-empty for blank cold start)
python scripts/compile_video_skills.py \
  --video /path/to/demo.mp4 \
  --task canned_food_tray_arrangement \
  --out skills/compiled/canned_food_tray_arrangement_v0

# Run 3 epochs x 7 parallel GPUs on Bench2Dex full + seen (disjoint dev seeds 100000000+)
# Defaults to: sam3_multiview + unfiltered_net + full + seen + 7 sim GPUs + GPU 7 SAM 3
bash scripts/run_evolution_loop.sh \
  canned_food_tray_arrangement \
  skills/compiled/canned_food_tray_arrangement_v0 \
  skills/compiled/canned_zerogt_full \
  3 7 full
```

### 3. Freeze & Strictly Held-Out Zero-GT Evaluation (`full + unseen`, seeds `200000000+`)

```bash
# 1) Freeze the dev-selected bundle with SHA-256 checksums
python scripts/evolve_role_skills.py \
  --freeze-bundle skills/compiled/canned_zerogt_full_v3

# 2) Evaluate on strictly held-out Bench2Dex full + unseen (7 sim GPUs + GPU 7 SAM 3)
AGENTIC_SKILL_MODE=compiled \
AGENTIC_ROLE_SKILLS_DIR="$(pwd)/skills/compiled/canned_zerogt_full_v3" \
AGENTIC_REQUIRE_FROZEN_BUNDLE=1 \
AGENTIC_PERCEPTION_MODE=sam3_multiview \
AGENTIC_TACTILE_MODE=unfiltered_net \
AGENTIC_BATCH_SIZE=7 \
  bash scripts/run_profile_eval.sh full 8 0 zerogt-eval canned_food_tray_arrangement
```

> **Workstation Paths Note**: Shell launchers under `scripts/` (`launch_sim_server.sh`, `launch_sam3_server.sh`, `run_dev_ep0.sh`, `run_profile_eval.sh`, `run_evolution_loop.sh`) default `ROOT`, `PY`, and `BENCH2DEX` to our cluster paths; adjust those path variables at the top of the scripts when running on another machine.
