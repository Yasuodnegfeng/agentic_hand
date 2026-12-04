"""Top-Down 3-Tier Hierarchical Soft Skill Library Manager.

Hierarchy (resolved top-down by Planner each round):
  1. Task layer      (skills/task/*.md)      -- task-specific orchestration; declares `uses_general` / `uses_primitives`
  2. General layer   (skills/general/*.md)   -- general manipulation & bimanual patterns; declares `uses_primitives`
  3. Primitive layer (skills/primitive/*.md) -- atomic motor control primitives (approach, grasp, lift, place_release)

All skill cards are natural-language biomechanical / coordination guides without hardcoded joint angles.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
SKILL_LAYERS = ("task", "general", "primitive")
SKILL_MODES = ("human", "compiled", "compiled_shared", "none")


@dataclass(frozen=True)
class RoleSkillBundle:
    """Anatomically factorized private skills compiled from demonstration video (and/or evolved).

    - `planner_skill`: macro stage topology, dual-arm sequencing, clearances (Planner ONLY)
    - `thumb_skill`: embodiment-invariant thumb contact anchors, fulcrum & anti-tilt cues (Thumb ONLY)
    - `four_finger_skill`: opposing 4-finger roles, J4 spread, force balance & avoidance (Four-Fingers ONLY)
    - `physical_rubric`: VeriCUA-style observable Hard/Soft phase verification checks (zero privileged oracle)
    """

    bundle_dir: Path
    name: str
    planner_skill: str
    thumb_skill: str
    four_finger_skill: str
    physical_rubric: list[dict[str, Any]] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)

    def shared_text(self) -> str:
        """Combined monolithic text for the `compiled_shared` ablation (all 3 agents see one shared card)."""
        parts: list[str] = []
        if self.planner_skill.strip():
            parts.append(self.planner_skill.strip())
        if self.thumb_skill.strip():
            parts.append(self.thumb_skill.strip())
        if self.four_finger_skill.strip():
            parts.append(self.four_finger_skill.strip())
        return "\n\n---\n\n".join(parts)

    def role_body(self, role: str, *, shared: bool = False) -> str:
        if shared:
            return self.shared_text()
        key = str(role or "").strip().lower()
        if key == "planner":
            return self.planner_skill.strip()
        if key == "thumb":
            return self.thumb_skill.strip()
        if key in ("four_fingers", "four_finger", "fingers"):
            return self.four_finger_skill.strip()
        raise ValueError(f"Unknown skill role {role!r}; expected 'planner', 'thumb', or 'four_fingers'.")


def load_role_skill_bundle(bundle_dir: str | Path) -> RoleSkillBundle:
    """Load an anatomically factorized compiled/evolved role-skill bundle from disk."""
    bdir = Path(bundle_dir).expanduser().resolve()
    if not bdir.is_dir():
        raise FileNotFoundError(f"Role skill bundle directory not found: {bdir}")

    def _read_md(fname: str) -> str:
        p = bdir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing required role skill file `{fname}` in {bdir}")
        _, body = _parse_frontmatter(p.read_text(encoding="utf-8"))
        return body.strip()

    rubric_path = bdir / "physical_rubric.json"
    rubric: list[dict[str, Any]] = []
    if rubric_path.is_file():
        raw_r = json.loads(rubric_path.read_text(encoding="utf-8"))
        if isinstance(raw_r, list):
            rubric = raw_r
        elif isinstance(raw_r, dict) and isinstance(raw_r.get("checks"), list):
            rubric = list(raw_r["checks"])

    manifest_path = bdir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return RoleSkillBundle(
        bundle_dir=bdir,
        name=str(manifest.get("bundle_name") or bdir.name),
        planner_skill=_read_md("planner_skill.md"),
        thumb_skill=_read_md("thumb_skill.md"),
        four_finger_skill=_read_md("four_finger_skill.md"),
        physical_rubric=rubric,
        manifest=manifest,
    )


_BUNDLE_INTEGRITY_FILES = (
    "planner_skill.md",
    "thumb_skill.md",
    "four_finger_skill.md",
    "physical_rubric.json",
)


def compute_bundle_sha256(bundle_dir: str | Path) -> dict[str, str]:
    """Compute deterministic SHA-256 digests of the immutable skill & rubric files in a RoleSkillBundle."""
    bdir = Path(bundle_dir).expanduser().resolve()
    digests: dict[str, str] = {}
    for fname in _BUNDLE_INTEGRITY_FILES:
        p = bdir / fname
        if p.is_file():
            digests[fname] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def freeze_role_skill_bundle(
    bundle_dir: str | Path,
    *,
    selection_rule: str = "",
    dev_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stamp a dev-evolved RoleSkillBundle as frozen for held-out test evaluation with SHA-256 checksums."""
    bdir = Path(bundle_dir).expanduser().resolve()
    bundle = load_role_skill_bundle(bdir)
    manifest = dict(bundle.manifest)
    digests = compute_bundle_sha256(bdir)
    manifest["frozen_for_test"] = True
    manifest["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if selection_rule:
        manifest["selection_rule"] = str(selection_rule).strip()
    if dev_summary is not None:
        manifest["dev_selection_summary"] = dev_summary
    manifest["content_sha256"] = digests
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_bundle_integrity(
    bundle: RoleSkillBundle,
    *,
    require_frozen: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256 integrity (and optional `frozen_for_test` lock) of a RoleSkillBundle before test eval."""
    actual = compute_bundle_sha256(bundle.bundle_dir)
    manifest = bundle.manifest or {}
    expected = manifest.get("content_sha256") if isinstance(manifest.get("content_sha256"), dict) else None
    is_frozen = bool(manifest.get("frozen_for_test", False))
    mismatches: list[str] = []
    missing_hashes: list[str] = []

    if expected is not None:
        for fname, exp_hash in expected.items():
            act_hash = actual.get(fname)
            if not isinstance(exp_hash, str) or not exp_hash.strip() or act_hash != exp_hash:
                mismatches.append(f"{fname}: expected={str(exp_hash)[:12]} actual={str(act_hash)[:12]}")
        for fname in actual:
            if fname not in expected:
                missing_hashes.append(fname)

    if mismatches:
        raise ValueError(
            f"RoleSkillBundle `{bundle.bundle_dir}` failed SHA-256 integrity check (modified after freeze!): {mismatches}"
        )
    if require_frozen:
        if not is_frozen:
            raise ValueError(
                f"RoleSkillBundle `{bundle.bundle_dir}` is NOT marked `frozen_for_test=true` in manifest.json. "
                f"Freeze the winning dev bundle first via: python scripts/evolve_role_skills.py --freeze-bundle {bundle.bundle_dir}"
            )
        if not expected:
            raise ValueError(
                f"RoleSkillBundle `{bundle.bundle_dir}` is marked `frozen_for_test=true` but lacks a non-empty "
                f"`content_sha256` manifest. Re-freeze via: python scripts/evolve_role_skills.py --freeze-bundle {bundle.bundle_dir}"
            )
        required_files = set(actual.keys()) | {"planner_skill.md", "thumb_skill.md", "four_finger_skill.md"}
        uncovered = sorted(f for f in required_files if f not in expected or not str(expected.get(f) or "").strip())
        if uncovered or missing_hashes:
            raise ValueError(
                f"RoleSkillBundle `{bundle.bundle_dir}` has incomplete `content_sha256` coverage for frozen evaluation: "
                f"uncovered={sorted(set(uncovered) | set(missing_hashes))}"
            )
    checksum_verified = bool(expected) and not missing_hashes and not mismatches
    return {
        "bundle_dir": str(bundle.bundle_dir),
        "frozen_for_test": is_frozen,
        "checksum_verified": checksum_verified,
        "content_sha256": actual,
    }


@dataclass(frozen=True)
class SkillCard:
    layer: str
    name: str
    title: str
    uses_general: tuple[str, ...]
    uses_primitives: tuple[str, ...]
    body: str
    path: Path


def _parse_frontmatter(raw: str) -> tuple[dict[str, list[str]], str]:
    """Parse lightweight `---` YAML-style `key: a, b` frontmatter using stdlib only."""
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text.strip()
    lines = text.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text.strip()
    meta: dict[str, list[str]] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        vals = [item.strip().strip("[]'\"") for item in v.split(",") if item.strip().strip("[]'\"")]
        meta[k.strip().lower()] = vals
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _first_heading(body: str, fallback: str) -> str:
    for line in body.splitlines():
        s = line.strip().lstrip("#").strip()
        if s:
            return s
    return fallback


class SkillManager:
    """Loads top-down hierarchical skill cards (task -> general -> primitive)."""

    def __init__(
        self,
        skills_dir: str | Path | None = None,
        *,
        enable_task: bool = True,
        enable_general: bool = True,
    ) -> None:
        self.skills_dir = Path(skills_dir) if skills_dir is not None else DEFAULT_SKILLS_DIR
        self.enable_task = bool(enable_task)
        self.enable_general = bool(enable_general)
        for layer in SKILL_LAYERS:
            (self.skills_dir / layer).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ loading
    def _load_layer(self, layer: str) -> dict[str, SkillCard]:
        layer_dir = self.skills_dir / layer
        cards: dict[str, SkillCard] = {}
        if not layer_dir.is_dir():
            return cards
        for path in sorted(layer_dir.glob("*.md")):
            meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
            cards[path.stem] = SkillCard(
                layer=layer,
                name=path.stem,
                title=_first_heading(body, path.stem),
                uses_general=tuple(meta.get("uses_general", ())),
                uses_primitives=tuple(meta.get("uses_primitives", ())),
                body=body,
                path=path,
            )
        return cards

    def available_by_layer(self) -> dict[str, list[str]]:
        return {layer: sorted(self._load_layer(layer).keys()) for layer in SKILL_LAYERS}

    def available_skills(self) -> list[str]:
        """Flat list of all skill names across layers (for backward compatibility)."""
        names: list[str] = []
        for layer in SKILL_LAYERS:
            names.extend(sorted(self._load_layer(layer).keys()))
        return names

    def get_card(self, layer: str, name: str) -> SkillCard | None:
        clean = str(name or "").strip().removesuffix(".md")
        if not clean or clean.lower() == "none":
            return None
        return self._load_layer(layer).get(clean)

    # ------------------------------------------------------------------ catalog
    def catalog_summary(self) -> str:
        """Render a top-down catalog tree (Task -> General -> Primitive) for Planner."""
        lines: list[str] = []

        if self.enable_task:
            task_cards = self._load_layer("task")
            lines.append("【1. 顶层·任务专用 Skill (task_skill，新任务可填 none)】")
            if task_cards:
                for card in task_cards.values():
                    deps = []
                    if card.uses_general:
                        deps.append(f"调用通用={list(card.uses_general)}")
                    if card.uses_primitives:
                        deps.append(f"调用底层={list(card.uses_primitives)}")
                    dep_str = f" ({'; '.join(deps)})" if deps else ""
                    lines.append(f"  - `{card.name}`: {card.title}{dep_str}")
            else:
                lines.append("  - (暂无)")

        if self.enable_general:
            gen_cards = self._load_layer("general")
            lines.append("【2. 中层·通用操控/协同 Skill (general_skill，无匹配可填 none)】")
            if gen_cards:
                for card in gen_cards.values():
                    dep_str = f" (调用底层={list(card.uses_primitives)})" if card.uses_primitives else ""
                    lines.append(f"  - `{card.name}`: {card.title}{dep_str}")
            else:
                lines.append("  - (暂无)")

        prim_cards = self._load_layer("primitive")
        lines.append("【3. 底层·原子控制原语 Skill (primitive_skill，本轮必选一项执行)】")
        if prim_cards:
            for card in prim_cards.values():
                lines.append(f"  - `{card.name}`: {card.title}")
        else:
            lines.append("  - (暂无)")

        return "\n".join(lines)

    # ------------------------------------------------------------------ compose
    def compose_skill_stack(
        self,
        *,
        task_skill: str = "none",
        general_skill: str = "none",
        primitive_skill: str = "grasp",
    ) -> tuple[str, dict[str, Any]]:
        """Resolve top-down dependencies (task -> general -> primitive) and compose prompt text."""
        t_card = self.get_card("task", task_skill) if self.enable_task else None

        # If general_skill not explicitly picked, inherit default from task_skill
        g_name = str(general_skill or "").strip()
        if (not g_name or g_name.lower() == "none") and t_card and t_card.uses_general:
            g_name = t_card.uses_general[0]
        g_card = self.get_card("general", g_name) if self.enable_general else None

        # If primitive_skill invalid, inherit from general_skill / task_skill / 'grasp'
        p_card = self.get_card("primitive", primitive_skill)
        if p_card is None and g_card and g_card.uses_primitives:
            p_card = self.get_card("primitive", g_card.uses_primitives[0])
        if p_card is None and t_card and t_card.uses_primitives:
            p_card = self.get_card("primitive", t_card.uses_primitives[0])
        if p_card is None:
            p_card = self.get_card("primitive", "grasp")
            if p_card is None:
                all_prims = list(self._load_layer("primitive").values())
                p_card = all_prims[0] if all_prims else None

        sections: list[str] = []
        chain: list[str] = []
        if t_card is not None:
            sections.append(f"### [1/3 顶层·任务专用 Skill: `{t_card.name}`]\n{t_card.body}")
            chain.append(f"task:{t_card.name}")
        if g_card is not None:
            sections.append(f"### [2/3 中层·通用操控 Skill: `{g_card.name}`]\n{g_card.body}")
            chain.append(f"general:{g_card.name}")
        if p_card is not None:
            sections.append(f"### [3/3 底层·本轮原子原语 Skill: `{p_card.name}`]\n{p_card.body}")
            chain.append(f"primitive:{p_card.name}")

        resolved = {
            "task_skill": t_card.name if t_card else "none",
            "general_skill": g_card.name if g_card else "none",
            "primitive_skill": p_card.name if p_card else "none",
            "chain": " -> ".join(chain) if chain else "none",
        }
        text = "\n\n".join(sections) if sections else "遵循双边力闭合原则：先轻触对位，先触定锚，建立对向多指接触后再加紧抬升。"
        return text, resolved

    def compose_role_skill_stack(
        self,
        *,
        role: str,
        bundle: RoleSkillBundle,
        general_skill: str = "none",
        primitive_skill: str = "grasp",
        shared: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Compose a role-isolated skill stack from a compiled/evolved RoleSkillBundle + general + primitive.

        When `shared=False` (default `compiled` mode), each agent receives ONLY its own private compiled
        role skill (`planner_skill.md` / `thumb_skill.md` / `four_finger_skill.md`), never seeing the
        other hand agent's private skill or human-curated `skills/task/*.md` cards.
        """
        role_key = str(role or "").strip().lower()
        role_body = bundle.role_body(role_key, shared=shared)
        g_card = self.get_card("general", general_skill) if self.enable_general else None
        p_card = self.get_card("primitive", primitive_skill)
        if p_card is None and g_card and g_card.uses_primitives:
            p_card = self.get_card("primitive", g_card.uses_primitives[0])
        if p_card is None:
            p_card = self.get_card("primitive", "grasp")

        mode_label = "compiled_shared" if shared else f"compiled_{role_key}"
        sections: list[str] = []
        chain: list[str] = []
        if role_body:
            if shared:
                hdr = f"### [1/3 顶层·视频编译共享 Skill: `{bundle.name}`]"
            elif role_key == "planner":
                hdr = f"### [1/3 顶层·Planner 私有视频 Skill: `{bundle.name}/planner_skill`]"
            elif role_key == "thumb":
                hdr = f"### [1/3 顶层·Thumb 私有视频 Skill (仅大拇指视角): `{bundle.name}/thumb_skill`]"
            else:
                hdr = f"### [1/3 顶层·Four-Finger 私有视频 Skill (仅四指视角): `{bundle.name}/four_finger_skill`]"
            sections.append(f"{hdr}\n{role_body}")
            chain.append(f"{mode_label}:{bundle.name}")
        if g_card is not None and role_key != "planner":
            sections.append(f"### [2/3 中层·通用操控 Skill: `{g_card.name}`]\n{g_card.body}")
            chain.append(f"general:{g_card.name}")
        if p_card is not None and role_key != "planner":
            sections.append(f"### [3/3 底层·本轮原子原语 Skill: `{p_card.name}`]\n{p_card.body}")
            chain.append(f"primitive:{p_card.name}")

        resolved = {
            "task_skill": f"{mode_label}:{bundle.name}",
            "general_skill": g_card.name if (g_card and role_key != "planner") else "none",
            "primitive_skill": p_card.name if (p_card and role_key != "planner") else "none",
            "chain": " -> ".join(chain) if chain else "none",
        }
        text = "\n\n".join(sections) if sections else "遵循双边力闭合原则：先轻触对位，建立对向多指接触后再加紧抬升。"
        return text, resolved

    def load_skill(self, skill_name: str) -> str:
        """Backward-compatible single-name lookup across all layers."""
        clean = str(skill_name or "").strip().removesuffix(".md")
        for layer in SKILL_LAYERS:
            card = self.get_card(layer, clean)
            if card is not None:
                return card.body
        # Fallback to flat file if any legacy file exists
        legacy = self.skills_dir / f"{clean}.md"
        if legacy.is_file():
            _, body = _parse_frontmatter(legacy.read_text(encoding="utf-8"))
            return body
        text, _ = self.compose_skill_stack(primitive_skill="grasp")
        return text

    def save_distilled_skill(self, skill_name: str, markdown_body: str, *, layer: str = "task") -> Path:
        target_layer = layer if layer in SKILL_LAYERS else "task"
        clean = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in skill_name).strip("_")
        target = self.skills_dir / target_layer / f"{clean or 'learned_skill'}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown_body.strip() + "\n", encoding="utf-8")
        return target
