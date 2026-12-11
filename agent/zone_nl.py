"""Natural-language zone/rule commands -> validated ZoneInstruction.
The language model (if any) only fills an enumerated schema (named frame regions, rule params): it can never
invent polygon coordinates. Anything that cannot be resolved to a known region/zone becomes a clarification."""
import re
from typing import Optional
from pydantic import ValidationError
from schemas.models import Schedule, Zone, ZoneInstruction, ZoneRule
from schemas.pipeline import NLZoneParse
from storage import zones as zs

REGION_BOXES = {
    "left half": (0, 0, .5, 1), "right half": (.5, 0, 1, 1), "top half": (0, 0, 1, .5), "bottom half": (0, .5, 1, 1),
    "top-left quarter": (0, 0, .5, .5), "top-right quarter": (.5, 0, 1, .5),
    "bottom-left quarter": (0, .5, .5, 1), "bottom-right quarter": (.5, .5, 1, 1),
    "left third": (0, 0, 1 / 3, 1), "middle third": (1 / 3, 0, 2 / 3, 1), "right third": (2 / 3, 0, 1, 1),
    "top third": (0, 0, 1, 1 / 3), "centre third": (0, 1 / 3, 1, 2 / 3), "bottom third": (0, 2 / 3, 1, 1),
    "centre": (.25, .25, .75, .75), "whole frame": (0, 0, 1, 1)}
VEH = ["car", "truck", "motorcycle", "bus"]
NIGHT = ("22:00", "05:00")
DEFAULT_SEV = {"loitering": "high", "restricted_entry": "high", "repeat_entry": "low", "activity_in_schedule": "medium"}


def region_polygon(name: str):
    x1, y1, x2, y2 = REGION_BOXES[name]
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _region(t: str) -> Optional[str]:
    v = "top" if re.search(r"\b(top|upper)\b", t) else "bottom" if re.search(r"\b(bottom|lower)\b", t) else None
    h = "left" if re.search(r"\bleft\b", t) else "right" if re.search(r"\bright\b", t) else None
    if re.search(r"\b(quarter|quadrant|corner)\b", t) and v and h:
        return f"{v}-{h} quarter"
    if "third" in t:
        if h:
            return f"{h} third"
        if re.search(r"\b(middle|centre|center)\b", t) and not v:
            return "middle third" if re.search(r"vertical|column", t) else "centre third"
        if v:
            return f"{v} third"
    if re.search(r"\b(half|side)\b", t):
        for k in (h, v):
            if k:
                return f"{k} half"
    if re.search(r"\b(whole|entire|full|all of the)\b.*\b(frame|view|image|area)\b", t):
        return "whole frame"
    if re.search(r"\b(centre|center|middle)\b", t):
        return "centre"
    return None


def _time(tok: str) -> Optional[str]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", tok.strip())
    if not m:
        return None
    h, mi, ap = int(m[1]), int(m[2] or 0), m[3]
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}" if h < 24 and mi < 60 else None


def _schedule(t: str):
    m = re.search(r"(?:between|from)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+(?:and|to|until|till)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", t)
    if m:
        if not (_time(m[1]) and _time(m[2])):
            raise ValueError("could not read that time window (use HH:MM or e.g. 10pm)")
        return _time(m[1]), _time(m[2])
    if re.search(r"\b(at night|overnight|night[- ]?time|after dark|nights)\b", t):
        return NIGHT
    return None, None


def _name(text: str, t: str, zones) -> Optional[str]:
    for z in sorted(zones, key=lambda z: -len(z.name)):
        if z.name.lower() in t:
            return z.name
    m = re.search(r"[\"“']([^\"”']+)[\"”']", text) or re.search(r"\b(?:called|named|name it)\s+([A-Za-z0-9 _-]+?)(?:\s+(?:and|with|that|where|for|when|between|from|at|after)\b|[.,]|$)", text, re.I)
    return m[1].strip() if m else None


def regex_parse(text: str, zones) -> NLZoneParse:
    t = text.lower().strip()
    known = _name(text, t, zones)
    try:
        start, end = _schedule(t)
    except ValueError as e:
        return NLZoneParse(action="clarify", clarification_question=f"I {e}.")
    dm = re.search(r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)\b", t)
    dwell = int(float(dm[1]) * (60 if dm[2].startswith("m") else 1)) if dm else None
    if re.search(r"\b(delete|remove|drop)\b", t) and re.search(r"\bzone\b", t):
        n = known or (re.search(r"zone\s+(?:called\s+|named\s+)?([a-z0-9 _-]+)$", t) or [None, None])[1]
        return NLZoneParse(action="delete_zone", zone_name=n.strip() if n else None) if n else NLZoneParse(
            action="clarify", clarification_question="Which zone should I delete? Existing zones: " + (", ".join(z.name for z in zones) or "none") + ".")
    if re.search(r"\b(change|set|update|increase|reduce|lower|raise)\b", t) and "loiter" in t and known and dwell:
        return NLZoneParse(action="update_rule", zone_name=known, rule_type="loitering", dwell_seconds=dwell)
    region = _region(t)
    wants = re.search(r"\b(mark|make|create|define|add|restrict|monitor|set up|designate|treat|watch)\b", t)
    if not wants and not region:
        return NLZoneParse(action="clarify", clarification_question="I couldn't tell what zone change you want.")
    if region is None:
        return NLZoneParse(action="clarify", clarification_question=(
            "I can't reliably locate that area from words alone. Either draw it on a frame in the Zones & Rules page, or name a "
            "region of the frame: " + ", ".join(REGION_BOXES) + "."))
    classes = [c for c, w in [("person", r"person|people|human|pedestrian|intruder"), ("car", r"\bcars?\b"), ("truck", r"trucks?|pickup"),
               ("motorcycle", r"motorcycle|motorbike|\bbikes?\b"), ("bus", r"\bbus")] if re.search(w, t)]
    if re.search(r"vehicle", t):
        classes = sorted(set(classes) | set(VEH))
    rtype = ("loitering" if "loiter" in t else "repeat_entry" if re.search(r"repeat|more than \d+ times|multiple times", t) else
             "activity_in_schedule" if re.search(r"unexpected|activity", t) else
             "restricted_entry" if re.search(r"restrict|no[- ]entry|keep out|off[- ]limits|unauthori[sz]ed|forbidden", t) else None)
    mx = re.search(r"more than (\d+) times", t)
    sev = next((s for s in ("critical", "high", "medium", "low") if re.search(rf"\b{s}\b", t)), None)
    return NLZoneParse(action="create_zone", zone_name=_name(text, t, []) or region.title().replace("-", " "), region=region,
                       rule_type=rtype, object_classes=classes, dwell_seconds=dwell, max_entries=int(mx[1]) if mx else (1 if rtype == "repeat_entry" else None),
                       schedule_start=start, schedule_end=end, severity=sev)


def llm_parse(text: str, zones, llm) -> NLZoneParse:
    from llm_config import structured
    prompt = ("Convert the user's instruction about monitoring zones into the schema. Known zones: "
              f"{[z.name for z in zones]}. `region` must be one of {list(REGION_BOXES)} and ONLY if the user named such a region of the "
              "frame; otherwise use action=clarify with a short question. Never invent coordinates. 'At night' means 22:00-05:00.\n"
              f"Instruction: {text}")
    return structured(llm, NLZoneParse).invoke(prompt)


def _build_rule(p: NLZoneParse, partial: bool) -> Optional[ZoneRule]:
    if not p.rule_type:
        return None
    kw = {"rule_type": p.rule_type}
    classes = p.object_classes or (["person"] if p.rule_type == "loitering" else ["person"] + VEH if p.rule_type != "repeat_entry" else VEH)
    if p.object_classes or not partial:
        kw["object_classes"] = classes
    if p.rule_type == "loitering":
        kw["dwell_seconds"] = p.dwell_seconds or (None if partial else 180)
        if kw["dwell_seconds"] is None:
            del kw["dwell_seconds"]
    if p.rule_type == "repeat_entry" and (p.max_entries or not partial):
        kw["max_entries"] = p.max_entries or 1
    if p.schedule_start and p.schedule_end:
        kw["schedule"] = Schedule(start=p.schedule_start, end=p.schedule_end)
    kw["severity"] = p.severity or DEFAULT_SEV[p.rule_type] if not partial or p.severity else None
    if kw["severity"] is None:
        del kw["severity"]
    return ZoneRule(**kw)


def to_instruction(p: NLZoneParse, zones) -> ZoneInstruction:
    by = {z.name.lower(): z for z in zones}
    try:
        if p.action == "clarify":
            return ZoneInstruction(action="clarify", clarification_question=p.clarification_question or "Could you rephrase that?")
        if p.action == "delete_zone":
            z = by.get((p.zone_name or "").lower())
            return ZoneInstruction(action="delete_zone", zone_name=z.name) if z else ZoneInstruction(
                action="clarify", clarification_question=f"No zone named '{p.zone_name}'. Existing: {', '.join(by) or 'none'}.")
        if p.action == "update_rule":
            z = by.get((p.zone_name or "").lower())
            if not z or not p.rule_type:
                return ZoneInstruction(action="clarify", clarification_question="Which existing zone and rule should I update?")
            return ZoneInstruction(action="update_rule", zone_name=z.name, rule=_build_rule(p, partial=True))
        if not p.region or p.region not in REGION_BOXES:
            return ZoneInstruction(action="clarify", clarification_question=(
                "I can't reliably locate that area. Draw it on a frame in Zones & Rules, or choose a region: " + ", ".join(REGION_BOXES) + "."))
        name = (p.zone_name or p.region.title()).strip()
        if name.lower() in by:
            return ZoneInstruction(action="clarify", clarification_question=f"A zone named '{name}' already exists. Pick another name or edit it.")
        return ZoneInstruction(action="create_zone", zone_name=name, polygon=region_polygon(p.region), rule=_build_rule(p, partial=False))
    except (ValidationError, ValueError) as e:
        return ZoneInstruction(action="clarify", clarification_question=f"That configuration is invalid ({str(e).splitlines()[-1][:120]}). Could you restate it?")


def parse_zone_command(text: str, zones, llm=None) -> ZoneInstruction:
    p = None
    if llm is not None:
        try:
            p = llm_parse(text, zones, llm)
        except Exception:
            p = None
    return to_instruction(p or regex_parse(text, zones), zones)


def looks_like_zone_command(text: str) -> bool:
    t = text.lower()
    return bool(re.search(r"\b(zone|restrict\w*|off[- ]limits|keep out|no[- ]entry)\b", t) and
                re.search(r"\b(mark|make|create|define|add|restrict\w*|monitor|set|change|update|delete|remove|designate|treat)\b", t)) \
        and not t.rstrip().endswith("?")


def apply_instruction(conn, ins: ZoneInstruction) -> str:
    if ins.action == "clarify":
        return ins.clarification_question
    if ins.action == "create_zone":
        z = zs.create_zone(conn, Zone(name=ins.zone_name, polygon=ins.polygon))
        if ins.rule:
            zs.add_rule(conn, z.id, ins.rule)
        return f"Created zone '{z.name}'" + (f" with a {ins.rule.rule_type} rule." if ins.rule else " (no rule yet).")
    z = zs.get_zone_by_name(conn, ins.zone_name or "")
    if z is None:
        return f"No zone named '{ins.zone_name}'."
    if ins.action == "delete_zone":
        zs.delete_zone(conn, z.id)
        return f"Deleted zone '{z.name}' and its rules."
    existing = [r for r in zs.list_rules(conn, z.id) if r.rule_type == ins.rule.rule_type]
    if not existing:
        return f"Zone '{z.name}' has no {ins.rule.rule_type} rule to update; create one in Zones & Rules."
    changed = {k: getattr(ins.rule, k) for k in ins.rule.model_fields_set if k not in ("rule_type", "id", "zone_id")}
    zs.update_rule(conn, existing[0].id, existing[0].model_copy(update=changed))
    return f"Updated {ins.rule.rule_type} rule of '{z.name}': " + ", ".join(f"{k}={v}" for k, v in changed.items()) + "."
