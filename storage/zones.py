"""Zone + rule CRUD. Zones are optional: with none configured, list_zones() == []
and the rest of the system keeps logging events without zone context."""
import json
import sqlite3
from schemas.models import Zone, ZoneRule


def _zone(row) -> Zone:
    return Zone(id=row["id"], name=row["name"], polygon=[tuple(p) for p in json.loads(row["polygon_json"])],
                ref_width=row["ref_width"], ref_height=row["ref_height"])


def create_zone(conn, zone: Zone) -> Zone:
    try:
        cur = conn.execute("INSERT INTO zones(name,polygon_json,ref_width,ref_height) VALUES(?,?,?,?)",
                           (zone.name, json.dumps(zone.polygon), zone.ref_width, zone.ref_height))
    except sqlite3.IntegrityError:
        raise ValueError(f"A zone named {zone.name!r} already exists")
    conn.commit()
    return zone.model_copy(update={"id": cur.lastrowid})


def list_zones(conn) -> list[Zone]:
    return [_zone(r) for r in conn.execute("SELECT * FROM zones ORDER BY id")]


def get_zone_by_name(conn, name: str):
    r = conn.execute("SELECT * FROM zones WHERE name=?", (name.strip(),)).fetchone()
    return _zone(r) if r else None


def update_zone(conn, zone_id: int, name=None, polygon=None) -> Zone:
    cur = get_zone(conn, zone_id)
    if cur is None:
        raise KeyError(f"zone {zone_id} not found")
    new = Zone(id=zone_id, name=name or cur.name, polygon=polygon or cur.polygon,
               ref_width=cur.ref_width, ref_height=cur.ref_height)   # re-validates
    try:
        conn.execute("UPDATE zones SET name=?, polygon_json=? WHERE id=?",
                     (new.name, json.dumps(new.polygon), zone_id))
    except sqlite3.IntegrityError:
        raise ValueError(f"A zone named {new.name!r} already exists")
    conn.commit()
    return new


def get_zone(conn, zone_id: int):
    r = conn.execute("SELECT * FROM zones WHERE id=?", (zone_id,)).fetchone()
    return _zone(r) if r else None


def delete_zone(conn, zone_id: int) -> bool:
    cur = conn.execute("DELETE FROM zones WHERE id=?", (zone_id,))   # rules cascade
    conn.commit()
    return cur.rowcount > 0


def add_rule(conn, zone_id: int, rule: ZoneRule) -> ZoneRule:
    if get_zone(conn, zone_id) is None:
        raise KeyError(f"zone {zone_id} not found")
    cur = conn.execute("INSERT INTO zone_rules(zone_id,rule_json,enabled) VALUES(?,?,?)",
                       (zone_id, rule.model_dump_json(exclude={"id", "zone_id"}), int(rule.enabled)))
    conn.commit()
    return rule.model_copy(update={"id": cur.lastrowid, "zone_id": zone_id})


def list_rules(conn, zone_id=None) -> list[ZoneRule]:
    q, args = "SELECT * FROM zone_rules", ()
    if zone_id is not None:
        q, args = q + " WHERE zone_id=?", (zone_id,)
    return [ZoneRule(**json.loads(r["rule_json"]), id=r["id"], zone_id=r["zone_id"])
            for r in conn.execute(q + " ORDER BY id", args)]


def update_rule(conn, rule_id: int, rule: ZoneRule) -> ZoneRule:
    cur = conn.execute("UPDATE zone_rules SET rule_json=?, enabled=? WHERE id=?",
                       (rule.model_dump_json(exclude={"id", "zone_id"}), int(rule.enabled), rule_id))
    conn.commit()
    if cur.rowcount == 0:
        raise KeyError(f"rule {rule_id} not found")
    return rule.model_copy(update={"id": rule_id})


def delete_rule(conn, rule_id: int) -> bool:
    cur = conn.execute("DELETE FROM zone_rules WHERE id=?", (rule_id,))
    conn.commit()
    return cur.rowcount > 0
