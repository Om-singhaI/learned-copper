"""Report for the Freerouting baseline on the 119 PCBWorld test boards (issue 6).

scripts/freerouting_batch.py ran Freerouting 2.1.0 three times per board and scored every attempt with KiCad's
design rule check. This script reads those results and answers the question the batch summary could not: how
much of the clean pass is decided by the board before any track exists. It works in two steps.

Step 1 needs the local data folder. It copies the four small batch result files into docs/results/ (same rows,
LF line ends, refused if they hold an absolute path), runs the same design rule check as scripts/metrics.py on
scratch copies of every mirror unrouted.kicad_pcb and raw.kicad_pcb (at most three workers, cached under
data/freerouting/unrouted_drc/ and data/freerouting/human_drc/), and reduces every stored report to one row of
counts in docs/results/freerouting_test_drc_counts.csv. It also compares each session file with the report
Freerouting printed at the end of the same run (docs/results/freerouting_test_session_check.csv) and writes
the few facts that can only be read from the board and DSN files to
docs/results/freerouting_test_local_facts.json.

The session import loads unrouted.kicad_pcb in pcbnew and saves it in the current format, and every routed
attempt was checked after that step. KiCad calls the outline of a few old files malformed and accepts the
outline of the saved copy, so a board checked as an old file is not like for like with an attempt. Each
reference board is therefore checked both ways. Sources in the counts file:
  unrouted       unrouted.kicad_pcb after the same load and save, without a session; defines a passable board
  unrouted_file  a plain copy of unrouted.kicad_pcb
  human          the human raw.kicad_pcb as the batch checked it, an old file (reproduces the batch summary)
  human_saved    raw.kicad_pcb after the same load and save; the human reference row of the document
  r1, r2, r3     the three attempts

Step 2 reads only the tracked files under docs/results/ and writes docs/results/freerouting_test_report.json
plus a printed table, so every number can be rebuilt without the boards:

    .venv/bin/python scripts/freerouting_report.py                  # both steps (about 10 minutes the first time)
    .venv/bin/python scripts/freerouting_report.py --from-tracked   # step 2 only, from docs/results/

KiCad's zone refill is not fully repeatable: on one human board outside the clean set (kitspace_f-91w) the
number of hole clearance errors changes from one check of the same file to the next (46 to 55 seen). That
board is complete and fails every other definition on annular width and edge clearance errors, so no count
of boards depends on it, but --force-drc can change that one row of the counts file.

Definitions. Every violation counted here has error severity and a type in drc_batch.COPPER_TYPES.
  complete             zero unconnected items after zone refill
  clean pass           complete and zero violations (the batch definition, reproduced from the summary JSON)
  routed violation     a violation where at least one item is a track or a via. KiCad starts the description of
                       those items with "Track " or "Via " ("Track [VCC] on F.Cu, length 4.5020 mm",
                       "Via [GND] on F.Cu - B.Cu"); pads read "Pad ..." or "PTH pad ...", the outline reads
                       "Segment on Edge.Cuts", text reads "PCB text ...". A track against a pad counts as routed.
                       The annular width and drill size checks test one item, the first one listed, and may
                       name a zone or a footprint after it, so for those two types only the first item decides.
  zone violation       not routed, and at least one deciding item is a copper zone or a rule area
                       ("Zone [GND] on F.Cu, priority 0", "Rule Area on F.Cu"). Only the human boards have
                       zones, the routing problem has none.
  other violation      everything else: footprint pads against the board edge, pad annular rings, the outline.
                       These exist before routing; the check on the unrouted board confirms it per board.
  routing clean pass   complete and zero routed violations
  no edge              the same count without the copper_edge_clearance type
  passable board       the unrouted board has zero violations, so a perfect router could pass it
Attempt 1 is the single shot result. Best of three counts a board when at least one attempt passes under the
definition in that column, so the best attempt is picked per definition. Every attempt needs all three.
An attempt with no session file fails every definition.
"""
import argparse
import collections
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drc_batch import COPPER_TYPES, FIX, KICAD_CLI  # noqa: E402
from kicad_dsn import KICAD_PY  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/results"
TRACKED = ROOT / "docs/results"
FR_DIR = ROOT / "data/freerouting"
DRC_DIR = FR_DIR / "drc"
UNROUTED_DIR = FR_DIR / "unrouted_drc"
HUMAN_DIR = FR_DIR / "human_drc"
COPIED = ["freerouting_test.csv", "freerouting_test_attempts.csv", "freerouting_test_summary.json",
          "freerouting_test_mirror_compare.csv"]
COUNTS_CSV = TRACKED / "freerouting_test_drc_counts.csv"
SESSION_CSV = TRACKED / "freerouting_test_session_check.csv"
LOCAL_FACTS_JSON = TRACKED / "freerouting_test_local_facts.json"
REPORT_JSON = TRACKED / "freerouting_test_report.json"

EDGE = "copper_edge_clearance"
ROUTED_PREFIXES = ("Track ", "Via ")
ZONE_PREFIXES = ("Zone ", "Rule Area ")
FIRST_ITEM_TYPES = {"annular_width", "drill_out_of_range"}
# The load and save that the session import performs, run in KiCad's own Python.
RESAVE = "import sys, pcbnew, wx\nwx.App(False)\npcbnew.SaveBoard(sys.argv[2], pcbnew.LoadBoard(sys.argv[1]))\n"
ATTEMPTS = (1, 2, 3)
SOURCES = ["unrouted", "unrouted_file", "human", "human_saved"] + [f"r{k}" for k in ATTEMPTS]
# The scratch checks of step 1: file in the mirror folder, scratch folder, source name, load and save first.
CHECKS = [("unrouted.kicad_pcb", UNROUTED_DIR, "unrouted", True), ("unrouted.kicad_pcb", UNROUTED_DIR, "unrouted_file", False),
          ("raw.kicad_pcb", HUMAN_DIR, "human_saved", True)]
TIERS = ("easy", "medium", "hard")
COUNT_FIELDS = ["board_id", "source", "scored", "unconnected", "copper_errors", "copper_errors_no_edge",
                "routed_errors", "routed_errors_no_edge", "zone_errors", "zone_errors_no_edge", "other_errors",
                "other_errors_no_edge", "other_matches_unrouted", "by_type_routed", "by_type_zone", "by_type_other"]
SESSION_FIELDS = ["board_id", "attempt", "session_wires", "session_vias", "session_length_mm", "report_traces",
                  "report_vias", "report_length_mm", "report_incomplete", "kicad_unconnected"]
DEFINITIONS = ["complete", "clean_pass", "clean_pass_no_edge", "routing_clean_pass", "routing_clean_pass_no_edge"]
HUMAN_DEFINITIONS = DEFINITIONS + ["routing_or_zone_clean_pass", "routing_or_zone_clean_pass_no_edge"]
# Session against final report: a difference in total track length above this, or in via count, is a mismatch.
# The report records the largest difference among the attempts that agree; rounding alone stays far below it.
SESSION_LENGTH_TOL_MM = 0.01
PCBWORLD = {
    "source": "PCBWorld, arXiv 2607.05915, Freerouting baseline on the D3 test tiers (see docs/related-work.md)",
    "protocol": "clean pass at five attempts, KiCad 9 engine with patched severities",
    "clean_pass_rate": {"easy": 0.80, "medium": 0.78}, "boards": {"easy": 99, "medium": 10},
}


# Step 1: local data to tracked files.

def copy_result_files():
    """Copy the batch result files into docs/results/. Refuses a file that holds an absolute path."""
    TRACKED.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        text = (LOCAL / name).read_text().replace(str(ROOT) + "/", "")
        bad = re.search(r"/(?:Users|home|Applications|opt)/", text)
        if bad:
            sys.exit(f"{name}: absolute path near {text[max(0, bad.start() - 40):bad.end() + 40]!r}, not copied")
        (TRACKED / name).write_text(text.rstrip("\n") + "\n")


def run_reference_drc(board_ids, workers, timeout, force):
    """KiCad design rule check of scratch copies of the reference boards, same flags as metrics.run_drc_refill:
    the mirror unrouted.kicad_pcb after the pcbnew load and save that the session import performs and as a
    plain copy, and the human raw.kicad_pcb after the same load and save. A report that is already on disk and
    parses is kept. The timeout applies to each load and save and to each check. Returns {board_id: status}."""

    def check(src, folder, tag, resave):
        copy, out = folder / f"{src.parent.name}.{tag}.kicad_pcb", folder / f"{src.parent.name}.{tag}.json"
        if out.exists() and not force:
            try:
                json.load(open(out))["violations"]
                return "cached"
            except (OSError, ValueError, KeyError):
                pass
        for old in (out, copy):
            if old.exists():
                old.unlink()
        cmd = [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "--units", "mm", "--refill-zones",
               "-o", str(out), str(copy)]
        try:
            if resave:
                subprocess.run([KICAD_PY, "-c", RESAVE, str(src), str(copy)], capture_output=True, text=True,
                               timeout=timeout)
            else:
                copy.write_bytes(src.read_bytes())
            if not copy.exists():
                return f"{tag}: load and save failed"
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"{tag}: timeout"
        return "ok" if out.exists() else f"{tag}: no report"

    def one(bid):
        got = []
        for name, folder, tag, resave in CHECKS:
            src = FIX / bid / name
            got.append(check(src, folder, tag, resave) if src.exists() else f"missing {name}")
        bad = [g for g in got if g not in ("ok", "cached")]
        return bid, bad[0] if bad else ("cached" if set(got) == {"cached"} else "ok")

    for _, folder, _, _ in CHECKS:
        folder.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with ThreadPoolExecutor(workers) as ex:
        status = dict(ex.map(one, board_ids))
    tally = collections.Counter(status.values())
    print(f"design rule check of the reference boards: {dict(tally)} in {time.monotonic() - t:.0f} s")
    return status


def origin_of(violation):
    descs = [str(i.get("description", "")) for i in violation.get("items", [])]
    if violation.get("type") in FIRST_ITEM_TYPES:
        descs = descs[:1]
    if any(d.startswith(ROUTED_PREFIXES) for d in descs):
        return "routed"
    if any(d.startswith(ZONE_PREFIXES) for d in descs):
        return "zone"
    return "other"


def signature(violation):
    """Identity of a violation across two reports of one board: its type and the positions of its items,
    outline drawings left out. KiCad may name either of two outline segments that meet at a corner, and the
    mirror renamed duplicate references in the unrouted boards, so item texts are not compared."""
    items = violation.get("items", [])
    if violation.get("type") in FIRST_ITEM_TYPES:
        items = items[:1]
    pos = sorted((round(i.get("pos", {}).get("x", 0.0), 3), round(i.get("pos", {}).get("y", 0.0), 3))
                 for i in items if not str(i.get("description", "")).endswith(" on Edge.Cuts"))
    return (violation.get("type", ""), tuple(pos))


def read_report(path):
    """Counts for one DRC report, or None when the report is missing or unreadable."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    by = {"routed": collections.Counter(), "zone": collections.Counter(), "other": collections.Counter()}
    for v in d.get("violations", []):
        if v.get("severity") == "error" and v.get("type") in COPPER_TYPES:
            by[origin_of(v)][v["type"]] += 1
    row = {"scored": True, "unconnected": len(d.get("unconnected_items", []))}
    for o in ("routed", "zone", "other"):
        row[o + "_errors"] = sum(by[o].values())
        row[o + "_errors_no_edge"] = sum(n for t, n in by[o].items() if t != EDGE)
        row["by_type_" + o] = dict(sorted(by[o].items()))
    row["copper_errors"] = sum(row[o + "_errors"] for o in ("routed", "zone", "other"))
    row["copper_errors_no_edge"] = sum(row[o + "_errors_no_edge"] for o in ("routed", "zone", "other"))
    return row


def other_signatures(path):
    """Signatures of the violations with no track, via or zone item in one report."""
    d = json.load(open(path))
    c = collections.Counter()
    for v in d.get("violations", []):
        if v.get("severity") == "error" and v.get("type") in COPPER_TYPES and origin_of(v) == "other":
            c[signature(v)] += 1
    return c


def build_counts(board_ids):
    """One row per board and source: the unrouted board after load and save, the unrouted file as it is, the
    human board as an old file and after load and save, attempts 1 to 3. other_matches_unrouted says whether
    the violations with no track, via or zone are exactly those of the unrouted board: the plain file for the
    human board checked as an old file, the saved copy for every other source."""
    rows = []
    for bid in board_ids:
        paths = {"unrouted": UNROUTED_DIR / f"{bid}.unrouted.json", "human": DRC_DIR / f"{bid}.raw.json",
                 "unrouted_file": UNROUTED_DIR / f"{bid}.unrouted_file.json",
                 "human_saved": HUMAN_DIR / f"{bid}.human_saved.json"}
        paths.update({f"r{k}": DRC_DIR / f"{bid}.r{k}.freerouting.json" for k in ATTEMPTS})
        saved = other_signatures(paths["unrouted"]) if paths["unrouted"].exists() else None
        plain = other_signatures(paths["unrouted_file"]) if paths["unrouted_file"].exists() else None
        for src in SOURCES:
            base = plain if src == "human" else saved
            r = read_report(paths[src])
            row = {c: "" for c in COUNT_FIELDS}
            row.update(board_id=bid, source=src, scored=False)
            if r is not None:
                row.update(r)
                for o in ("routed", "zone", "other"):
                    row["by_type_" + o] = json.dumps(r["by_type_" + o], separators=(",", ":"))
                if src != "unrouted" and base is not None:
                    row["other_matches_unrouted"] = other_signatures(paths[src]) == base
            rows.append(row)
    with open(COUNTS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COUNT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def parse_session(path):
    """Wires, vias and total wire length in mm of the routes in a Specctra session file."""
    text = path.read_text(errors="replace")
    m = re.search(r"\(routes\s*\(resolution\s+(\w+)\s+(\d+)\)", text)
    unit, per_unit = (m.group(1), int(m.group(2))) if m else ("um", 10)
    to_mm = {"um": 0.001, "mm": 1.0, "mil": 0.0254, "inch": 25.4}.get(unit, 0.001) / per_unit
    i = text.find("(network_out")
    net = text[i:] if i >= 0 else ""
    wires, length = 0, 0.0
    for p in re.finditer(r"\(path\s+\S+\s+\d+\s+([-\d\s]+)\)", net):
        nums = [int(x) for x in p.group(1).split()]
        pts = list(zip(nums[0::2], nums[1::2]))
        wires += 1
        length += sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pts, pts[1:]))
    return wires, len(re.findall(r"\(via\s", net)), length * to_mm


def parse_final_report(path):
    """The JSON block Freerouting prints when it stops. Error output can follow it in the log, so the
    block is decoded from its start and whatever follows is ignored. The block says mm, but its lengths
    are ten times the session's lengths in mm on every attempt where the two agree, so they are 0.1 mm."""
    text = path.read_text(errors="replace")
    i = text.rfind("\n{\n")
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[i + 1:])[0]
    except ValueError:
        return None


def build_session_check(attempts):
    rows = []
    for a in attempts:
        bid, k = a["board_id"], a["attempt"]
        ses, log = FR_DIR / f"{bid}.r{k}.ses", FR_DIR / f"{bid}.r{k}.freerouting.log"
        if not ses.exists() or not log.exists():
            continue
        rep = parse_final_report(log)
        if rep is None:
            continue
        wires, vias, length = parse_session(ses)
        rows.append({"board_id": bid, "attempt": k, "session_wires": wires, "session_vias": vias,
                     "session_length_mm": round(length, 4), "report_traces": rep["items"]["trace_count"],
                     "report_vias": rep["vias"]["total_count"],
                     "report_length_mm": round(rep["traces"]["total_length"] / 10.0, 4),
                     "report_incomplete": rep["connections"]["incomplete_count"],
                     "kicad_unconnected": a["unconnected"]})
    with open(SESSION_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SESSION_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def dsn_clearance_types(board_ids):
    """Clearance rule types named in the DSN files Freerouting read, with the number of files naming each."""
    c = collections.Counter()
    for bid in board_ids:
        p = FIX / bid / "unrouted.dsn"
        if p.exists():
            types = set(re.findall(r"\(clearance\s+[-\d.]+\s*(?:\(type\s+(\w+)\))?", p.read_text(errors="replace")))
            c.update(t or "default" for t in types)
    return dict(sorted(c.items()))


def board_file_formats(board_ids):
    """Format version of each unrouted.kicad_pcb (by year for dated versions) and how many of the files hold an
    edge clearance or minimum annular width setting or sit next to a project file. With none of the three
    KiCad applies its default board setup rules. (Mounting hole footprints described as "no annular" are
    not a setting; they are the pads that fail the annular width rule.)"""
    versions, edge, annular, project = collections.Counter(), 0, 0, 0
    for bid in board_ids:
        p = FIX / bid / "unrouted.kicad_pcb"
        if p.exists():
            text = p.read_text(errors="replace")
            m = re.search(r"\(version (\d+)\)", text)
            v = m.group(1) if m else "unknown"
            versions[v[:4] if len(v) == 8 else v] += 1
            edge += "edge_clearance" in text
            annular += bool(re.search(r"\((?:via_min_annulus|min_via_annular_width|min_annular_width)\b", text))
            project += p.with_suffix(".kicad_pro").exists()
    return {"format_versions": dict(sorted(versions.items())), "files_with_an_edge_clearance_setting": edge,
            "files_with_an_annular_width_setting": annular, "files_with_a_project_file": project}


def rule_texts(board_ids):
    """The constraint KiCad names in each violation of the unrouted boards, with numbers of violations and
    boards. The text sits in the violation description, for example
    'Board edge clearance violation (board setup constraints edge clearance 0.5000 mm; actual 0.3 mm)'."""
    n, boards = collections.Counter(), collections.defaultdict(set)
    for bid in board_ids:
        p = UNROUTED_DIR / f"{bid}.unrouted.json"
        if not p.exists():
            continue
        for v in json.load(open(p)).get("violations", []):
            if v.get("severity") != "error" or v.get("type") not in COPPER_TYPES:
                continue
            m = re.search(r"\(([^;()]*);", v.get("description", ""))
            key = f"{v['type']}: {m.group(1).strip() if m else 'no constraint text'}"
            n[key] += 1
            boards[key].add(bid)
    return {k: {"violations": n[k], "boards": len(boards[k])} for k in sorted(n, key=lambda k: -n[k])}


def min_hole_settings(board_ids):
    """For each unrouted board with a hole size violation: the minimum hole KiCad names and the via_min_drill
    setting in the board file. They are equal when the rule is the board's own and not a KiCad default."""
    out = {}
    for bid in board_ids:
        p, pcb = UNROUTED_DIR / f"{bid}.unrouted.json", FIX / bid / "unrouted.kicad_pcb"
        if not p.exists() or not pcb.exists():
            continue
        named = sorted({m.group(1) for v in json.load(open(p)).get("violations", [])
                        if v.get("severity") == "error" and v.get("type") == "drill_out_of_range"
                        for m in [re.search(r"min hole ([\d.]+) mm", v.get("description", ""))] if m})
        if named:
            m = re.search(r"\(via_min_drill ([\d.]+)\)", pcb.read_text(errors="replace"))
            out[bid] = {"min_hole_named_by_kicad_mm": [float(x) for x in named],
                        "via_min_drill_in_the_board_file_mm": float(m.group(1)) if m else None}
    return out


def write_local_facts(board_ids):
    """Facts that need the board and DSN files, kept in their own tracked file so that step 2 never reads
    its own output."""
    facts = {"dsn_clearance_rule_types": dsn_clearance_types(board_ids),
             "unrouted_board_files": board_file_formats(board_ids),
             "unrouted_violation_constraints": rule_texts(board_ids),
             "unrouted_min_hole_settings": min_hole_settings(board_ids)}
    LOCAL_FACTS_JSON.write_text(json.dumps(facts, indent=1) + "\n")
    return facts


# Step 2: tracked files to the report.

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_tracked():
    boards = read_csv(TRACKED / "freerouting_test.csv")
    attempts = read_csv(TRACKED / "freerouting_test_attempts.csv")
    summary = json.load(open(TRACKED / "freerouting_test_summary.json"))
    counts = {}
    for r in read_csv(COUNTS_CSV):
        row = {"scored": r["scored"] == "True", "other_matches_unrouted": r["other_matches_unrouted"]}
        if row["scored"]:
            for c in COUNT_FIELDS[3:12]:
                row[c] = int(r[c])
            for o in ("routed", "zone", "other"):
                row["by_type_" + o] = json.loads(r["by_type_" + o])
        counts[(r["board_id"], r["source"])] = row
    session = read_csv(SESSION_CSV)
    try:
        local_facts = json.load(open(LOCAL_FACTS_JSON))
    except (OSError, ValueError):
        sys.exit(f"{LOCAL_FACTS_JSON.relative_to(ROOT)} is missing or unreadable. It is written by step 1 "
                 "(run without --from-tracked, with data/ in place); the report is not rebuilt without it.")
    return boards, attempts, summary, counts, session, local_facts


def passes(row):
    """Which definitions one scored report passes. An unscored attempt passes none."""
    if not row or not row["scored"]:
        return {d: False for d in HUMAN_DEFINITIONS}
    done = row["unconnected"] == 0
    return {
        "complete": done,
        "clean_pass": done and row["copper_errors"] == 0,
        "clean_pass_no_edge": done and row["copper_errors_no_edge"] == 0,
        "routing_clean_pass": done and row["routed_errors"] == 0,
        "routing_clean_pass_no_edge": done and row["routed_errors_no_edge"] == 0,
        "routing_or_zone_clean_pass": done and row["routed_errors"] + row["zone_errors"] == 0,
        "routing_or_zone_clean_pass_no_edge": done and row["routed_errors_no_edge"] + row["zone_errors_no_edge"] == 0,
    }


def rate_block(counts_by_def, n):
    return {d: {"boards": c, "rate": round(c / n, 4) if n else None} for d, c in counts_by_def.items()}


def block(ids, counts):
    """Counts and rates for one list of boards."""
    n = len(ids)
    per = {bid: [passes(counts.get((bid, f"r{k}"))) for k in ATTEMPTS] for bid in ids}
    human = {bid: passes(counts.get((bid, "human_saved"))) for bid in ids}
    as_file = {bid: passes(counts.get((bid, "human"))) for bid in ids}
    return {
        "boards": n,
        "attempt_1": rate_block({d: sum(per[b][0][d] for b in ids) for d in DEFINITIONS}, n),
        "best_of_three": rate_block({d: sum(any(p[d] for p in per[b]) for b in ids) for d in DEFINITIONS}, n),
        "every_attempt": rate_block({d: sum(all(p[d] for p in per[b]) for b in ids) for d in DEFINITIONS}, n),
        "human_reference": rate_block({d: sum(human[b][d] for b in ids) for d in HUMAN_DEFINITIONS}, n),
        "human_reference_as_old_file": rate_block({d: sum(as_file[b][d] for b in ids) for d in HUMAN_DEFINITIONS}, n),
    }


def is_passable(counts, bid, no_edge=False, source="unrouted"):
    u = counts.get((bid, source))
    return bool(u and u["scored"] and u["copper_errors_no_edge" if no_edge else "copper_errors"] == 0)


def scope(ids, counts):
    passable = [b for b in ids if is_passable(counts, b)]
    passable_ne = [b for b in ids if is_passable(counts, b, no_edge=True)]
    passable_file = [b for b in ids if is_passable(counts, b, source="unrouted_file")]
    return {
        "boards": len(ids), "passable_boards": len(passable), "passable_boards_no_edge": len(passable_ne),
        "passable_boards_as_old_file": len(passable_file),
        "unrouted_boards_checked": sum(1 for b in ids if counts.get((b, "unrouted"), {}).get("scored")),
        "on_all_boards": block(ids, counts),
        "on_passable_boards": block(passable, counts),
        "on_passable_boards_no_edge": block(passable_ne, counts),
        "on_passable_boards_as_old_file": block(passable_file, counts),
    }


def violations_by_type(ids, counts):
    """Attempt 1 violations by type, split by whether a track or via is involved, next to the unrouted board's
    own violations on the same boards (the boards whose attempt 1 was scored)."""
    before, added, unrouted = collections.Counter(), collections.Counter(), collections.Counter()
    scored = [b for b in ids if counts.get((b, "r1"), {}).get("scored")]
    for b in scored:
        r = counts[(b, "r1")]
        before.update(r["by_type_other"])
        before.update(r["by_type_zone"])
        added.update(r["by_type_routed"])
        u = counts.get((b, "unrouted"))
        if u and u["scored"]:
            unrouted.update(u["by_type_other"])
    types = sorted(set(before) | set(added) | set(unrouted), key=lambda t: -(before[t] + added[t]))
    return {
        "boards_with_attempt_1_scored": len(scored),
        "total": {"present_before_routing": sum(before.values()), "introduced_by_routing": sum(added.values()),
                  "on_the_unrouted_boards": sum(unrouted.values())},
        "by_type": {t: {"present_before_routing": before[t], "introduced_by_routing": added[t],
                        "on_the_unrouted_boards": unrouted[t]} for t in types},
    }


def unpassable_causes(ids, counts):
    """Unrouted boards with at least one violation, by type (a board can appear under several types)."""
    by = collections.Counter()
    boards = edge_only = annular_only = several = 0
    for b in ids:
        u = counts.get((b, "unrouted"))
        if not u or not u["scored"] or u["copper_errors"] == 0:
            continue
        types = set(u["by_type_other"]) | set(u["by_type_zone"]) | set(u["by_type_routed"])
        by.update(types)
        boards += 1
        edge_only += types == {EDGE}
        annular_only += types == {"annular_width"}
        several += len(types) > 1
    return {"boards": boards, "boards_by_type": dict(by.most_common()),
            "boards_with_only_copper_edge_clearance": edge_only, "boards_with_only_annular_width": annular_only,
            "boards_with_more_than_one_type": several}


def consistency(ids, counts):
    """How often the violations of a routed board that involve no track, via or zone are exactly the violations
    of its unrouted board (same type at the same item positions): the saved copy for the attempts and for the
    human board after load and save, the plain file for the human board checked as an old file. Also what the
    load and save changes on the unrouted boards and on the human boards."""
    out = {}
    for name, sources, base in (("attempts", [f"r{k}" for k in ATTEMPTS], "unrouted"),
                                ("human_reference", ["human_saved"], "unrouted"),
                                ("human_reference_as_old_file", ["human"], "unrouted_file")):
        rows = [counts[(b, s)] for b in ids for s in sources
                if counts.get((b, s), {}).get("scored") and counts[(b, s)]["other_matches_unrouted"] != ""]
        same_counts = sum(1 for b in ids for s in sources
                          if counts.get((b, s), {}).get("scored") and counts.get((b, base), {}).get("scored")
                          and counts[(b, s)]["by_type_other"] == counts[(b, base)]["by_type_other"])
        out[name] = {"reports_compared": len(rows),
                     "identical_violations": sum(1 for r in rows if r["other_matches_unrouted"] == "True"),
                     "identical_counts_by_type": same_counts}
    files = [b for b in ids if counts.get((b, "unrouted_file"), {}).get("scored")
             and counts.get((b, "unrouted"), {}).get("scored")]
    differ = [b for b in files if counts[(b, "unrouted_file")]["other_matches_unrouted"] != "True"]
    extra = collections.Counter()
    for b in differ:
        extra.update(collections.Counter(counts[(b, "unrouted_file")]["by_type_other"])
                     - collections.Counter(counts[(b, "unrouted")]["by_type_other"]))
    out["unrouted_file_against_saved_copy"] = {
        "boards_compared": len(files), "boards_that_differ": len(differ),
        "violations_only_in_the_old_file_by_type": dict(extra),
        "passable_as_saved_but_not_as_old_file": sum(
            1 for b in differ if counts[(b, "unrouted")]["copper_errors"] == 0
            and counts[(b, "unrouted_file")]["copper_errors"] > 0)}

    def by_type(row):
        c = collections.Counter()
        for o in ("routed", "zone", "other"):
            c.update(row["by_type_" + o])
        return c
    both = [b for b in ids if counts.get((b, "human"), {}).get("scored")
            and counts.get((b, "human_saved"), {}).get("scored")]
    changed = [b for b in both if by_type(counts[(b, "human")]) != by_type(counts[(b, "human_saved")])
               or counts[(b, "human")]["unconnected"] != counts[(b, "human_saved")]["unconnected"]]
    only_old, only_saved = collections.Counter(), collections.Counter()
    for b in changed:
        only_old.update(by_type(counts[(b, "human")]) - by_type(counts[(b, "human_saved")]))
        only_saved.update(by_type(counts[(b, "human_saved")]) - by_type(counts[(b, "human")]))
    flips = [b for b in both if passes(counts[(b, "human_saved")])["clean_pass"]
             and not passes(counts[(b, "human")])["clean_pass"]]
    out["human_file_against_saved_copy"] = {
        "boards_compared": len(both), "boards_whose_counts_differ": len(changed),
        "boards_whose_unconnected_count_differs": sum(
            1 for b in changed if counts[(b, "human")]["unconnected"] != counts[(b, "human_saved")]["unconnected"]),
        "violations_only_in_the_old_file_by_type": dict(only_old),
        "violations_only_in_the_saved_copy_by_type": dict(only_saved),
        "clean_pass_as_saved_but_not_as_old_file": len(flips),
        "violations_of_those_boards_as_old_file_by_type": dict(sum((by_type(counts[(b, "human")]) for b in flips),
                                                                   collections.Counter())),
        "clean_pass_as_old_file_but_not_as_saved": sum(
            1 for b in both if passes(counts[(b, "human")])["clean_pass"]
            and not passes(counts[(b, "human_saved")])["clean_pass"])}
    out["unrouted_boards_with_a_track_via_or_zone_violation"] = sum(
        1 for b in ids if counts.get((b, "unrouted"), {}).get("scored")
        and counts[(b, "unrouted")]["routed_errors"] + counts[(b, "unrouted")]["zone_errors"] > 0)
    out["attempts_with_a_zone_violation"] = sum(
        1 for b in ids for k in ATTEMPTS
        if counts.get((b, f"r{k}"), {}).get("scored") and counts[(b, f"r{k}")]["zone_errors"] > 0)
    return out


def length_and_vias(rows):
    """Attempt 1 against the human board. Rows with no routed board or no human track length are left out."""
    out = {}
    num = lambda r, c: float(r[c])
    for name, cond in (("all_boards", lambda r: True),
                       ("human_has_no_copper_zones", lambda r: r["human_copper_zones"] == "0"),
                       ("human_has_copper_zones", lambda r: r["human_copper_zones"] not in ("", "0"))):
        for suffix, done in (("", lambda r: True), ("_complete_on_attempt_1", lambda r: r["complete"] == "True")):
            sub = [r for r in rows if cond(r) and done(r) and r["import_ok"] == "True" and r["track_length_mm"] != ""
                   and r["human_track_length_mm"] not in ("", "0", "0.0")]
            b = {"boards": len(sub)}
            if sub:
                ratios = [num(r, "track_length_mm") / num(r, "human_track_length_mm") for r in sub]
                b.update({
                    "complete_on_attempt_1": sum(1 for r in sub if r["complete"] == "True"),
                    "length_ratio_median": round(statistics.median(ratios), 3),
                    "length_ratio_of_sums": round(sum(num(r, "track_length_mm") for r in sub)
                                                  / sum(num(r, "human_track_length_mm") for r in sub), 3),
                    "vias_routed": sum(int(r["vias"]) for r in sub),
                    "vias_human": sum(int(r["human_vias"]) for r in sub)})
            out[name + suffix] = b
    return out


def run_counts(ids, attempts):
    att = [a for a in attempts if a["board_id"] in ids]
    secs = [float(a["fr_runtime_s"]) for a in att if a["fr_runtime_s"] != ""]
    passes_run = [int(a["fr_passes_run"]) for a in att if a["fr_passes_run"] != ""]
    limit = lambda a: int(a["fr_passes_limit"])
    return {
        "attempts": len(att),
        "scored_attempts": sum(1 for a in att if a["import_ok"] == "True" and a["unconnected"] != ""),
        "timed_out_attempts": sum(1 for a in att if a["fr_timed_out"] == "True"),
        "boards_with_a_timeout": len({a["board_id"] for a in att if a["fr_timed_out"] == "True"}),
        "boards_timed_out_on_every_attempt": sum(
            1 for b in ids if all(a["fr_timed_out"] == "True" for a in att if a["board_id"] == b)),
        "no_session_attempts": sum(1 for a in att if a["fr_ses_written"] != "True"),
        "import_failed_attempts": sum(1 for a in att if a["fr_ses_written"] == "True" and a["import_ok"] != "True"),
        "nonzero_exit_attempts": sum(1 for a in att if a["fr_rc"] not in ("", "0")),
        "attempts_over_the_pass_limit": sum(1 for a in att if a["fr_passes_run"] != ""
                                            and int(a["fr_passes_run"]) > limit(a)),
        "attempts_at_999_passes": sum(1 for p in passes_run if p == 999),
        "passes_run_max": max(passes_run, default=0),
        "freerouting_seconds_per_attempt_median": round(statistics.median(secs), 1) if secs else None,
        "attempts_measured_longer_than_the_cap_without_being_killed": sum(
            1 for a in att if a["fr_runtime_s"] != "" and a["fr_timed_out"] != "True"
            and float(a["fr_runtime_s"]) > float(a["fr_timeout_s"])),
    }


def session_block(ids, session):
    """Session file against the report Freerouting printed at the end of the same run."""
    rows = [s for s in session if s["board_id"] in ids]
    diff = lambda s: abs(float(s["session_length_mm"]) - float(s["report_length_mm"]))
    vias = lambda s: s["session_vias"] != s["report_vias"]
    mism = [s for s in rows if diff(s) > SESSION_LENGTH_TOL_MM or vias(s)]
    keys = {(s["board_id"], s["attempt"]) for s in mism}
    scored = [s for s in rows if s["kicad_unconnected"] != ""]  # a session that failed import has no KiCad count
    says_done = [s for s in scored if s["report_incomplete"] == "0" and int(s["kicad_unconnected"]) > 0]
    says_open = [s for s in scored if s["report_incomplete"] != "0" and int(s["kicad_unconnected"]) == 0]
    agree = [s for s in rows if (s["board_id"], s["attempt"]) not in keys]
    return {
        "attempts_compared": len(rows),
        "attempts_compared_without_a_kicad_count": len(rows) - len(scored),
        "rule": f"mismatch when total track length differs by more than {SESSION_LENGTH_TOL_MM} mm or the via "
                "count differs",
        "mismatched_attempts": len(mism),
        "mismatched_by_more_than_1_mm": sum(1 for s in rows if diff(s) > 1.0),
        "mismatched_via_count": sum(1 for s in rows if vias(s)),
        "boards_with_a_mismatch": len({s["board_id"] for s in mism}),
        "largest_length_difference_when_matching_mm": round(max((diff(s) for s in agree), default=0.0), 4),
        "freerouting_complete_but_kicad_open": len(says_done),
        "of_those_mismatched": sum(1 for s in says_done if (s["board_id"], s["attempt"]) in keys),
        "freerouting_open_but_kicad_complete": len(says_open),
        "matching_attempts_where_the_two_counts_differ": sum(
            1 for s in agree if s["kicad_unconnected"] != "" and s["report_incomplete"] != s["kicad_unconnected"]),
        "complete_by_freerouting_count_attempt_1": sum(
            1 for s in rows if s["attempt"] == "1" and s["report_incomplete"] == "0"),
        "complete_by_kicad_attempt_1": sum(1 for s in rows if s["attempt"] == "1" and s["kicad_unconnected"] == "0"),
    }


def check_against_summary(report, summary, counts, attempts):
    """The batch summary and the attempts CSV must agree with what the stored reports say."""
    diffs = []
    names = {"attempt_1": "attempt_1", "best_attempt": "best_of_three", "every_attempt": "every_attempt"}
    for set_name in ("clean", "all"):
        pairs = [(summary[set_name], report["sets"][set_name]["overall"]["on_all_boards"], set_name)]
        pairs += [(summary[set_name]["by_pcbworld_tier"][t], report["sets"][set_name]["by_pcbworld_tier"][t]
                   ["on_all_boards"], f"{set_name} {t}") for t in TIERS]
        for s, mine, label in pairs:
            for theirs, ours in names.items():
                for d in ("complete", "clean_pass"):
                    if s[theirs][d] != mine[ours][d]["boards"]:
                        diffs.append(f"{label} {theirs} {d}: summary {s[theirs][d]}, reports {mine[ours][d]['boards']}")
            for theirs, d in (("human_complete", "complete"), ("human_clean_pass", "clean_pass")):
                if s[theirs] != mine["human_reference_as_old_file"][d]["boards"]:
                    diffs.append(f"{label} {theirs}: summary {s[theirs]}, "
                                 f"reports {mine['human_reference_as_old_file'][d]['boards']}")
    rows = 0
    for a in attempts:
        c = counts.get((a["board_id"], f"r{a['attempt']}"))
        scored = a["import_ok"] == "True" and a["unconnected"] != ""
        if scored != bool(c and c["scored"]):
            diffs.append(f"{a['board_id']} r{a['attempt']}: scored in one source only")
        elif scored:
            rows += 1
            if (int(a["unconnected"]), int(a["copper_violations"])) != (c["unconnected"], c["copper_errors"]):
                diffs.append(f"{a['board_id']} r{a['attempt']}: csv and report disagree")
    return {"reproduces_batch_summary": not diffs, "attempt_rows_checked": rows, "differences": diffs}


def build_report(boards, attempts, summary, counts, session, local_facts):
    tier = {b["board_id"]: b["pcbworld_tier"] for b in boards}
    sets = {"clean": [b["board_id"] for b in boards if b["clean"] == "True"], "all": [b["board_id"] for b in boards]}
    p = summary["protocol"]
    report = {
        "protocol": {
            "freerouting_version": p["freerouting_version"], "jar_build_date": p["jar_build_date"],
            "attempts_per_board": len(ATTEMPTS), "timeout_s": p["timeout_s"], "kicad_version": p["kicad_version"],
            "drc": p["drc"], "problem": p["problem"], "random_seed": p["random_seed"], "passes_flag": p["passes_flag"],
            "copper_types": sorted(COPPER_TYPES),
            "definitions": {
                "complete": "zero unconnected items after zone refill",
                "clean_pass": "complete and zero error severity violations of a type in copper_types",
                "routed violation": "an error severity copper violation where at least one item description "
                                    "starts with 'Track ' or 'Via '",
                "first item rule": "for annular_width and drill_out_of_range only the first item decides",
                "zone violation": "not routed, at least one item description starts with 'Zone ' or 'Rule Area '",
                "other violation": "neither of the two; present before routing",
                "routing_clean_pass": "complete and zero routed violations",
                "routing_or_zone_clean_pass": "complete and zero routed or zone violations (human boards only, "
                                              "the routed attempts have no zones)",
                "no_edge": "the same count without the copper_edge_clearance type",
                "passable board": "the unrouted board, after the load and save of the session import, has zero "
                                  "error severity copper violations (as_old_file: the same on the plain file)",
                "human_reference": "the human raw.kicad_pcb after the same load and save as the attempts",
                "human_reference_as_old_file": "the human raw.kicad_pcb as the batch checked it, without the "
                                               "load and save; this is the row the batch summary holds",
                "clean set": "test boards of tier clean in scripts/filter_boards.py: the human board is fully "
                             "connected after zone refill, has tracks and a valid outline, and has no shorts, "
                             "crossing tracks or clearance errors, so its human rows are selected by the filter",
                "best_of_three": "at least one of the three attempts passes under the same definition",
                "every_attempt": "all three attempts pass; an attempt with no session file fails",
            },
        },
        "sets": {}, "outside_the_clean_set": {}, "attempt_1_violations": {}, "unpassable_unrouted_boards": {}, "consistency": {},
        "attempt_1_against_human": {}, "run": {}, "session_against_final_report": {},
    }
    for name, ids in sets.items():
        report["sets"][name] = {"overall": scope(ids, counts),
                                "by_pcbworld_tier": {t: scope([b for b in ids if tier[b] == t], counts) for t in TIERS}}
        report["attempt_1_violations"][name] = violations_by_type(ids, counts)
        report["unpassable_unrouted_boards"][name] = unpassable_causes(ids, counts)
        report["consistency"][name] = consistency(ids, counts)
        report["attempt_1_against_human"][name] = length_and_vias([b for b in boards if b["board_id"] in set(ids)])
        report["run"][name] = run_counts(set(ids), attempts)
        report["session_against_final_report"][name] = session_block(set(ids), session)
    clean = set(sets["clean"])
    report["outside_the_clean_set"] = block([b for b in sets["all"] if b not in clean], counts)
    report["run"]["runtime_note"] = ("only the median seconds per attempt is reported: the machine slept during "
                                     "the run and the batch measured wall clock time, so totals, means and maxima "
                                     "are not usable. Ignore mean, max and total under freerouting_runtime_s in "
                                     "freerouting_test_summary.json and the column fr_runtime_total_s in "
                                     "freerouting_test.csv; they are kept only as copies of the batch output")
    report["checks"] = check_against_summary(report, summary, counts, attempts)
    report["local_facts"] = local_facts
    report["pcbworld_reference"] = PCBWORLD
    report["mirror_reference"] = summary.get("mirror_reference", {})
    return report


def print_table(report):
    cols = [("complete", "complete"), ("clean_pass", "clean"), ("clean_pass_no_edge", "no edge"),
            ("routing_clean_pass", "routing"), ("routing_clean_pass_no_edge", "rt no edge")]
    rows = [("attempt_1", "attempt 1"), ("best_of_three", "best of three"), ("every_attempt", "every attempt"),
            ("human_reference", "human reference"), ("human_reference_as_old_file", "human, old file")]

    def line(b):
        for rk, rt in rows:
            cells = "".join(f"{b[rk][d]['boards']:>6} {(b[rk][d]['rate'] or 0.0):>7.3f}" for d, _ in cols)
            print(f"  {rt:16}{cells}")

    def show(label, sc):
        for key, title in (("on_all_boards", f"{sc['boards']} boards"),
                           ("on_passable_boards", f"{sc['passable_boards']} passable"),
                           ("on_passable_boards_no_edge", f"{sc['passable_boards_no_edge']} passable without edge"),
                           ("on_passable_boards_as_old_file",
                            f"{sc['passable_boards_as_old_file']} passable when the unrouted file is checked as it is")):
            print(f"\n{label}, {title}")
            print(f"  {'':16}" + "".join(f"{h:>14}" for _, h in cols))
            line(sc[key])
    for name in ("clean", "all"):
        s = report["sets"][name]
        show(f"{name} set", s["overall"])
        for t in TIERS:
            show(f"{name} set, {t}", s["by_pcbworld_tier"][t])
    out = report["outside_the_clean_set"]
    print(f"\noutside the clean set, {out['boards']} boards")
    print(f"  {'':16}" + "".join(f"{h:>14}" for _, h in cols))
    line(out)
    hz = report["sets"]["clean"]["overall"]["on_all_boards"]["human_reference"]
    print(f"\nhuman boards of the clean set with zones counted as routed copper: "
          f"{hz['routing_or_zone_clean_pass']['boards']}, without the edge rule "
          f"{hz['routing_or_zone_clean_pass_no_edge']['boards']}")
    for name in ("clean", "all"):
        v = report["attempt_1_violations"][name]
        print(f"\nattempt 1 violations, {name} set ({v['boards_with_attempt_1_scored']} boards scored): "
              f"{v['total']['present_before_routing']} present before routing, "
              f"{v['total']['introduced_by_routing']} introduced by routing")
        for t, c in v["by_type"].items():
            print(f"  {t:24} before {c['present_before_routing']:>4}  introduced {c['introduced_by_routing']:>4}  "
                  f"unrouted boards {c['on_the_unrouted_boards']:>4}")
        c = report["consistency"][name]
        print(f"  consistency: {c['attempts']['identical_violations']} of {c['attempts']['reports_compared']} attempts "
              f"and {c['human_reference']['identical_violations']} of {c['human_reference']['reports_compared']} human "
              "boards carry exactly the unrouted board's violations")
        print(f"  human old file against saved copy: {c['human_file_against_saved_copy']}")
        print(f"  unrouted old file against saved copy: {c['unrouted_file_against_saved_copy']}")
        print(f"  unpassable unrouted boards by type: {report['unpassable_unrouted_boards'][name]}")
        h = report["attempt_1_against_human"][name]
        for k in ("human_has_no_copper_zones", "human_has_no_copper_zones_complete_on_attempt_1", "all_boards",
                  "all_boards_complete_on_attempt_1"):
            b = h[k]
            print(f"  length and vias, {k}: {b['boards']} boards, median length ratio {b.get('length_ratio_median')}, "
                  f"vias {b.get('vias_routed')} against {b.get('vias_human')}")
        r, s = report["run"][name], report["session_against_final_report"][name]
        print(f"  run: {r['attempts']} attempts, {r['scored_attempts']} scored, {r['timed_out_attempts']} timed out, "
              f"{r['import_failed_attempts']} import failures, median {r['freerouting_seconds_per_attempt_median']} s")
        print(f"  session against final report: {s['mismatched_attempts']} of {s['attempts_compared']} attempts differ; "
              f"Freerouting complete but KiCad open on {s['freerouting_complete_but_kicad_open']}, "
              f"{s['of_those_mismatched']} of them mismatched")
    ch = report["checks"]
    print(f"\nbatch summary reproduced: {ch['reproduces_batch_summary']} ({ch['attempt_rows_checked']} attempt rows checked)")
    for d in ch["differences"]:
        print("  difference:", d)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-tracked", action="store_true", help="skip step 1 and rebuild the report from docs/results/")
    ap.add_argument("--workers", type=int, default=3, help="parallel checks of the reference boards, at most 3")
    ap.add_argument("--timeout", type=int, default=300,
                    help="seconds for each load and save and each design rule check of a reference board")
    ap.add_argument("--force-drc", action="store_true", help="rerun the reference checks even when a report is cached")
    a = ap.parse_args()

    have_local = (LOCAL / COPIED[0]).exists() and DRC_DIR.exists()
    if not a.from_tracked and not have_local:
        print("no local batch results under data/, rebuilding from docs/results/ only")
    if not a.from_tracked and have_local:
        copy_result_files()
        ids = [b["board_id"] for b in read_csv(TRACKED / "freerouting_test.csv")]
        status = run_reference_drc(ids, max(1, min(a.workers, 3)), a.timeout, a.force_drc)
        failed = {b: s for b, s in status.items() if s not in ("ok", "cached")}
        if failed:
            print("reference boards without a report:", failed)
        build_counts(ids)
        build_session_check(read_csv(TRACKED / "freerouting_test_attempts.csv"))
        write_local_facts(ids)

    boards, attempts, summary, counts, session, local_facts = load_tracked()
    report = build_report(boards, attempts, summary, counts, session, local_facts)
    REPORT_JSON.write_text(json.dumps(report, indent=1) + "\n")
    print_table(report)
    print(f"wrote {REPORT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
