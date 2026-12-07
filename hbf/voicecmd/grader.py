"""VoiceCmd grader: rule-based, no LLM judge.

    from hbf.voicecmd.grader import grade
    g = grade(initial_state, reference_calls, predicted_calls)
    g == {"success": bool, "tool_match": bool, "args_match": bool, "state_match": bool, "n_pred": int,
          "n_failed_pred": int, "arg_errors": [...], "state_diff": [...]}

* tool_match   the predicted tool names equal the reference names, in order (an extra or missing call fails).
* args_match   tool_match, and every reference argument matches under its match type (hbf/voicecmd/tools.py:
               entities are resolved against the state at the time of the call, times / durations / levels are
               parsed, free text is fuzzy, token F1 >= TEXT_F1). An optional argument the reference leaves out may
               be given only with its default value.
* state_match  the final device state after the predicted calls equals the final state after the reference calls
               (simulator, hbf/voicecmd/simulator.py), with free-text fields compared fuzzily and the `screen` key
               ignored (what is on screen is not the request). It accepts equivalent ways to the same result
               (`set_volume("up")` vs `set_volume(7)` from 5) and catches calls that "look right" but act on the
               wrong object.
* success      = state_match (the headline number); tool_match / args_match are diagnostics.
* grade_any    several acceptable reference sequences (e.g. medication_reminder vs create_reminder for "Set a reminder
               to take glipizide at 6:30 PM"): best grade over them.
"""
from __future__ import annotations

import json
import re

from hbf.voicecmd import simulator as SIM
from hbf.voicecmd import state as S
from hbf.voicecmd import tools as T

TEXT_F1 = 0.8
# state keys (at any depth) whose string values are compared fuzzily
FUZZY_KEYS = {"text", "subject", "body", "query", "content", "title", "label", "name", "destination"}
IGNORE_KEYS = {"screen"}


def token_f1(a: str, b: str) -> float:
    ta, tb = S.norm(a).split(), S.norm(b).split()
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    common = 0
    rest = list(tb)
    for t in ta:
        if t in rest:
            rest.remove(t)
            common += 1
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def text_eq(a, b) -> bool:
    return S.norm(a) == S.norm(b) or token_f1(str(a), str(b)) >= TEXT_F1


def items_eq(a, b) -> bool:
    xa, xb = SIM._flatten_items(a), SIM._flatten_items(b)
    if len(xa) != len(xb):
        return False
    rest = list(xb)
    for x in xa:
        hit = next((y for y in rest if text_eq(x, y)), None)
        if hit is None:
            return False
        rest.remove(hit)
    return True


# ------------------------------------------------------------------------------------------------ argument match
_ENUM_SYN = {
    ("call_control", "action"): {"hangup": "hang_up", "end": "hang_up", "end_call": "hang_up", "stop": "hang_up",
                                 "pick_up": "answer", "accept": "answer", "reject": "decline", "call_back": "redial"},
    ("media_control", "action"): {"play": "resume", "unpause": "resume", "skip": "next", "next_track": "next",
                                  "next_song": "next", "previous_track": "previous", "back": "previous",
                                  "thumbs_up": "like", "thumbs_down": "dislike", "favorite": "add_to_favorites",
                                  "fast_forward": "skip_forward", "rewind": "skip_backward"},
    ("toggle_setting", "setting"): SIM._SETTING_SYN,
    ("toggle_setting", "state"): {"true": "on", "enable": "on", "enabled": "on", "yes": "on", "false": "off",
                                  "disable": "off", "disabled": "off", "no": "off"},
    ("smart_home", "action"): {"turn_on": "on", "turn_off": "off", "switch_on": "on", "switch_off": "off",
                               "dim": "set", "set_level": "set", "set_temperature": "set", "raise": "increase",
                               "lower": "decrease", "up": "increase", "down": "decrease", "brighten": "increase",
                               "mode": "set_mode", "channel": "set_channel", "change_channel": "set_channel",
                               "preheat": "set", "start": "on", "boil": "on"},
}


def _enum(tool, arg, v):
    k = S.norm(v).replace(" ", "_").replace("-", "_")
    return _ENUM_SYN.get((tool, arg), {}).get(k, k)


def _resolve(state, tool, arg, value, args):
    """Entity -> a hashable identity in `state`, or None if it does not resolve."""
    if tool in ("call_contact",):
        r = S.resolve_contact(state, value)
        return r and (r[0], r[1]["contact_id"] if r[0] == "contact" else r[1])
    if tool == "send_message":
        r = S.resolve_thread(state, value)
        if not r:
            return None
        return (r[0], r[1]["thread_id"] if r[0] == "thread" else r[1]["contact_id"] if r[0] == "contact" else r[1])
    if tool == "compose_email":
        return S.resolve_email(state, value)
    if arg == "app":
        a = S.resolve_app(state, value)
        if a is None and tool == "close_app":
            w = S.resolve_window(state, value)
            return w and w["app_id"]
        return a and a["app_id"]
    if tool == "switch_window":
        w = S.resolve_window(state, value)
        return w and w["window_id"]
    if tool == "open_file":
        f = S.resolve_file(state, value)
        return f and f["file_id"]
    if tool in ("join_meeting", "cancel_event", "reschedule_event"):
        e = S.resolve_event(state, value, args.get("time") if tool == "cancel_event" else None)
        return e and e["event_id"]
    if tool == "play_media" and arg == "title":
        r = S.resolve_media(state, value, args.get("app"), args.get("artist"))
        return r and (r[0], r[1]["media_id"])
    if tool == "play_media" and arg == "artist":
        return S.norm(value)
    if arg == "device":
        d = S.resolve_device(state, value, types=("speaker", "tv") if tool == "play_media" else None)
        return d and d["device_id"]
    if tool == "navigate_to":
        r = S.resolve_place(state, value)
        return r and (r[0], r[1]["place_id"] if r[0] == "saved" else r[1])
    if arg == "drug":
        m = S.resolve_drug(state, value)
        return m and m["med_id"]
    if tool == "add_to_list":
        l = S.resolve_list(state, value)
        return l and l["list_id"]
    return S.norm(value)


def _time_key(state, value):
    now = S.now_of(state)
    p = S.parse_time(value, now)
    if not p:
        return None
    if p["meal"]:
        return ("meal", p["meal"])
    return ("dt", S.resolve_datetime(value, now))


def arg_eq(state, tool, arg, ref, pred, ref_args, pred_args) -> bool:
    m = T.ARG_MATCH[tool][arg]
    if m == "entity":
        r = _resolve(state, tool, arg, ref, ref_args)
        p = _resolve(state, tool, arg, pred, pred_args)
        if tool == "navigate_to" and r and p and r[0] == p[0] == "free":
            return text_eq(r[1], p[1])
        return (r is not None and r == p) or (r is None and S.norm(ref) == S.norm(pred))
    if m == "time":
        return _time_key(state, ref) == _time_key(state, pred) and _time_key(state, ref) is not None
    if m == "duration":
        return S.parse_duration(ref) == S.parse_duration(pred)
    if m == "level":
        return S.parse_level(ref) == S.parse_level(pred)
    if m == "enum":
        if arg == "repeat":
            return S.parse_repeat(ref) == S.parse_repeat(pred)
        return _enum(tool, arg, ref) == _enum(tool, arg, pred)
    if m in ("number", "value"):
        a, b = SIM._num_or_none(ref), SIM._num_or_none(pred)
        if a is not None and b is not None:
            return abs(a - b) < 1e-6
        return _enum(tool, arg, ref) == _enum(tool, arg, pred)
    if m == "bool":
        def tb(x):
            return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1", "yes")
        return tb(ref) == tb(pred)
    if m == "items":
        return items_eq(ref, pred)
    if m == "name":
        strip = lambda x: re.sub(r"\.[a-z0-9]{1,5}$", "", S.norm(x))  # noqa: E731
        return strip(ref) == strip(pred)
    return text_eq(ref, pred)


def _call_parts(c):
    try:
        name, args = SIM._args(c)
    except SIM.ToolError:
        return (c.get("name") if isinstance(c, dict) else None), None
    return name, args


# ------------------------------------------------------------------------------------------------ state match
def _canon(x):
    return json.loads(json.dumps(x))


def state_diff(a, b, path="") -> list[str]:
    """Differences between two states, fuzzy on FUZZY_KEYS, ignoring IGNORE_KEYS."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'pred' if k in b else 'ref'}")
                continue
            if k in FUZZY_KEYS and isinstance(a[k], str) and isinstance(b[k], str):
                if not text_eq(a[k], b[k]):
                    out.append(f"{path}/{k}: '{a[k]}' != '{b[k]}'")
            elif k == "items" and isinstance(a[k], list) and isinstance(b[k], list):
                if not items_eq(a[k], b[k]):
                    out.append(f"{path}/{k}: {a[k]} != {b[k]}")
            else:
                out += state_diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} vs {len(b)} entries")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += state_diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def grade(state: dict, reference: list[dict], predicted: list[dict]) -> dict:
    ref_final, ref_res = SIM.run_calls(state, reference)
    if not all(r["ok"] for r in ref_res):
        raise ValueError(f"reference calls fail on this state: {ref_res}")
    pred_final, pred_res = SIM.run_calls(state, predicted or [])
    rp = [_call_parts(c) for c in reference]
    pp = [_call_parts(c) for c in (predicted or [])]
    tool_match = [n for n, _ in rp] == [n for n, _ in pp]
    arg_errors = []
    if tool_match:
        cur = state
        for (name, ra), (_, pa), rc in zip(rp, pp, reference):
            if pa is None:
                arg_errors.append(f"{name}: unparseable arguments")
                cur, _ = SIM.execute(cur, rc)
                continue
            for arg in T.ARGS[name]:
                if arg in ra:
                    if arg not in pa:
                        arg_errors.append(f"{name}.{arg}: missing")
                    elif not arg_eq(cur, name, arg, ra[arg], pa[arg], ra, pa):
                        arg_errors.append(f"{name}.{arg}: {pa[arg]!r} vs {ra[arg]!r}")
                elif arg in pa and pa[arg] != T.DEFAULTS[name].get(arg):
                    arg_errors.append(f"{name}.{arg}: extra {pa[arg]!r}")
            extra = set(pa) - set(T.ARGS.get(name, []))
            if extra:
                arg_errors.append(f"{name}: unknown args {sorted(extra)}")
            cur, _ = SIM.execute(cur, rc)
    diff = state_diff(_canon(ref_final), _canon(pred_final))
    return {"success": not diff, "tool_match": tool_match, "args_match": tool_match and not arg_errors,
            "state_match": not diff, "n_pred": len(pp), "n_failed_pred": sum(not r["ok"] for r in pred_res),
            "arg_errors": arg_errors, "state_diff": diff[:20]}


def grade_any(state: dict, references: list[list[dict]], predicted: list[dict]) -> dict:
    """Several acceptable reference call sequences (the first is the canonical one): the best grade over them,
    preferring success, then args_match, then tool_match. Adds `matched_ref` (index)."""
    best = None
    for i, ref in enumerate(references):
        g = grade(state, ref, predicted)
        g["matched_ref"] = i
        key = (g["success"], g["args_match"], g["tool_match"])
        if best is None or key > best[0]:
            best = (key, g)
    return best[1]
