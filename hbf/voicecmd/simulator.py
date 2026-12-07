"""VoiceCmd simulator: execute tool calls against a device state (hbf/voicecmd/state.py).

    from hbf.voicecmd.simulator import execute, run_calls
    new_state, result = execute(state, {"name": "call_contact", "arguments": {"name": "Talia Brandt"}})
    final, results = run_calls(state, calls)

`execute` never mutates its input; it returns a deep copy with the effect applied and a tool result dict, as a mock
API would ({"ok": true, ...} or {"ok": false, "error": "..."}). A failed call (unknown tool, missing argument,
unresolvable entity, wrong context such as hanging up with no call) leaves the state unchanged. Arguments are stored
in their normalised form (resolved ids, "HH:MM" times, seconds, 0-10 levels), so two calls that mean the same thing
leave the same state. Free text (message text, reminder text, search queries) is stored as given; the grader compares
it fuzzily.
"""
from __future__ import annotations

import datetime as dt
import json
import re

from hbf.voicecmd import state as S
from hbf.voicecmd import tools as T


class ToolError(Exception):
    pass


def _args(call) -> tuple[str, dict]:
    fn = call.get("function")
    if isinstance(fn, str):            # manifest form {"function": name, "args": {...}}
        name, args = fn, call.get("args", call.get("arguments", {}))
    else:                              # {"name", "arguments"} or OpenAI {"function": {"name", "arguments"}}
        name = call.get("name") or (fn or {}).get("name")
        args = call.get("arguments", (fn or {}).get("arguments", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            raise ToolError("arguments are not valid JSON")
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    return name, {k: v for k, v in args.items() if v is not None and v != ""}


def _new_id(items, key, prefix):
    n = len(items) + 1
    ids = {x[key] for x in items}
    while f"{prefix}{n}" in ids:
        n += 1
    return f"{prefix}{n}"


def _stamp(st):
    return st["now"].replace("T", " ")


def _log(st, kind, **kw):
    st["activity"].append({"type": kind, **kw})


def _foreground(st, app_id, title=None):
    """Bring an app to the front: on a desktop, focus (or open) its window; on a phone, it becomes the screen."""
    for w in st["windows"]:
        w["focused"] = False
    ws = [w for w in st["windows"] if w["app_id"] == app_id]
    if title:
        ws = [w for w in ws if w.get("title") == title]
    if ws:
        ws[0]["focused"], ws[0]["minimized"] = True, False
        win = ws[0]
    else:
        app = S.by_id(st["apps"], "app_id", app_id)
        win = {"window_id": _new_id(st["windows"], "window_id", "w"), "app_id": app_id,
               "title": title or app["name"], "focused": True, "minimized": False, "content": ""}
        st["windows"].append(win)
    st["screen"] = {"view": "app", "app": app_id, "focus": win["window_id"]}
    return win


def _app_by_category(st, *names):
    for n in names:
        a = S.resolve_app(st, n)
        if a:
            return a
    return None


# ------------------------------------------------------------------------------------------------ tools
def _open_app(st, a):
    app = S.resolve_app(st, a["app"])
    if not app:
        raise ToolError(f"no installed app named '{a['app']}'")
    _foreground(st, app["app_id"])
    return {"opened": app["name"]}


def _close_app(st, a):
    app = S.resolve_app(st, a["app"])
    if not app:
        w = S.resolve_window(st, a["app"])
        if not w:
            raise ToolError(f"no open app named '{a['app']}'")
        app = S.by_id(st["apps"], "app_id", w["app_id"])
    ws = [w for w in st["windows"] if w["app_id"] == app["app_id"]]
    if not ws and st["screen"].get("app") != app["app_id"]:
        raise ToolError(f"'{app['name']}' is not open")
    st["windows"] = [w for w in st["windows"] if w["app_id"] != app["app_id"]]
    if st["screen"].get("app") == app["app_id"]:
        st["screen"] = {"view": "home" if st["device_type"] == "phone" else "desktop", "app": None, "focus": None}
    if st["media"]["now_playing"] and st["media"]["now_playing"].get("app_id") == app["app_id"]:
        st["media"]["now_playing"] = None
    return {"closed": app["name"]}


def _switch_window(st, a):
    w = S.resolve_window(st, a["window"])
    if not w:
        raise ToolError(f"no single open window matches '{a['window']}'")
    _foreground(st, w["app_id"], w["title"])
    return {"focused": w["title"]}


def _take_screenshot(st, a):
    folder = "Pictures" if "Pictures" in st["folders"] else st["folders"][0]
    name = "Screenshot " + st["now"].replace("T", " at ").replace(":", ".") + ".png"
    f = {"file_id": _new_id(st["files"], "file_id", "f"), "name": name, "folder": folder, "kind": "png",
         "modified": st["now"], "size_kb": 900}
    st["files"].append(f)
    _log(st, "screenshot", file=name)
    return {"saved": f"{folder}/{name}"}


def _call_contact(st, a):
    r = S.resolve_contact(st, a["name"])
    if not r:
        raise ToolError(f"no single contact matches '{a['name']}'")
    video = bool(a.get("video", False)) if not isinstance(a.get("video"), str) else a["video"].lower() == "true"
    if r[0] == "contact":
        cid, num = r[1]["contact_id"], S.digits(r[1].get("phone"))
    else:
        cid, num = None, r[1]
    st["call_state"] = {"status": "active", "contact_id": cid, "number": num, "video": video}
    st["recent_calls"].insert(0, {"call_id": _new_id(st["recent_calls"], "call_id", "k"), "contact_id": cid,
                                  "number": num, "direction": "outgoing", "time": _stamp(st), "video": video})
    return {"calling": r[1]["name"] if cid else num, "video": video}


def _call_control(st, a):
    act = S.norm(a["action"]).replace(" ", "_")
    act = {"hangup": "hang_up", "end": "hang_up", "end_call": "hang_up", "stop": "hang_up", "pick_up": "answer",
           "accept": "answer", "reject": "decline", "call_back": "redial"}.get(act, act)
    cs = st["call_state"]
    if act == "answer":
        if cs["status"] != "ringing":
            raise ToolError("no incoming call")
        cs["status"] = "active"
    elif act == "decline":
        if cs["status"] != "ringing":
            raise ToolError("no incoming call")
        st["call_state"] = {"status": "idle", "contact_id": None, "number": None, "video": False}
    elif act == "hang_up":
        if cs["status"] == "idle":
            raise ToolError("no call in progress")
        st["call_state"] = {"status": "idle", "contact_id": None, "number": None, "video": False}
    elif act == "redial":
        last = next((c for c in st["recent_calls"] if c["direction"] == "outgoing"), None)
        if not last:
            raise ToolError("no number to redial")
        st["call_state"] = {"status": "active", "contact_id": last["contact_id"], "number": last["number"],
                            "video": last.get("video", False)}
        st["recent_calls"].insert(0, {**last, "call_id": _new_id(st["recent_calls"], "call_id", "k"),
                                      "time": _stamp(st)})
    else:
        raise ToolError(f"unknown call action '{a['action']}'")
    return {"call": st["call_state"]["status"]}


def _send_message(st, a):
    r = S.resolve_thread(st, a["name"])
    if not r:
        raise ToolError(f"no single contact or conversation matches '{a['name']}'")
    if r[0] == "thread":
        thread = r[1]
    elif r[0] == "contact":
        thread = next((t for t in st["message_threads"] if t["participants"] == [r[1]["contact_id"]]
                       and not t.get("name")), None)
        if thread is None:
            thread = {"thread_id": _new_id(st["message_threads"], "thread_id", "t"), "name": None,
                      "participants": [r[1]["contact_id"]], "messages": []}
            st["message_threads"].insert(0, thread)
    else:
        thread = {"thread_id": _new_id(st["message_threads"], "thread_id", "t"), "name": r[1],
                  "participants": [], "messages": []}
        st["message_threads"].insert(0, thread)
    thread["messages"].append({"from": "me", "text": str(a["text"]), "time": _stamp(st), "read": True})
    st["sent"].append({"type": "message", "thread_id": thread["thread_id"], "text": str(a["text"])})
    return {"sent_to": thread.get("name") or thread["participants"]}


def _compose_email(st, a):
    to = S.resolve_email(st, a["to"])
    if not to:
        raise ToolError(f"no email address for '{a['to']}'")
    st["sent"].append({"type": "email", "to": to, "subject": str(a.get("subject") or ""),
                       "body": str(a.get("body") or "")})
    return {"sent_to": to}


def _join_meeting(st, a):
    e = S.resolve_event(st, a["name"])
    if not e:
        raise ToolError(f"no single meeting matches '{a['name']}'")
    if not e.get("online"):
        raise ToolError(f"'{e['title']}' has no online meeting link")
    _log(st, "joined_meeting", event_id=e["event_id"])
    app = _app_by_category(st, e.get("online_app") or "", "Zoom", "Microsoft Teams", "Google Meet", "FaceTime", "Skype")
    if app:
        _foreground(st, app["app_id"])
    return {"joined": e["title"]}


def _set_alarm(st, a):
    p = S.parse_time(a["time"], S.now_of(st))
    if not p or not p["time"]:
        raise ToolError(f"cannot read alarm time '{a['time']}'")
    repeat = S.parse_repeat(a.get("repeat"))
    if repeat is None:
        raise ToolError(f"cannot read repeat '{a.get('repeat')}'")
    day = None
    if p["date"] and not repeat:
        # one-off alarm on a specific day; today / the next occurrence of a bare time are stored without a day
        nxt = S.resolve_datetime(p["time"], S.now_of(st))
        if nxt[:10] != p["date"]:
            day = p["date"]
    st["alarms"].append({"alarm_id": _new_id(st["alarms"], "alarm_id", "a"), "time": p["time"], "day": day,
                         "repeat": repeat, "label": str(a.get("label") or ""), "enabled": True})
    return {"alarm": p["time"], "repeat": repeat}


def _cancel_alarm(st, a):
    p = S.parse_time(a["time"], S.now_of(st))
    if not p or not p["time"]:
        raise ToolError(f"cannot read alarm time '{a['time']}'")
    hits = [x for x in st["alarms"] if x["time"] == p["time"]]
    if len(hits) != 1:
        raise ToolError(f"{len(hits)} alarms at {p['time']}")
    st["alarms"].remove(hits[0])
    return {"deleted": p["time"]}


def _set_timer(st, a):
    d = S.parse_duration(a["duration"])
    if not d:
        raise ToolError(f"cannot read duration '{a['duration']}'")
    st["timers"].append({"timer_id": _new_id(st["timers"], "timer_id", "m"), "duration_s": d,
                         "label": str(a.get("label") or ""), "remaining_s": d})
    return {"timer_s": d}


def _create_reminder(st, a):
    when = None
    if a.get("time"):
        when = S.resolve_datetime(a["time"], S.now_of(st))
        if not when:
            raise ToolError(f"cannot read time '{a['time']}'")
    st["reminders"].append({"reminder_id": _new_id(st["reminders"], "reminder_id", "r"), "text": str(a["text"]),
                            "time": when})
    return {"reminder": a["text"], "time": when}


def _create_event(st, a):
    when = S.resolve_datetime(a["time"], S.now_of(st))
    if not when:
        raise ToolError(f"cannot read time '{a['time']}'")
    end = (dt.datetime.fromisoformat(when) + dt.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    st["calendar"].append({"event_id": _new_id(st["calendar"], "event_id", "e"), "title": str(a["title"]),
                           "start": when, "end": end, "location": "", "attendees": [], "online": False})
    st["calendar"].sort(key=lambda e: e["start"])
    return {"event": a["title"], "start": when}


def _cancel_event(st, a):
    e = S.resolve_event(st, a["title"], a.get("time"))
    if not e:
        raise ToolError(f"no single event matches '{a['title']}'")
    st["calendar"] = [x for x in st["calendar"] if x["event_id"] != e["event_id"]]
    return {"cancelled": e["title"], "start": e["start"]}


def _reschedule_event(st, a):
    e = S.resolve_event(st, a["title"])
    if not e:
        raise ToolError(f"no single event matches '{a['title']}'")
    p = S.parse_time(a["time"], S.now_of(st))
    if not p or p["meal"]:
        raise ToolError(f"cannot read time '{a['time']}'")
    old = dt.datetime.fromisoformat(e["start"])
    length = dt.datetime.fromisoformat(e["end"]) - old
    if p["date"] and p["time"]:
        new = dt.datetime.fromisoformat(f"{p['date']} {p['time']}")
    elif p["date"]:
        new = dt.datetime.fromisoformat(f"{p['date']} {e['start'][11:16]}")
    else:  # a new time only: same day as before
        new = old.replace(hour=int(p["time"][:2]), minute=int(p["time"][3:]))
    e["start"], e["end"] = new.strftime("%Y-%m-%d %H:%M"), (new + length).strftime("%Y-%m-%d %H:%M")
    st["calendar"].sort(key=lambda x: x["start"])
    return {"moved": e["title"], "start": e["start"]}


def _play_media(st, a):
    r = S.resolve_media(st, a["title"], a.get("app"), a.get("artist"))
    if not r:
        raise ToolError(f"no single item titled '{a['title']}'" + (f" in {a['app']}" if a.get("app") else ""))
    app_id, item = r
    dev = None
    if a.get("device"):
        d = S.resolve_device(st, a["device"], types=("speaker", "tv"))
        if not d:
            raise ToolError(f"no speaker or TV named '{a['device']}'")
        dev = d["device_id"]
    st["media"]["now_playing"] = {"app_id": app_id, "media_id": item["media_id"], "state": "playing",
                                  "position_s": 0, "device_id": dev, "liked": None, "favorite": False}
    if dev is None:
        _foreground(st, app_id)
    return {"playing": item["title"], "app": app_id, "device": dev}


def _media_control(st, a):
    np_ = st["media"]["now_playing"]
    if not np_:
        raise ToolError("nothing is playing")
    act = S.norm(a["action"]).replace(" ", "_")
    act = {"play": "resume", "unpause": "resume", "skip": "next", "next_track": "next", "next_song": "next",
           "previous_track": "previous", "back": "previous", "thumbs_up": "like", "thumbs_down": "dislike",
           "favorite": "add_to_favorites", "fast_forward": "skip_forward", "rewind": "skip_backward"}.get(act, act)
    if act not in T.MEDIA_ACTIONS:
        raise ToolError(f"unknown media action '{a['action']}'")
    lib = st["media"]["library"][np_["app_id"]]
    idx = next(i for i, it in enumerate(lib) if it["media_id"] == np_["media_id"])
    if act == "pause":
        np_["state"] = "paused"
    elif act == "resume":
        np_["state"] = "playing"
    elif act == "stop":
        st["media"]["now_playing"] = None
    elif act in ("next", "previous", "next_chapter"):
        j = idx + (-1 if act == "previous" else 1)
        if act == "next_chapter":
            np_["chapter"] = np_.get("chapter", 1) + 1
        else:
            np_.update(media_id=lib[j % len(lib)]["media_id"], position_s=0, liked=None, favorite=False)
    elif act == "like":
        np_["liked"] = True
    elif act == "dislike":
        np_["liked"] = False
    elif act == "add_to_favorites":
        np_["favorite"] = True
    elif act == "restart":
        np_["position_s"] = 0
    else:
        sec = a.get("seconds")
        if sec is None:
            raise ToolError("skip needs seconds")
        try:
            sec = int(float(sec))
        except (TypeError, ValueError):
            sec = S.parse_duration(sec)
            if sec is None:
                raise ToolError(f"cannot read seconds '{a['seconds']}'")
        np_["position_s"] = max(0, np_["position_s"] + (sec if act == "skip_forward" else -sec))
    return {"now_playing": st["media"]["now_playing"]}


def _level(st, key, value):
    lv = S.parse_level(value)
    if lv is None:
        raise ToolError(f"cannot read level '{value}'")
    cur = st["settings"][key]
    st["settings"][key] = min(10, cur + 2) if lv == "up" else max(0, cur - 2) if lv == "down" else lv
    return {key: st["settings"][key]}


def _set_volume(st, a):
    return _level(st, "volume", a["level"])


def _set_brightness(st, a):
    return _level(st, "brightness", a["level"])


_SETTING_SYN = {"wi_fi": "wifi", "wireless": "wifi", "dnd": "do_not_disturb", "focus": "do_not_disturb",
                "airplane": "airplane_mode", "flight_mode": "airplane_mode", "torch": "flashlight",
                "location_services": "location", "gps": "location", "personal_hotspot": "hotspot",
                "dark_theme": "dark_mode", "night_mode": "night_shift", "night_light": "night_shift",
                "rotation": "auto_rotate", "subtitles": "captions", "closed_captions": "captions",
                "bigger_text": "large_text", "larger_text": "large_text", "text_size": "large_text"}


def _toggle_setting(st, a):
    key = S.norm(a["setting"]).replace(" ", "_").replace("-", "_")
    key = _SETTING_SYN.get(key, key)
    if key not in T.SETTINGS:
        raise ToolError(f"unknown setting '{a['setting']}'")
    val = S.norm(a["state"])
    if val in ("on", "true", "enable", "enabled", "yes", "1"):
        on = True
    elif val in ("off", "false", "disable", "disabled", "no", "0"):
        on = False
    elif val == "toggle":
        on = not st["settings"][key]
    else:
        raise ToolError(f"state must be on or off, got '{a['state']}'")
    st["settings"][key] = on
    return {key: on}


def _num_or_none(v):
    try:
        return float(re.sub(r"[^\d.\-]", "", str(v)))
    except ValueError:
        return None


def _smart_home(st, a):
    d = S.resolve_device(st, a["device"])
    if not d:
        raise ToolError(f"no single device matches '{a['device']}'")
    act = S.norm(a["action"]).replace(" ", "_")
    act = {"turn_on": "on", "turn_off": "off", "switch_on": "on", "switch_off": "off", "dim": "set",
           "set_level": "set", "set_temperature": "set", "raise": "increase", "lower": "decrease", "up": "increase",
           "down": "decrease", "brighten": "increase", "mode": "set_mode", "channel": "set_channel",
           "change_channel": "set_channel", "preheat": "set", "start": "on", "boil": "on"}.get(act, act)
    if act not in T.HOME_ACTIONS:
        raise ToolError(f"unknown action '{a['action']}'")
    s, typ, val = d["state"], d["type"], a.get("value")
    num = _num_or_none(val) if val is not None else None
    if act in ("on", "off"):
        if typ == "lock":
            raise ToolError("use lock / unlock")
        if typ == "thermostat":
            s["mode"] = s.get("last_mode", "heat") if act == "on" else "off"
        else:
            s["on"] = act == "on"
    elif act in ("lock", "unlock"):
        if typ != "lock":
            raise ToolError(f"'{d['name']}' is not a lock")
        s["locked"] = act == "lock"
    elif act in ("open", "close"):
        if typ not in ("blinds", "lock"):
            raise ToolError(f"'{d['name']}' cannot open or close")
        s["open"] = act == "open"
    elif act == "set_mode":
        if typ != "thermostat":
            raise ToolError("set_mode is for the thermostat")
        m = S.norm(val)
        m = {"heating": "heat", "cooling": "cool", "ac": "cool", "air conditioning": "cool"}.get(m, m)
        if m not in ("heat", "cool", "off", "auto"):
            raise ToolError(f"unknown mode '{val}'")
        s["mode"] = m
        if m != "off":
            s["last_mode"] = m
    elif act == "set_channel":
        if typ != "tv":
            raise ToolError("set_channel is for a TV")
        if not val:
            raise ToolError("set_channel needs a value")
        s["on"], s["channel"] = True, S.norm(re.sub(r"^the ", "", str(val), flags=re.I))
    elif act == "set":
        if num is None:
            raise ToolError("set needs a numeric value")
        if typ == "light":
            s["on"], s["level"] = num > 0, int(max(0, min(100, num)))
        elif typ == "thermostat":
            s["setpoint"] = int(num)
            if s.get("mode") == "off":
                s["mode"] = s.get("last_mode", "heat")
        elif typ == "oven":
            s["on"], s["temperature"] = True, int(num)
        elif typ in ("speaker", "tv"):
            s["volume"] = int(num)
        elif typ == "fan":
            s["on"], s["speed"] = num > 0, int(num)
        else:
            raise ToolError(f"cannot set a value on '{d['name']}'")
    else:  # increase / decrease
        sign = 1 if act == "increase" else -1
        if typ == "light":
            step = num if num is not None else 20
            s["level"] = int(max(0, min(100, s.get("level", 0) + sign * step)))
            s["on"] = s["level"] > 0
        elif typ == "thermostat":
            s["setpoint"] = int(s["setpoint"] + sign * (num if num is not None else 1))
        elif typ in ("speaker", "tv"):
            s["volume"] = int(max(0, s.get("volume", 5) + sign * (num if num is not None else 1)))
        elif typ == "oven":
            s["temperature"] = int(s.get("temperature", 350) + sign * (num if num is not None else 25))
        else:
            raise ToolError(f"cannot change the level of '{d['name']}'")
    return {"device": d["name"], "state": s}


def _file_window(st, app, f):
    """Focus the window that shows file f, or open a new one in `app` (phones: the app becomes the screen)."""
    for w in st["windows"]:
        w["focused"] = False
    w = next((w for w in st["windows"] if w.get("file_id") == f["file_id"]), None)
    if w is None:
        w = {"window_id": _new_id(st["windows"], "window_id", "w"), "app_id": app["app_id"],
             "title": f"{f['name']} - {app['name']}", "focused": True, "minimized": False, "content": "",
             "file_id": f["file_id"]}
        st["windows"].append(w)
    w["focused"], w["minimized"] = True, False
    st["screen"] = {"view": "app", "app": app["app_id"], "focus": w["window_id"]}
    return w


def _open_file(st, a):
    f = S.resolve_file(st, a["name"])
    if not f:
        raise ToolError(f"no single file named '{a['name']}'")
    app = _default_app(st, f["kind"])
    if app:
        _file_window(st, app, f)
    _log(st, "opened_file", file_id=f["file_id"])
    return {"opened": f["name"]}


_KIND_APPS = {"pdf": ["Adobe Acrobat", "Preview", "Files", "Microsoft Edge"], "docx": ["Microsoft Word", "Word", "Pages", "Google Docs"],
              "xlsx": ["Microsoft Excel", "Excel", "Numbers", "Google Sheets"], "pptx": ["Microsoft PowerPoint", "PowerPoint", "Keynote"],
              "txt": ["Notepad", "TextEdit", "Notes"], "jpg": ["Photos", "Preview", "Gallery"], "png": ["Photos", "Preview", "Gallery"],
              "mp4": ["Photos", "VLC", "QuickTime Player", "Media Player"], "mp3": ["Music", "VLC", "Media Player"],
              "csv": ["Microsoft Excel", "Excel", "Numbers"], "pages": ["Pages"], "key": ["Keynote"], "numbers": ["Numbers"]}


def _default_app(st, kind):
    for n in _KIND_APPS.get(kind, []):
        a = S.resolve_app(st, n)
        if a:
            return a
    return None


def _search_files(st, a):
    q = S.norm(a["query"])
    hits = [f["name"] for f in st["files"] if q and all(w in S.norm(f["name"]) for w in q.split())]
    _log(st, "file_search", query=str(a["query"]))
    return {"results": hits}


_DOC_EXT = {"word": "docx", "microsoft word": "docx", "google docs": "docx", "pages": "pages", "excel": "xlsx",
            "microsoft excel": "xlsx", "google sheets": "xlsx", "numbers": "numbers", "powerpoint": "pptx",
            "microsoft powerpoint": "pptx", "keynote": "key", "google slides": "pptx", "notes": "txt",
            "notepad": "txt", "textedit": "txt", "wordpad": "docx"}


def _create_document(st, a):
    app = S.resolve_app(st, a["app"])
    if not app:
        raise ToolError(f"no installed app named '{a['app']}'")
    ext = _DOC_EXT.get(S.norm(app["name"]))
    if not ext:
        raise ToolError(f"'{app['name']}' does not create documents")
    title = str(a["title"]).strip()
    name = title if title.lower().endswith("." + ext) else f"{title}.{ext}"
    f = {"file_id": _new_id(st["files"], "file_id", "f"), "name": name, "folder": "Documents", "kind": ext,
         "modified": st["now"], "size_kb": 12}
    st["files"].append(f)
    _file_window(st, app, f)
    return {"created": name}


def _type_text(st, a):
    w = next((w for w in st["windows"] if w["focused"]), None)
    if not w:
        raise ToolError("no open window to type into")
    w["content"] = (w.get("content") or "") + (" " if w.get("content") else "") + str(a["text"])
    return {"typed": len(str(a["text"]))}


def _navigate_to(st, a):
    r = S.resolve_place(st, a["place"])
    if not r:
        raise ToolError("no destination")
    dest = r[1]["place_id"] if r[0] == "saved" else r[1]
    _log(st, "navigation", destination=dest)
    app = _app_by_category(st, "Maps", "Google Maps", "Waze")
    if app:
        _foreground(st, app["app_id"])
    return {"navigating_to": r[1]["name"] if r[0] == "saved" else r[1]}


def _medication_reminder(st, a):
    m = S.resolve_drug(st, a["drug"])
    if not m:
        raise ToolError(f"'{a['drug']}' is not in the medication list")
    p = S.parse_time(a["time"], S.now_of(st))
    if not p or not (p["time"] or p["meal"]):
        raise ToolError(f"cannot read time '{a['time']}'")
    when = p["meal"] or p["time"]
    m.setdefault("reminders", [])
    if when not in m["reminders"]:
        m["reminders"].append(when)
    return {"drug": m["drug"], "reminder": when}


def _refill_prescription(st, a):
    m = S.resolve_drug(st, a["drug"])
    if not m:
        raise ToolError(f"'{a['drug']}' is not in the medication list")
    if m.get("refills_left", 0) <= 0:
        raise ToolError(f"no refills left for {m['drug']}")
    m["refills_left"] -= 1
    m["refill_requested"] = True
    return {"refill": m["drug"]}


def _flatten_items(items):
    if isinstance(items, str):
        items = [items]
    out = []
    for it in items or []:
        for part in re.split(r",| and |;", str(it)):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _add_to_list(st, a):
    lst = S.resolve_list(st, a["list"])
    if not lst:
        raise ToolError(f"no list named '{a['list']}'")
    items = _flatten_items(a["items"])
    if not items:
        raise ToolError("no items")
    lst["items"].extend(items)
    return {"list": lst["name"], "added": items}


def _web_search(st, a):
    _log(st, "web_search", query=str(a["query"]))
    return {"results": f"(web results for '{a['query']}')"}


HANDLERS = {n: globals()["_" + n] for n in T.TOOL_NAMES}


def execute(state: dict, call: dict) -> tuple[dict, dict]:
    st = S.clone(state)
    try:
        name, args = _args(call)
        if name not in HANDLERS:
            raise ToolError(f"unknown tool '{name}'")
        unknown = set(args) - set(T.ARGS[name])
        if unknown:
            raise ToolError(f"unknown argument(s) {sorted(unknown)}")
        missing = [a for a in T.REQUIRED[name] if a not in args]
        if missing:
            raise ToolError(f"missing argument(s) {missing}")
        res = HANDLERS[name](st, args)
    except ToolError as e:
        return S.clone(state), {"ok": False, "error": str(e)}
    except Exception as e:  # malformed values (wrong types) must never crash an episode
        return S.clone(state), {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return st, {"ok": True, **res}


def run_calls(state: dict, calls: list[dict]) -> tuple[dict, list[dict]]:
    results = []
    for c in calls:
        state, r = execute(state, c)
        results.append(r)
    return state, results
