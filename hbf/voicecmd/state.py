"""VoiceCmd device state: schema, validation, argument normalisers and entity resolvers.

Example states (phone and desktop): `python -m hbf.voicecmd.state --examples`. SCHEMA_VERSION changes whenever a field is added, renamed or re-typed.

A state is a plain JSON dict. Every top-level key in TOP_LEVEL is always present (empty list / dict / null when it does
not apply, e.g. `windows` on a phone is the app switcher). Ids are short strings unique within their list.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re

SCHEMA_VERSION = "voicecmd-state-1"

DEVICE_TYPES = ("phone", "desktop")
OS_STYLES = {"phone": ("ios", "android"), "desktop": ("windows", "macos")}
SCREEN_VIEWS = ("lock", "home", "app", "desktop")
APP_CATEGORIES = ("communication", "media", "productivity", "utilities", "social", "navigation", "health", "shopping",
                  "smart_home", "news", "games", "photo_video", "browser", "finance", "travel", "system")
FILE_KINDS = ("pdf", "docx", "xlsx", "pptx", "txt", "jpg", "png", "mp4", "mp3", "zip", "csv", "pages", "key",
              "numbers", "folder_shortcut")
MEDIA_KINDS = ("song", "album", "playlist", "podcast_episode", "podcast_show", "audiobook", "video", "show", "movie",
               "channel", "radio")
HOME_TYPES = ("light", "thermostat", "lock", "tv", "speaker", "plug", "kettle", "oven", "fan", "blinds", "camera",
              "doorbell", "vacuum")
CALL_DIRECTIONS = ("incoming", "outgoing", "missed")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
MEALS = ("breakfast", "lunch", "dinner", "bedtime")

# key -> (python type(s), description). The doc (the VoiceCmd state schema (hbf/voicecmd/state.py)) explains each one in full.
TOP_LEVEL = {
    "schema_version": (str, "always SCHEMA_VERSION"),
    "state_id": (str, "unique id of this state (= item id of the scenario / command)"),
    "device_type": (str, "phone | desktop"),
    "os_style": (str, "ios | android (phone), windows | macos (desktop)"),
    "now": (str, "local date-time of the scenario, 'YYYY-MM-DDTHH:MM'"),
    "theme": (str, "light | dark (renderer)"),
    "wallpaper": (str, "wallpaper key (renderer)"),
    "user": (dict, "{name, home_city}"),
    "screen": (dict, "what the screenshot shows: {view, app, focus}"),
    "apps": (list, "installed apps [{app_id, name, logo_key, category, aliases}]"),
    "home_layout": (dict, "phone: {pages: [[app_id]], dock: [app_id]}; desktop: {dock: [app_id], desktop_icons: [file_id]}"),
    "contacts": (list, "[{contact_id, name, label, phone, email, favorite, aliases, recent}]"),
    "recent_calls": (list, "[{call_id, contact_id, number, direction, time, video}] newest first"),
    "message_threads": (list, "[{thread_id, name, participants, messages: [{from, text, time, read}]}] newest first"),
    "email_inbox": (list, "[{email_id, from_name, from_email, subject, snippet, time, read}] newest first"),
    "sent": (list, "messages / emails sent during the episode (simulator output; empty in an initial state)"),
    "folders": (list, "folder paths, e.g. 'Desktop', 'Documents/Taxes'"),
    "files": (list, "[{file_id, name, folder, kind, modified, size_kb}]"),
    "calendar": (list, "[{event_id, title, start, end, location, attendees, online}] by start"),
    "windows": (list, "open windows / app switcher [{window_id, app_id, title, focused, minimized, content}]"),
    "settings": (dict, "toggles (bool) + brightness / volume (0-10)"),
    "media": (dict, "{library: {app_id: [item]}, now_playing: item-ref | null}"),
    "smart_home": (list, "[{device_id, name, room, type, state, aliases}]"),
    "alarms": (list, "[{alarm_id, time, day, repeat, label, enabled}]"),
    "timers": (list, "[{timer_id, duration_s, label, remaining_s}]"),
    "reminders": (list, "[{reminder_id, text, time}]"),
    "lists": (list, "[{list_id, name, aliases, items}]"),
    "medications": (list, "[{med_id, drug, dose, times, refills_left, reminders}]"),
    "saved_places": (list, "[{place_id, name, address, aliases}]"),
    "call_state": (dict, "{status: idle | ringing | active, contact_id, number, video}"),
    "notifications": (list, "[{notif_id, app_id, title, text, time}] newest first"),
    "activity": (list, "simulator log of non-mutating actions (searches, navigation, screenshots); empty initially"),
}


# ------------------------------------------------------------------------------------------------ helpers
def norm(text) -> str:
    """Lowercase, '&' -> 'and', drop punctuation (keep apostrophes inside words), collapse spaces."""
    t = str(text if text is not None else "").lower().replace("&", " and ")
    t = re.sub(r"[‘’`]", "'", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def digits(text) -> str:
    return re.sub(r"\D", "", str(text or ""))


def now_of(state) -> dt.datetime:
    return dt.datetime.fromisoformat(state["now"])


def by_id(items, key, value):
    return next((x for x in items if x.get(key) == value), None)


# ------------------------------------------------------------------------------------------------ time parsing
_WD = {"monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3,
       "thur": 3, "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5, "sunday": 6, "sun": 6}
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"])}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MEAL_WORDS = {"breakfast": "breakfast", "morning meal": "breakfast", "lunch": "lunch", "lunchtime": "lunch",
               "dinner": "dinner", "dinnertime": "dinner", "supper": "dinner", "bedtime": "bedtime",
               "bed time": "bedtime", "before bed": "bedtime"}
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
             "forty five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "a": 1, "an": 1, "half an": 0.5, "half a": 0.5}


def _num(s):
    s = s.strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    return _NUMWORDS.get(s)


def parse_time(value, now: dt.datetime) -> dict | None:
    """-> {"date": "YYYY-MM-DD" | None, "time": "HH:MM" | None, "meal": str | None}, or None if unparseable.

    Accepts '7:50 AM', '7.50am', '19:50', '7 PM', 'noon', 'midnight', '7 in the morning', 'Tuesday 9:45 AM',
    'tomorrow at 3pm', 'next Friday 10 AM', '2026-03-15 14:00', '2026-03-15T14:00', 'March 15 2 PM', '8/15/2023 1:15',
    'in 2 hours', 'in 90 minutes', 'in half an hour', meal words ('with lunch', 'at bedtime', 'dinner time').
    """
    if value is None:
        return None
    s = str(value).strip().lower()
    s = s.replace("a.m.", "am").replace("p.m.", "pm").replace("o'clock", "").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip(" .,")
    if not s:
        return None
    # clock hours spoken as words ("at six", "seven thirty pm")
    hw = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "eleven": 11, "twelve": 12}
    m = re.search(r"\b(?:at )?(" + "|".join(hw) + r")(?: (thirty|fifteen|forty five|forty-five))?(?= ?(am|pm|in the|at night|o'clock|$|,| on| every))", s)
    if m and not re.search(r"\b(in|for) (" + "|".join(hw) + r") (minutes?|hours?)", s):
        mins = {"thirty": 30, "fifteen": 15, "forty five": 45, "forty-five": 45}.get(m.group(2) or "", 0)
        s = s[:m.start(1)] + f"{hw[m.group(1)]}:{mins:02d}" + s[m.end():]
    # relative
    m = re.fullmatch(r"(?:in )?(\d+(?:\.\d+)?|an?|half an|half a|one|two|three|four|five|ten|fifteen|twenty|thirty|"
                     r"forty five|forty|fifty|sixty|ninety) ?(minutes?|mins?|hours?|hrs?|h|m)(?:,? (?:and )?(\d+) ?(?:minutes?|mins?))?(?: from now)?", s)
    if m and (s.startswith("in ") or s.endswith("from now")):
        n = _num(m.group(1))
        if n is not None:
            mins = n * 60 if m.group(2).startswith("h") else n
            if m.group(3):
                mins += int(m.group(3))
            t = now + dt.timedelta(minutes=mins)
            return {"date": t.date().isoformat(), "time": t.strftime("%H:%M"), "meal": None}
    for w, meal in _MEAL_WORDS.items():
        if re.search(rf"\b{w}\b", s) and not re.search(r"\d", s):
            return {"date": None, "time": None, "meal": meal}
    date = None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        date = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        rest = s[m.end():]
        s = s[:m.start()] + " " + (rest[1:] if rest.startswith("t") else rest)
    if date is None:
        m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", s)
        if m:
            y = int(m.group(3)) if m.group(3) else now.year
            y = y + 2000 if y < 100 else y
            try:
                date = dt.date(y, int(m.group(1)), int(m.group(2)))
            except ValueError:
                return None
            s = s[:m.start()] + " " + s[m.end():]
    if date is None:
        m = re.search(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.? (\d{1,2})(?:st|nd|rd|th)?\b(?:,? (\d{4}))?", s)
        if m:
            y = int(m.group(3)) if m.group(3) else now.year
            date = dt.date(y, _MONTHS[m.group(1)], int(m.group(2)))
            if not m.group(3) and date < now.date():
                date = date.replace(year=y + 1)
            s = s[:m.start()] + " " + s[m.end():]
    if date is None:
        if re.search(r"\btomorrow\b", s):
            date = now.date() + dt.timedelta(days=1)
        elif re.search(r"\btoday\b|\btonight\b", s):
            date = now.date()
        else:
            m = re.search(r"\b(" + "|".join(sorted(_WD, key=len, reverse=True)) + r")\b", s)
            if m:
                delta = (_WD[m.group(1)] - now.weekday()) % 7
                date = now.date() + dt.timedelta(days=delta or 7)
    # clock time
    t = None
    if re.search(r"\bnoon\b|\bmidday\b", s):
        t = (12, 0)
    elif re.search(r"\bmidnight\b", s):
        t = (0, 0)
    else:
        m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))? ?(am|pm|a|p)\b", s)
        if m:
            h, mi = int(m.group(1)), int(m.group(2) or 0)
            if h > 12 or mi > 59:
                return None
            h = h % 12 + (12 if m.group(3).startswith("p") else 0)
            t = (h, mi)
        else:
            m = re.search(r"\b(\d{1,2})[:.](\d{2})\b", s) or re.search(r"\bat (\d{1,2})\b()", s) or \
                re.fullmatch(r"(\d{1,2})()", s.strip())
            if m:
                h, mi = int(m.group(1)), int(m.group(2) or 0)
                if h > 23 or mi > 59:
                    return None
                if re.search(r"\b(evening|afternoon|tonight|night)\b", s) and h < 12:
                    h += 12
                t = (h, mi)
            elif re.search(r"\b(\d{1,2}) in the (morning|evening|afternoon)\b", s):
                pass
        m2 = re.search(r"\b(\d{1,2}) in the (morning|evening|afternoon)\b|\b(\d{1,2}) at night\b", s)
        if t is None and m2:
            h = int(m2.group(1) or m2.group(3))
            if (m2.group(2) in ("evening", "afternoon") or m2.group(3)) and h < 12:
                h += 12
            t = (h % 24, 0)
    if t is None and date is None:
        return None
    return {"date": date.isoformat() if date else None, "time": f"{t[0]:02d}:{t[1]:02d}" if t else None, "meal": None}


def resolve_datetime(value, now: dt.datetime) -> str | None:
    """Full 'YYYY-MM-DD HH:MM' for events / reminders: a time without a date is the next occurrence after now."""
    p = parse_time(value, now)
    if not p or p["meal"]:
        return None
    if p["time"] is None:
        return f"{p['date']} 09:00"
    if p["date"]:
        return f"{p['date']} {p['time']}"
    h, m = map(int, p["time"].split(":"))
    cand = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if cand <= now:
        cand += dt.timedelta(days=1)
    return cand.strftime("%Y-%m-%d %H:%M")


def parse_duration(value) -> int | None:
    """Seconds. '30 minutes', '1 hour 30 minutes', '90 min', '1.5 hours', 'half an hour', 'PT20M', 1800 (int = s);
    a bare number in a string ('20') is minutes."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    s = str(value).strip().lower()
    m = re.fullmatch(r"pt(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", s)
    if m and any(m.groups()):
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return int(float(s) * 60)
    m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", s)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    total, found = 0.0, False
    s = s.replace("half an hour", "30 minutes").replace("half a minute", "30 seconds").replace("an hour", "1 hour")
    s = s.replace("a minute", "1 minute")
    for w, n in sorted(_NUMWORDS.items(), key=lambda x: -len(x[0])):
        if w in ("a", "an", "half an", "half a"):
            continue
        s = re.sub(rf"\b{w}\b", str(n), s)
    for num, unit in re.findall(r"(\d+(?:\.\d+)?) ?(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b", s):
        found = True
        mult = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
        total += float(num) * mult
    m = re.search(r"(\d+) and a half hours?", s)
    if m:
        return int(m.group(1)) * 3600 + 1800
    return int(round(total)) if found else None


def parse_level(value) -> int | str | None:
    """0-10 int, or 'up' / 'down'. 'max' -> 10, 'min' / 'mute' -> 0, '50%' -> 5, 70 -> 7 (values > 10 are percent)."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
    else:
        s = norm(value)
        if s in ("up", "louder", "increase", "higher", "brighter", "raise", "more", "turn up"):
            return "up"
        if s in ("down", "quieter", "softer", "decrease", "lower", "dimmer", "darker", "less", "turn down", "dim"):
            return "down"
        if s in ("max", "maximum", "full", "highest", "100 percent", "loudest", "brightest"):
            return 10
        if s in ("min", "minimum", "lowest", "mute", "muted", "off", "zero", "0 percent"):
            return 0
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(?: percent| ?%)?", str(value).strip().lower().replace("percent", "%").replace(" %", "%"))
        if not m:
            m = re.fullmatch(r"(\d+(?:\.\d+)?)(?: percent)?", s)
        if not m:
            return None
        v = float(m.group(1))
        if "%" in str(value) or "percent" in str(value).lower():
            v = v / 10
    if v > 10:
        v = v / 10
    return max(0, min(10, int(round(v))))


def parse_repeat(value) -> list[str] | None:
    """-> sorted weekday list. 'every day' / 'daily' -> all 7; 'weekdays'; 'weekends'; 'Friday' / 'every Friday' /
    'Fridays'; 'Tuesday-Friday' / 'Tuesday through Friday' / 'Tue to Fri'; 'Mon, Wed, Fri'. None/'' / 'once' -> []."""
    if value is None:
        return []
    if isinstance(value, list):
        out = set()
        for v in value:
            out.update(parse_repeat(v) or [])
        return [d for d in WEEKDAYS if d in out]
    s = norm(re.sub(r"(?<=[a-zA-Z])\s*[-–]\s*(?=[a-zA-Z])", " through ", str(value)))
    if s in ("", "none", "once", "never", "no", "no repeat"):
        return []
    if re.search(r"\b(every ?day|daily|each day|all days)\b", s):
        return list(WEEKDAYS)
    if re.search(r"\bweekdays?\b|\bmonday (through|to|thru) friday\b|\bworkdays?\b", s):
        return list(WEEKDAYS[:5])
    if re.search(r"\bweekends?\b", s):
        return ["sat", "sun"]
    s = re.sub(r"s\b", "", s)  # fridays -> friday
    m = re.search(r"\b([a-z]+) (?:through|to|thru|until) ([a-z]+)\b", s) or re.search(r"\b([a-z]+) ([a-z]+)\b", s) \
        if ("through" in s or " to " in s or "thru" in s or "until" in s) else None
    if m and m.group(1) in _WD and m.group(2) in _WD:
        a, b = _WD[m.group(1)], _WD[m.group(2)]
        days = [(a + i) % 7 for i in range((b - a) % 7 + 1)]
        return [d for i, d in enumerate(WEEKDAYS) if i in days]
    days = {WEEKDAYS[_WD[w]] for w in re.findall(r"[a-z]+", s) if w in _WD}
    return [d for d in WEEKDAYS if d in days] if days else None


# ------------------------------------------------------------------------------------------------ resolvers
_ARTICLES = re.compile(r"^(the|my|our|a|an) ")


def _strip(s: str) -> str:
    s = norm(s)
    for _ in range(3):
        s = _ARTICLES.sub("", s)
    return s


def _names(item, *keys) -> set[str]:
    out = set()
    for k in keys:
        v = item.get(k)
        if isinstance(v, list):
            out.update(_strip(x) for x in v if x)
        elif v:
            out.add(_strip(v))
    return out


def _unique(cands):
    cands = list({id(c): c for c in cands}.values())
    return cands[0] if len(cands) == 1 else None


def resolve_contact(state, name):
    """-> ("contact", contact) | ("number", digits) | None. Full name or alias (exact after normalisation), a unique
    first name, or a phone number (>= 7 digits; matched to a saved contact when it is one)."""
    q = _strip(name or "")
    d = digits(name)
    if len(d) >= 7 and len(d) >= len(q.replace(" ", "")) - 2:
        c = next((c for c in state["contacts"] if digits(c.get("phone"))[-len(d):] == d or digits(c.get("phone")) == d), None)
        return ("contact", c) if c else ("number", d)
    if not q:
        return None
    hits = [c for c in state["contacts"] if q == _strip(c["name"])] or \
        [c for c in state["contacts"] if q in _names(c, "aliases")]
    if hits:
        c = _unique(hits)
        return ("contact", c) if c else None
    c = _unique([c for c in state["contacts"] if q == _strip(c["name"]).split(" ")[0]])
    return ("contact", c) if c else None


def resolve_thread(state, name):
    """Group thread by its name, else the contact's 1:1 thread (created by the simulator when missing)."""
    q = _strip(name or "")
    t = _unique([t for t in state["message_threads"] if t.get("name") and q == _strip(t["name"])])
    if t:
        return ("thread", t)
    return resolve_contact(state, name)


def resolve_email(state, to):
    s = str(to or "").strip()
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", s.lower()):
        return s.lower()
    r = resolve_contact(state, to)
    if r and r[0] == "contact" and r[1].get("email"):
        return r[1]["email"].lower()
    return None


def resolve_app(state, name):
    q = _strip(name or "")
    if not q:
        return None
    for qq in (q, re.sub(r" app$", "", q)):
        hits = [a for a in state["apps"] if qq == _strip(a["name"])]
        if hits:
            return _unique(hits)
        a = _unique([a for a in state["apps"] if qq in _names(a, "aliases")])
        if a:
            return a
    return None


def resolve_window(state, name):
    q = _strip(name or "")
    w = _unique([w for w in state["windows"] if q == _strip(w.get("title", ""))])
    if w:
        return w
    a = resolve_app(state, name)
    if a:
        ws = [w for w in state["windows"] if w["app_id"] == a["app_id"]]
        return ws[0] if len(ws) == 1 else None
    return None


def _file_keys(f):
    base = re.sub(r"\.[a-z0-9]{1,5}$", "", f["name"], flags=re.I)
    keys = {_strip(f["name"]), _strip(base), _strip(f"{f['folder']}/{f['name']}")}
    return keys


def resolve_file(state, name):
    q = _strip(name or "")
    if not q:
        return None
    return _unique([f for f in state["files"] if q in _file_keys(f)])


def _event_keys(e):
    keys = {_strip(e["title"])}
    for a in e.get("attendees") or []:
        keys |= {_strip(a), f"meeting with {_strip(a)}", f"call with {_strip(a)}"}
    return keys


def resolve_event(state, title, time=None):
    q = _strip(title or "")
    q = re.sub(r"^(meeting|appointment|event) with ", "meeting with ", q)
    cands = [e for e in state["calendar"] if q in _event_keys(e) or q.replace("meeting with ", "") in _event_keys(e)]
    if len(cands) > 1 and time:
        when = resolve_datetime(time, now_of(state))
        p = parse_time(time, now_of(state))
        cands = [e for e in cands if e["start"] == when or (p and p["time"] and e["start"][11:16] == p["time"]
                                                              and (not p["date"] or e["start"][:10] == p["date"]))]
    return cands[0] if len(cands) == 1 else None


def _media_items(state, app_id=None):
    for aid, items in state["media"]["library"].items():
        if app_id and aid != app_id:
            continue
        for it in items:
            yield aid, it


def resolve_media(state, title, app=None, artist=None):
    """-> (app_id, item) | None. Title, 'title by artist', or a show / podcast name (-> its newest episode); `artist`
    (optional) narrows items that share a title."""
    app_id = None
    if app:
        a = resolve_app(state, app)
        if not a:
            return None
        app_id = a["app_id"]
    q = _strip(title or "")
    q = re.sub(r"^(latest|newest|last|new) episode of ", "", q)
    if not q:
        return None
    hits = [(aid, it) for aid, it in _media_items(state, app_id)
            if q in {_strip(it["title"]), _strip(f"{it['title']} by {it.get('artist', '')}")}]
    if artist:
        qa = _strip(artist)
        hits = [(aid, it) for aid, it in hits if _strip(it.get("artist", "")) == qa]
    if not hits:
        eps = [(aid, it) for aid, it in _media_items(state, app_id) if it.get("show") and q == _strip(it["show"])]
        eps.sort(key=lambda x: x[1].get("released", ""), reverse=True)
        hits = eps[:1]
    if len({(a, it["media_id"]) for a, it in hits}) == 1:
        return hits[0]
    return None


_TYPE_WORDS = {"light": ["light", "lights", "lamp"], "thermostat": ["thermostat", "heat", "heating", "air conditioning",
               "ac", "temperature", "cooling", "air conditioner"], "lock": ["lock", "door", "door lock"],
               "tv": ["tv", "television"], "speaker": ["speaker", "speakers"], "plug": ["plug", "switch", "outlet"],
               "kettle": ["kettle"], "oven": ["oven"], "fan": ["fan"], "blinds": ["blinds", "shades", "curtains"],
               "camera": ["camera"], "doorbell": ["doorbell"], "vacuum": ["vacuum", "robot vacuum"]}


def _device_keys(d):
    keys = _names(d, "name", "aliases")
    room = _strip(d.get("room") or "")
    for w in _TYPE_WORDS.get(d["type"], []):
        if room:
            keys |= {f"{room} {w}", f"{w} in {room}", f"{w} in the {room}"}
    return keys


def resolve_device(state, name, types=None):
    q = _strip(name or "")
    devs = [d for d in state["smart_home"] if not types or d["type"] in types]
    d = _unique([d for d in devs if q in _device_keys(d)])
    if d:
        return d
    # a bare type word ("the thermostat", "the TV") when only one device of that type exists
    for t, words in _TYPE_WORDS.items():
        if q in words:
            return _unique([d for d in devs if d["type"] == t])
    return None


def resolve_list(state, name):
    q = re.sub(r" list$", "", _strip(name or ""))
    return _unique([l for l in state["lists"] if q in _names(l, "name", "aliases")
                    or q in {re.sub(r" list$", "", k) for k in _names(l, "name", "aliases")}])


def resolve_place(state, name):
    q = _strip(name or "")
    p = _unique([p for p in state["saved_places"] if q in _names(p, "name", "aliases", "address")])
    return ("saved", p) if p else (("free", q) if q else None)


def resolve_drug(state, name):
    q = _strip(name or "")
    return _unique([m for m in state["medications"] if q == _strip(m["drug"])
                    or q in {_strip(x) for x in m.get("aliases") or []}])


# ------------------------------------------------------------------------------------------------ validation
def validate_state(state) -> list[str]:
    """Structural checks; returns a list of problems (empty = valid)."""
    errs = []
    for k, (typ, _) in TOP_LEVEL.items():
        if k not in state:
            errs.append(f"missing key {k}")
        elif state[k] is not None and not isinstance(state[k], typ):
            errs.append(f"{k}: expected {typ.__name__}")
    extra = set(state) - set(TOP_LEVEL)
    if extra:
        errs.append(f"unknown keys {sorted(extra)}")
    if errs:
        return errs
    if state["schema_version"] != SCHEMA_VERSION:
        errs.append("schema_version")
    if state["device_type"] not in DEVICE_TYPES:
        errs.append("device_type")
    elif state["os_style"] not in OS_STYLES[state["device_type"]]:
        errs.append("os_style does not match device_type")
    try:
        dt.datetime.fromisoformat(state["now"])
    except ValueError:
        errs.append("now")
    if state["screen"].get("view") not in SCREEN_VIEWS:
        errs.append("screen.view")
    ids = {}
    for key, idk in (("apps", "app_id"), ("contacts", "contact_id"), ("recent_calls", "call_id"),
                     ("message_threads", "thread_id"), ("email_inbox", "email_id"), ("files", "file_id"),
                     ("calendar", "event_id"), ("windows", "window_id"), ("smart_home", "device_id"),
                     ("alarms", "alarm_id"), ("timers", "timer_id"), ("reminders", "reminder_id"),
                     ("lists", "list_id"), ("medications", "med_id"), ("saved_places", "place_id"),
                     ("notifications", "notif_id")):
        vals = [x.get(idk) for x in state[key]]
        if None in vals or len(set(vals)) != len(vals):
            errs.append(f"{key}: missing or duplicate {idk}")
        ids[key] = set(vals)
    app_ids, contact_ids = ids["apps"], ids["contacts"]
    for a in state["apps"]:
        if a.get("category") not in APP_CATEGORIES or not a.get("logo_key") or not a.get("name"):
            errs.append(f"app {a.get('app_id')}: name / logo_key / category")
    lay = state["home_layout"]
    used = [x for p in lay.get("pages", []) for x in p] + list(lay.get("dock", []))
    if any(x not in app_ids for x in used):
        errs.append("home_layout references unknown app")
    if any(x not in ids["files"] for x in lay.get("desktop_icons", [])):
        errs.append("home_layout.desktop_icons references unknown file")
    for c in state["recent_calls"]:
        if c.get("contact_id") and c["contact_id"] not in contact_ids or c.get("direction") not in CALL_DIRECTIONS:
            errs.append(f"recent_call {c.get('call_id')}")
    for t in state["message_threads"]:
        if any(p not in contact_ids for p in t.get("participants", [])):
            errs.append(f"thread {t['thread_id']}: unknown participant")
        for m in t.get("messages", []):
            if m.get("from") != "me" and m.get("from") not in contact_ids:
                errs.append(f"thread {t['thread_id']}: unknown sender")
    for f in state["files"]:
        if f.get("folder") not in state["folders"] or f.get("kind") not in FILE_KINDS:
            errs.append(f"file {f.get('file_id')}: folder / kind")
    for w in state["windows"]:
        if w.get("app_id") not in app_ids:
            errs.append(f"window {w.get('window_id')}: unknown app")
    if sum(bool(w.get("focused")) for w in state["windows"]) > 1:
        errs.append("more than one focused window")
    for aid, items in state["media"].get("library", {}).items():
        if aid not in app_ids:
            errs.append(f"media library of unknown app {aid}")
        for it in items:
            if it.get("kind") not in MEDIA_KINDS or not it.get("media_id") or not it.get("title"):
                errs.append(f"media item in {aid}")
    for d in state["smart_home"]:
        if d.get("type") not in HOME_TYPES:
            errs.append(f"device {d.get('device_id')}: type")
    for a in state["alarms"]:
        if not re.fullmatch(r"\d{2}:\d{2}", a.get("time", "")) or any(x not in WEEKDAYS for x in a.get("repeat", [])):
            errs.append(f"alarm {a.get('alarm_id')}")
    for k in ("brightness", "volume"):
        if not isinstance(state["settings"].get(k), int) or not 0 <= state["settings"][k] <= 10:
            errs.append(f"settings.{k}")
    if state["call_state"].get("status") not in ("idle", "ringing", "active"):
        errs.append("call_state.status")
    if state["screen"].get("app") and state["screen"]["app"] not in app_ids:
        errs.append("screen.app unknown")
    return errs


def empty_state(state_id: str, device_type: str, os_style: str, now: str) -> dict:
    """A valid state with no content (the generators fill it)."""
    return {
        "schema_version": SCHEMA_VERSION, "state_id": state_id, "device_type": device_type, "os_style": os_style,
        "now": now, "theme": "light", "wallpaper": "default", "user": {"name": "", "home_city": ""},
        "screen": {"view": "home" if device_type == "phone" else "desktop", "app": None, "focus": None},
        "apps": [], "home_layout": {"pages": [[]], "dock": []} if device_type == "phone" else
        {"dock": [], "desktop_icons": []},
        "contacts": [], "recent_calls": [], "message_threads": [], "email_inbox": [], "sent": [],
        "folders": ["Desktop", "Documents", "Downloads", "Pictures"], "files": [], "calendar": [], "windows": [],
        "settings": {"wifi": True, "bluetooth": True, "flashlight": False, "do_not_disturb": False,
                     "airplane_mode": False, "dark_mode": False, "location": True, "hotspot": False,
                     "night_shift": False, "auto_rotate": True, "captions": False, "large_text": False,
                     "brightness": 6, "volume": 5},
        "media": {"library": {}, "now_playing": None}, "smart_home": [], "alarms": [], "timers": [], "reminders": [],
        "lists": [], "medications": [], "saved_places": [],
        "call_state": {"status": "idle", "contact_id": None, "number": None, "video": False},
        "notifications": [], "activity": [],
    }


def clone(state) -> dict:
    return copy.deepcopy(state)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true", help="print the two doc examples (phone, desktop) as JSON")
    a = ap.parse_args()
    if a.examples:
        from hbf.voicecmd.examples import EXAMPLES
        print(json.dumps(EXAMPLES, indent=1))
