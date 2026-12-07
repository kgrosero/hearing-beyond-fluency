"""VoiceCmd screenshots: render the picture tool's phone / laptop screenshot from a device state (voicecmd-state-1).

    python -m hbf.render.voicecmd_render --states <states.jsonl> --out <dir> [--per-state 1] [--seed 0] [--limit N]
    python -m hbf.render.voicecmd_render --manifest manifests/source/voicecmd_<x>_v1.jsonl --out <dir> \
        --images-manifest manifests/images/voicecmd_<x>_v1.jsonl [--split test] [--limit 20]

Input: a JSONL of device states (one per line, or records carrying it in meta.device_state / meta.device_state_path
when --manifest is given; then each record's `reference` (tool calls) is used ONLY to check, after rendering, that
the reference entity is visible on the screenshot and to count the candidates of its kind; it never changes what
is drawn). Output: <out>/<state_id>[_k].png, <out>/renders.jsonl (one row per image: path, screen type, look,
shown entities, visibility check, timing), and with --images-manifest a schema-compliant images manifest (the
source records with image_path filled and meta.image_origin / meta.screen).

Design (plan the paper "Screenshot rules"): the state's `screen`
({view, app, focus}) decides the screen; the template per app is chosen from SCREENS below; look (light/dark from
state.theme, font, wallpaper, density, battery, signal, device size) and the template variant are drawn from
sha256(state_id, seed, k), so a rerun is byte-identical. The renderer never sorts, highlights or annotates the
target: lists keep the state's own order rules (contacts alphabetical, logs newest first, events by start).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

from hbf.render import voicecmd_desktop as D
from hbf.render import voicecmd_phone as P
from hbf.render.voicecmd_ui import VC_DIR, is_fallback, logo_id, make_look, stable_int

from hbf.common.io_utils import DATA_DIR
REPO = Path(__file__).resolve().parents[2]

# ----------------------------------------------------------------------------------------------- app -> screen
# phone app (logo_key) -> candidate templates (one is picked per image by the seed; repeated = more likely)
PHONE_SCREENS = {}
for keys, screens in [
    (["ios_contacts", "google_contacts"], ["contacts"]),
    (["ios_phone", "google_phone"], ["recents", "recents", "favorites", "contacts_tabs"]),
    (["ios_messages", "google_messages", "whatsapp", "messenger", "signal", "telegram"], ["threads"]),
    (["ios_mail", "gmail", "ms_outlook", "windows_mail"], ["inbox"]),
    (["ios_calendar", "google_calendar"], ["calendar"]),
    (["ios_clock", "android_clock", "windows_clock"], ["alarms"]),
    (["ios_reminders", "ios_notes", "google_keep", "todoist", "evernote", "notion", "ms_onenote", "ms_todo"], ["reminders"]),
    (["spotify", "ios_music", "youtube_music", "pandora", "iheartradio", "ios_podcasts", "pocket_casts", "audible", "ios_books",
      "kindle", "netflix", "hulu", "max", "peacock", "disney_plus", "prime_video", "ios_tv", "youtube", "twitch", "paramount_plus",
      "amazon_music", "siriusxm", "soundcloud", "tidal", "tubi", "pluto_tv"], ["media"]),
    (["ios_settings", "android_settings"], ["settings", "control"]),
    (["ios_home", "google_home", "alexa", "smartthings", "philips_hue", "nest", "ring"], ["smart_home"]),
    (["ios_maps", "google_maps", "waze"], ["maps"]),
    (["ios_health", "medisafe", "cvs", "walgreens", "mychart"], ["meds"]),
    (["ios_files", "google_files", "google_drive", "dropbox", "onedrive", "icloud"], ["files"]),
    (["zoom", "ms_teams", "google_meet", "skype", "webex"], ["meetings"]),
    (["ios_facetime"], ["recents"]),
    (["ios_safari", "chrome", "firefox", "edge", "samsung_internet", "google"], ["browser"]),
]:
    for k in keys:
        PHONE_SCREENS[k] = screens

PHONE_BUILDERS = {
    "home": P.home, "app_library": P.app_library, "lock": P.lock, "switcher": P.app_switcher,
    "contacts": P.contacts, "contacts_tabs": lambda vm, lk, o: P.contacts(vm, lk, {**o, "phone_tabs": True}),
    "favorites": P.favorites, "recents": P.recents, "threads": P.threads, "conversation": P.conversation, "call": P.incoming_call,
    "inbox": P.inbox, "calendar": P.calendar, "alarms": P.alarms, "reminders": P.reminders_lists, "media": P.media_library,
    "now_playing": P.now_playing, "settings": P.settings_list, "control": P.control_centre, "smart_home": P.smart_home,
    "maps": P.maps, "meds": P.medications, "files": P.files_app, "meetings": P.meetings, "browser": P.browser,
    "timers": lambda vm, lk, o: P.alarms(vm, lk, {**o, "timers": True}), "compose": P.compose, "generic_app": P.generic_app, "keypad": P.keypad, "display": P.display_settings,
}
DESK_BUILDERS = {"desktop": D.desktop, "start": D.start_menu}

# Tool -> screen written down for the data pipeline (who sets state.screen): which screen shows the candidates of the
# tool's entity argument. Phone / desktop. Used for the docs and the dry-run example states; the renderer itself
# follows state.screen.
TOOL_SCREEN = {
    "open_app": ("home (page holding the app; app library 25 %)", "home = Start menu / Launchpad"),
    "close_app": ("app switcher (view 'switcher') or the app itself", "desktop with its windows"),
    "switch_window": ("app switcher", "desktop with its windows"),
    "take_screenshot": ("any current screen", "desktop"),
    "call_contact": ("Contacts app, or Phone app (recents / favourites / contacts tab)", "Teams / Skype / FaceTime window"),
    "call_control": ("incoming / active call screen (call_state ringing / active)", "desktop"),
    "send_message": ("Messages / WhatsApp threads, Contacts", "Messages / Teams / Slack chat list"),
    "compose_email": ("Mail / Gmail inbox, Contacts", "Outlook / Mail window"),
    "join_meeting": ("Zoom / Teams meetings list, Calendar", "Zoom / Teams window (upcoming meetings), Outlook calendar"),
    "set_alarm": ("Clock alarms", "Clock"), "cancel_alarm": ("Clock alarms", "Clock"),
    "set_timer": ("Clock (timers shown when running)", "Clock"), "create_reminder": ("Reminders lists", "Reminders / To Do"),
    "create_event": ("Calendar (agenda / day / 3-day)", "Outlook / Calendar week"),
    "cancel_event": ("Calendar", "Outlook / Calendar week"), "reschedule_event": ("Calendar", "Outlook / Calendar week"),
    "play_media": ("media app library (music list, podcast episodes, video posters, audiobook covers)", "Spotify / Music window"),
    "media_control": ("now playing / mini player, control centre", "media window with player bar"),
    "set_volume": ("control centre, now playing", "Settings (sound)"),
    "toggle_setting": ("Settings list or control centre / quick settings", "Settings (quick toggles)"),
    "set_brightness": ("control centre / quick settings", "Settings (display)"),
    "smart_home": ("Home / Google Home panel (rooms, device tiles)", "Home app window"),
    "open_file": ("Files app (recents / folder; list or grid)", "desktop icons, File Explorer / Finder folder"),
    "search_files": ("Files app", "File Explorer / Finder"), "create_document": ("home screen", "Word / Excel start screen"),
    "type_text": ("open document / Notes / conversation", "focused document window with its content"),
    "navigate_to": ("Maps with saved places", "-"), "medication_reminder": ("Health / Medisafe medication list", "-"),
    "refill_prescription": ("pharmacy app prescriptions (CVS / Walgreens) or medication list", "-"),
    "add_to_list": ("Reminders lists / Keep", "To Do"), "web_search": ("browser start page", "browser window"),
}


# ----------------------------------------------------------------------------------------------- view model
def pdt(s):
    return dt.datetime.strptime(s.replace("T", " ")[:16], "%Y-%m-%d %H:%M")


def fmt_number(d: str) -> str:
    d = "".join(ch for ch in str(d or "") if ch.isdigit())
    if len(d) == 10:
        return f"({d[:3]}) {d[3:6]}-{d[6:]}"
    if len(d) == 11 and d[0] == "1":
        return f"+1 ({d[1:4]}) {d[4:7]}-{d[7:]}"
    return d


def view_model(st: dict) -> dict:
    now = pdt(st["now"])
    apps = st.get("apps", [])
    app_by_id = {a["app_id"]: a for a in apps}
    contact_name = {c["contact_id"]: c["name"] for c in st.get("contacts", [])}
    calls = []
    for k in st.get("recent_calls", []):
        c = next((c for c in st["contacts"] if c["contact_id"] == k.get("contact_id")), None)
        calls.append({**k, "name": c["name"] if c else fmt_number(k.get("number")), "label": (c or {}).get("label")})
    threads = []
    for t in st.get("message_threads", []):
        msgs = t.get("messages") or []
        last = msgs[-1] if msgs else {"text": "", "time": st["now"].replace("T", " "), "from": "me"}
        names = [contact_name.get(p, p) for p in t.get("participants", [])]
        disp = t.get("name") or (", ".join(n.split()[0] for n in names) if len(names) > 1 else (names[0] if names else ""))
        threads.append({**t, "display": disp, "last": last["text"], "time": last["time"], "from_me": last.get("from") == "me",
                        "unread": sum(1 for m in msgs if m.get("from") != "me" and not m.get("read")), "group": len(names) > 1,
                        "messages": msgs})
    threads.sort(key=lambda t: t["time"], reverse=True)
    library = (st.get("media") or {}).get("library") or {}
    npr = (st.get("media") or {}).get("now_playing")
    now_playing = None
    if npr:
        item = next((it for it in library.get(npr.get("app_id"), []) if it["media_id"] == npr.get("media_id")), None)
        dev = next((d["name"] for d in st.get("smart_home", []) if d["device_id"] == npr.get("device_id")), None)
        now_playing = {**npr, "item": item, "device": dev}
    cs = st.get("call_state") or {}
    call = None
    if cs.get("status") in ("ringing", "active"):
        call = {**cs, "display": contact_name.get(cs.get("contact_id")) or fmt_number(cs.get("number"))}
    badges = {}
    for a in apps:
        k = a["logo_key"]
        if k in ("ios_messages", "google_messages"):
            n = sum(t["unread"] for t in threads)
        elif k in ("ios_mail", "gmail", "ms_outlook", "windows_mail"):
            n = sum(1 for m in st.get("email_inbox", []) if not m.get("read"))
        elif k in ("ios_phone", "google_phone"):
            n = sum(1 for c in st.get("recent_calls", []) if c["direction"] == "missed")
        else:
            n = sum(1 for x in st.get("notifications", []) if x.get("app_id") == a["app_id"])
        if n:
            badges[a["app_id"]] = n
    scr = st.get("screen") or {}
    focus = scr.get("focus")
    folders = st.get("folders", [])
    focus_kind = None
    if focus:
        for kind, lst, key in (("thread", st.get("message_threads", []), "thread_id"), ("event", st.get("calendar", []), "event_id"),
                               ("window", st.get("windows", []), "window_id"), ("contact", st.get("contacts", []), "contact_id"),
                               ("file", st.get("files", []), "file_id"), ("app", apps, "app_id")):
            if any(x.get(key) == focus for x in lst):
                focus_kind = kind
        if focus in folders:
            focus_kind = "folder"
    focus_folder = focus if focus_kind == "folder" else None
    if focus_kind == "file":
        focus_folder = next(f["folder"] for f in st["files"] if f["file_id"] == focus)
    hl = st.get("home_layout") or {}
    return {
        "state_id": st["state_id"], "os": st["os_style"], "device": st["device_type"], "now": now, "now_hhmm": now.strftime("%H:%M"),
        "user": (st.get("user") or {}).get("name", ""), "city": (st.get("user") or {}).get("home_city", ""),
        "apps": apps, "app_by_id": app_by_id, "pages": hl.get("pages") or [], "dock": hl.get("dock") or [],
        "desktop_icons": hl.get("desktop_icons") or [], "contacts": st.get("contacts", []), "contact_name": contact_name,
        "calls": calls, "threads": threads, "emails": st.get("email_inbox", []), "files": st.get("files", []),
        "file_by_id": {f["file_id"]: f for f in st.get("files", [])}, "folders": folders, "events": st.get("calendar", []),
        "windows": st.get("windows", []), "settings": st.get("settings", {}), "library": library, "now_playing": now_playing,
        "devices": st.get("smart_home", []), "alarms": st.get("alarms", []), "timers": st.get("timers", []),
        "reminders": st.get("reminders", []), "lists": st.get("lists", []), "meds": st.get("medications", []),
        "places": st.get("saved_places", []), "call": call, "notifications": st.get("notifications", []), "badges": badges,
        "view": scr.get("view") or ("home" if st["device_type"] == "phone" else "desktop"), "screen_app": scr.get("app"),
        "focus": focus, "focus_kind": focus_kind, "focus_folder": focus_folder,
    }


# screen.focus keywords the data pipeline uses (hbf/voicecmd/scenarios.py) -> phone template
FOCUS_SCREEN = {"control_center": "control", "app_switcher": "switcher", "now_playing": "now_playing", "library": "media",
                "compose": "compose", "recents": "recents", "favorites": "favorites", "contacts": "contacts_tabs",
                "keypad": "keypad", "alarms": "alarms", "timers": "timers", "display": "display", "incoming_call": "call", "active_call": "call", "saved_places": "maps",
                "medications": "meds", "lists": "reminders"}


def choose_screen(vm: dict, rng) -> tuple[str, dict]:
    """state.screen -> (template name, opts). Variant choice by the per-image rng."""
    focus = vm["focus"] if isinstance(vm["focus"], str) else None
    if vm["device"] == "desktop":
        if vm["view"] == "home" or focus in ("start_menu", "launchpad"):
            return "start", {}
        if focus == "control_center":
            return "desktop", {"panel": "control"}
        # a plain desktop with no window in front: the Start menu / Launchpad shows the installed apps 30 % of the time
        # (Launchpad covers the desktop icons, so on macOS only when there are none)
        if vm["view"] == "desktop" and not focus and not any(not w.get("minimized") for w in vm["windows"]) and \
                (vm["os"] == "windows" or not vm["desktop_icons"]) and rng.random() < 0.3:
            return "start", {}
        return "desktop", {}
    if vm["call"]:
        return "call", {}
    view = vm["view"]
    if view == "lock":
        return "lock", {}
    a = vm["app_by_id"].get(vm["screen_app"]) or {}
    key = a.get("logo_key", "")
    opts = {"app_key": key, "app_id": a.get("app_id")}
    if view in ("switcher", "app_switcher") or focus == "app_switcher":
        return "switcher", {}
    if focus == "control_center":
        return "control", opts
    if view == "home" or not vm["screen_app"]:
        # the app library / drawer only when every installed app fits on one screen of it (iOS list ~12, Android grid ~24)
        fits = len(vm["apps"]) <= (12 if vm["os"] == "ios" else 24)
        return ("app_library" if fits and rng.random() < 0.25 and len(vm["apps"]) > 10 else "home"), {}
    if focus in FOCUS_SCREEN and FOCUS_SCREEN[focus] in PHONE_BUILDERS:
        scr = FOCUS_SCREEN[focus]
        if scr == "call" and not vm["call"]:
            scr = "recents"
        if scr == "media" and key not in PHONE_SCREENS:
            scr = "media"
        return scr, opts
    cands = PHONE_SCREENS.get(key)
    if not cands:
        return "generic_app", opts
    scr = rng.choice(cands)
    if scr == "threads" and vm["focus_kind"] == "thread":
        scr = "conversation"
    if scr == "media" and vm["now_playing"] and vm["now_playing"].get("app_id") == a.get("app_id") and rng.random() < 0.3:
        scr = "now_playing"
    if scr == "inbox" and key in ("ms_outlook",) and vm["focus_kind"] == "event":
        scr = "calendar"
    return scr, opts


# ----------------------------------------------------------------------------------------------- target check
ENTITY_TOOLS = {
    "call_contact": ("name", "contacts"), "send_message": ("name", "contacts"), "compose_email": ("to", "contacts"),
    "open_app": ("app", "apps"), "close_app": ("app", "apps"), "switch_window": ("window", "windows"),
    "join_meeting": ("name", "events"), "cancel_event": ("title", "events"), "reschedule_event": ("title", "events"),
    "play_media": ("title", "media"), "smart_home": ("device", "devices"), "open_file": ("name", "files"),
    "navigate_to": ("place", "places"), "medication_reminder": ("drug", "meds"), "refill_prescription": ("drug", "meds"),
    "add_to_list": ("list", "lists"), "cancel_alarm": ("time", "alarms"),
}


def target_check(state: dict, reference, shown: dict) -> dict:
    """For each reference call with an entity argument: the entity's display string, whether it is on screen, and
    how many entities of that kind are on screen (the picture-only chance level is 1 / n)."""
    sys.path.insert(0, str(REPO))
    from hbf.voicecmd import state as S
    out = []
    calls = reference if isinstance(reference, list) else (reference or {}).get("calls", []) if isinstance(reference, dict) else []
    for c in calls:
        name = c.get("name") or c.get("tool")
        args = c.get("arguments") or c.get("args") or {}
        if name not in ENTITY_TOOLS:
            out.append({"tool": name, "entity": None})
            continue
        arg, kind = ENTITY_TOOLS[name]
        v = args.get(arg)
        disp = None
        try:
            if kind == "contacts":
                r = S.resolve_thread(state, v) if name == "send_message" else S.resolve_contact(state, v)
                disp = (r[1].get("name") or r[1].get("thread_id")) if r and r[0] in ("contact", "thread") else None
                if r and r[0] == "thread":
                    disp = r[1].get("name")
            elif kind == "apps":
                a = S.resolve_app(state, v)
                disp = a and a["name"]
            elif kind == "windows":
                w = S.resolve_window(state, v)
                disp = w and w["title"]
            elif kind == "events":
                e = S.resolve_event(state, v, args.get("time"))
                disp = e and e["title"]
            elif kind == "media":
                r = S.resolve_media(state, v, args.get("app"))
                disp = r and r[1]["title"]
            elif kind == "devices":
                d = S.resolve_device(state, v)
                disp = d and d["name"]
            elif kind == "files":
                f = S.resolve_file(state, v)
                disp = f and f["name"]
            elif kind == "places":
                r = S.resolve_place(state, v)
                disp = r[1]["name"] if r and r[0] == "saved" else None
            elif kind == "meds":
                m = S.resolve_drug(state, v)
                disp = m and m["drug"]
            elif kind == "lists":
                l_ = S.resolve_list(state, v)
                disp = l_ and l_["name"]
            elif kind == "alarms":
                p = S.parse_time(v, S.now_of(state))
                disp = p and p.get("time")
        except Exception as e:  # noqa: BLE001 - a resolver failure is reported, never fatal
            disp = None
        vis = shown.get(kind, [])
        out.append({"tool": name, "kind": kind, "entity": disp, "visible": bool(disp) and disp in vis,
                    "n_candidates": len(set(vis))})
    scr = state.get("screen") or {}
    on_screen = next((a["name"] for a in state.get("apps", []) if a["app_id"] == scr.get("app")), None)
    for x in out:
        if x.get("kind") == "apps" and x.get("entity") and x["entity"] == on_screen:
            x["visible"], x["on_screen_app"] = True, True
    ent = [x for x in out if x.get("entity") is not None]
    # one screenshot per item shows the screen of the FIRST call; later calls of a two-step request act on other screens
    first = out[:1] if out and out[0].get("entity") is not None else []
    return {"calls": out, "all_visible": all(x.get("visible", True) for x in first),
            "later_calls_visible": all(x.get("visible", True) for x in ent if x not in first),
            "unresolved": [x["tool"] for x in out if x.get("kind") and x.get("entity") is None]}


# ----------------------------------------------------------------------------------------------- render
VISIBLE_JS = """(shown) => {
  const norm = t => t.replace(/\\s+/g, ' ').trim();
  const W = innerWidth, H = innerHeight;
  const els = [...document.body.querySelectorAll('*')];
  const vis = el => { const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || r.top < -1 || r.left < -1 || r.bottom > H + 1 || r.right > W + 1) return false;
    const x = Math.min(W - 1, Math.max(0, r.left + Math.min(r.width / 2, 12))), y = Math.min(H - 1, Math.max(0, r.top + r.height / 2));
    const hit = document.elementFromPoint(x, y); return !!hit && (hit === el || el.contains(hit) || hit.contains(el)); };
  const out = {};
  for (const [k, names] of Object.entries(shown)) {
    if (k === 'settings' || k === 'alarms') { out[k] = names; continue; }
    out[k] = names.filter(n => { const t = norm(String(n)); if (!t) return false;
      return els.some(el => (norm(el.textContent) === t || el.getAttribute('alt') === t) && vis(el)); });
  }
  return out; }"""


def build(st: dict, seed: int, k: int):
    sid = st["state_id"]
    s = stable_int("voicecmd", sid, seed, k)
    theme = st.get("theme")
    look = make_look(st["os_style"], s, dark=(theme == "dark") if theme in ("light", "dark") else None)
    vm = view_model(st)
    scr, opts = choose_screen(vm, look.rng)
    builder = DESK_BUILDERS.get(scr) or PHONE_BUILDERS[scr]
    html, shown = builder(vm, look, opts)
    fallbacks = sorted({a["name"] for a in vm["apps"] if is_fallback(a.get("logo_key"), a["name"], vm["os"])})
    from hbf.render.voicecmd_ui import OS_LOGO_OVERRIDE
    overrides = sorted({f'{a["logo_key"]}->{OS_LOGO_OVERRIDE[(vm["os"], a["logo_key"])]}' for a in vm["apps"]
                        if (vm["os"], a.get("logo_key")) in OS_LOGO_OVERRIDE})
    info = {"screen": scr, "screen_opts": {k_: v for k_, v in opts.items() if k_ != "app_id"}, "os": look.os,
            "theme": "dark" if look.dark else "light", "font": look.font, "size": [look.width, look.height], "scale": look.scale,
            "logo_fallbacks": fallbacks, "logo_platform_overrides": overrides}
    return html, shown, info, look


def render_all(states: list[dict], out: Path, seed: int, per_state: int, refs: dict | None = None, log=print) -> list[dict]:
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_html"
    tmp.mkdir(exist_ok=True)
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--allow-file-access-from-files"])
        pages = {}
        for st in states:
            for k in range(per_state):
                t0 = time.time()
                html, shown, info, look = build(st, seed, k)
                key = (look.width, look.height, look.scale)
                if key not in pages:
                    pages[key] = browser.new_page(viewport={"width": look.width, "height": look.height}, device_scale_factor=look.scale)
                pg = pages[key]
                stem = st["state_id"] + (f"_{k}" if per_state > 1 else "")
                hp = tmp / f"{stem}.html"
                hp.write_text(html, encoding="utf-8")
                pg.goto(hp.as_uri(), wait_until="load")
                pg.evaluate("document.fonts.ready.then(() => true)")
                # keep only entities really visible: an element whose text is the entity, inside the viewport and not
                # covered (elementFromPoint at its centre is the element or inside it), e.g. rows behind a tab bar drop out
                shown = pg.evaluate(VISIBLE_JS, shown)
                truncated = pg.evaluate("""() => [...document.querySelectorAll('*')].filter(e => e.children.length === 0
                    && getComputedStyle(e).textOverflow === 'ellipsis' && e.scrollWidth > e.clientWidth + 1).map(e => e.textContent.trim())""")
                png = out / f"{stem}.png"
                for attempt in range(4):           # Chromium occasionally fails a capture ("Unable to capture screenshot")
                    try:
                        pg.screenshot(path=str(png), full_page=False)
                        break
                    except Exception:  # noqa: BLE001
                        if attempt == 3:
                            raise
                        time.sleep(0.5)
                        pg.goto(hp.as_uri(), wait_until="load")
                hp.unlink()
                dtm = time.time() - t0
                row = {"state_id": st["state_id"], "k": k, "image_path": str(png.resolve()), "seed": seed, **info,
                       "shown": {kk: v for kk, v in shown.items()}, "truncated": truncated, "seconds": round(dtm, 3)}
                if refs is not None and st["state_id"] in refs:
                    tc = target_check(st, refs[st["state_id"]], shown)
                    for c in tc["calls"]:          # an entity drawn with an ellipsis is not readable: count it as not visible
                        # (an app label cut by the launcher, as iOS does, still has its real logo next to it)
                        logo_ok = c.get("kind") == "apps" and any(not is_fallback(a.get("logo_key"), a["name"], st["os_style"]) for a in st["apps"] if a["name"] == c["entity"])
                        if c.get("visible") and c["entity"] in truncated and not logo_ok:
                            c["visible"], c["truncated"] = False, True
                    c0 = tc["calls"][:1]
                    tc["all_visible"] = all(x.get("visible", True) for x in c0 if x.get("entity") is not None)
                    row["target_check"] = tc
                rows.append(row)
                log(f"{stem}: {info['screen']} ({info['os']}, {info['theme']}) {dtm:.2f}s"
                    + ("" if "target_check" not in row else f" visible={row['target_check']['all_visible']}"))
        browser.close()
    try:
        tmp.rmdir()
    except OSError:
        pass
    with open(out / "renders.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ----------------------------------------------------------------------------------------------- manifests
def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def state_of(rec: dict) -> dict | None:
    m = rec.get("meta") or {}
    if "device_state" in m:
        return m["device_state"]
    for k in ("state_path", "device_state_path"):     # voicecmd-data manifests: meta.state_path (+ state_sha256)
        if m.get(k):
            return json.load(open(m[k]))
    if "schema_version" in rec and "screen" in rec:
        return rec
    return None


def write_images_manifest(records: list[dict], rows: list[dict], path: Path, version_note: str, rerender: dict | None = None):
    sys.path.insert(0, str(REPO))
    by_state = {}
    for r in rows:
        by_state.setdefault(r["state_id"], []).append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with open(path, "w") as f:
        for rec in records:
            st = state_of(rec)
            if not st:
                continue
            key = (rec["item_id"], rec["condition"], rec.get("severity"), rec.get("vc_model"))
            if key in seen:
                continue
            seen.add(key)
            rr = by_state.get(st["state_id"], [])
            if not rr:
                continue
            r0 = rr[0]
            meta = dict(rec.get("meta") or {})
            meta.pop("device_state", None)
            meta["image_origin"] = f"voicecmd_render (images {version_note}): HTML/CSS template '{r0['screen']}' + headless Chromium, real app logos (logos/sources.csv)"
            meta["screen"] = {k: r0[k] for k in ("screen", "os", "theme", "size", "seed")}
            meta["screen"]["extra_images"] = [r["image_path"] for r in rr[1:]]
            if "target_check" in r0:
                meta["screen"]["target_check"] = r0["target_check"]
            if r0.get("logo_platform_overrides"):
                meta["screen"]["logo_platform_overrides"] = r0["logo_platform_overrides"]
            if rerender:
                meta["image_version"] = version_note
                meta["image_rerender"] = rerender["listed"] if rec["item_id"] in rerender["ids"] else rerender["other"]
                if rerender.get("previous") and rec["item_id"] in rerender["previous"]:
                    meta["image_path_previous"] = rerender["previous"][rec["item_id"]]
            out = {k: rec.get(k) for k in ("item_id", "source", "condition", "severity", "vc_model", "audio_path", "text", "reference", "split")}
            out["image_path"] = r0["image_path"]
            out["meta"] = meta
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--states", help="JSONL of device states (voicecmd-state-1)")
    g.add_argument("--manifest", help="item manifest whose records carry meta.device_state(_path)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-state", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--images-manifest", help="write a schema-compliant images manifest here (with --manifest)")
    ap.add_argument("--split")
    ap.add_argument("--version", default="v1", help="images version written into meta (v2, ...)")
    ap.add_argument("--rerender-list", help="ids re-rendered because their state changed (one per line)")
    ap.add_argument("--rerender-note", default="state updated by voicecmd-data", help="meta.image_rerender for listed ids")
    ap.add_argument("--other-note", default="re-rendered with the current renderer", help="meta.image_rerender for the rest")
    ap.add_argument("--previous-manifest", help="previous images manifest: its image_path goes to meta.image_path_previous")
    args = ap.parse_args(argv)
    refs = None
    records = []
    if args.states:
        states = read_jsonl(args.states)
        refs = {}
        for s in states:          # optional sidecar: a state line may carry its reference under "_reference" (examples)
            if "_reference" in s:
                refs[s["state_id"]] = s.pop("_reference")
            for k in [k for k in s if k.startswith("_")]:
                s.pop(k)
    else:
        records = read_jsonl(args.manifest)
        if args.split:
            records = [r for r in records if r.get("split") == args.split]
        states, refs, seen = [], {}, set()
        for r in records:
            st = state_of(r)
            if st and st["state_id"] not in seen:
                seen.add(st["state_id"])
                states.append(st)
                refs[st["state_id"]] = r.get("reference")
    if args.limit:
        states = states[: args.limit]
    out = Path(args.out)
    t0 = time.time()
    rows = render_all(states, out, args.seed, args.per_state, refs)
    tot = time.time() - t0
    print(f"{len(rows)} images in {tot:.1f}s ({tot / max(1, len(rows)):.2f} s/image) -> {out}")
    bad = [r["state_id"] for r in rows if "target_check" in r and not r["target_check"]["all_visible"]]
    if bad:
        print(f"WARNING target not visible on {len(bad)} images: {bad[:20]}")
    if args.images_manifest:
        rer = None
        if args.version != "v1" or args.rerender_list:
            ids = {l.strip() for l in open(args.rerender_list)} if args.rerender_list else set()
            prev = {json.loads(l)["item_id"]: json.loads(l)["image_path"] for l in open(args.previous_manifest)} if args.previous_manifest else {}
            rer = {"ids": ids, "listed": args.rerender_note, "other": args.other_note, "previous": prev}
        write_images_manifest(records, rows, Path(args.images_manifest), args.version, rer)
        print(f"images manifest -> {args.images_manifest}")


if __name__ == "__main__":
    main()
