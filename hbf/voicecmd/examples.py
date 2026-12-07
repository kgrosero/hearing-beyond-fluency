"""The two worked examples of the VoiceCmd state schema (hbf/voicecmd/state.py) (a phone and a desktop state), also used by the tests.

    python -m hbf.voicecmd.state --examples      # prints {"phone": ..., "desktop": ...}
"""
from __future__ import annotations

from hbf.voicecmd import catalog as C
from hbf.voicecmd.state import SCHEMA_VERSION


def _apps(keys):
    return [C.app_record(k, f"app{i + 1:02d}") for i, k in enumerate(keys)]


_PHONE_APPS = ["ios_phone", "ios_messages", "ios_mail", "ios_safari", "ios_camera", "ios_photos", "ios_clock",
               "ios_calendar", "ios_settings", "ios_maps", "ios_weather", "ios_music", "spotify", "ios_podcasts",
               "audible", "youtube", "netflix", "max", "whatsapp", "ios_facetime", "ios_home", "medisafe",
               "ios_reminders", "ios_notes", "uber", "lyft", "ios_contacts", "ios_health"]
_pa = {a["logo_key"]: a["app_id"] for a in _apps(_PHONE_APPS)}

PHONE = {
    "schema_version": SCHEMA_VERSION,
    "state_id": "example-phone",
    "device_type": "phone",
    "os_style": "ios",
    "now": "2026-03-14T09:41",
    "theme": "light",
    "wallpaper": "ios_gradient_blue",
    "user": {"name": "Dana Whitfield", "home_city": "Columbus"},
    "screen": {"view": "app", "app": _pa["ios_contacts"], "focus": None},
    "apps": _apps(_PHONE_APPS),
    "home_layout": {
        "pages": [[_pa[k] for k in _PHONE_APPS[3:23]], [_pa[k] for k in _PHONE_APPS[23:]]],
        "dock": [_pa[k] for k in _PHONE_APPS[:3]] + [_pa["ios_music"]],
    },
    "contacts": [
        {"contact_id": "c1", "name": "Talia Brandt", "label": "mobile", "phone": "614-555-0142", "email": "talia.brandt@mail.com", "favorite": True, "aliases": [], "recent": True},
        {"contact_id": "c2", "name": "Tahlia Brand", "label": "work", "phone": "614-555-0199", "email": "tbrand@buckeyedental.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c3", "name": "Tal Brooks", "label": "mobile", "phone": "380-555-0117", "email": "", "favorite": False, "aliases": [], "recent": True},
        {"contact_id": "c4", "name": "Wren Farley", "label": "home", "phone": "614-555-0163", "email": "wren.farley@mail.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c5", "name": "Wren Fairchild", "label": "mobile", "phone": "614-555-0178", "email": "", "favorite": False, "aliases": [], "recent": True},
        {"contact_id": "c6", "name": "Osvaldo Pereira", "label": "mobile", "phone": "740-555-0105", "email": "opereira@mail.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c7", "name": "Carol Whitfield", "label": "mobile", "phone": "614-555-0110", "email": "carol.w@mail.com", "favorite": True, "aliases": ["Mom"], "recent": True},
        {"contact_id": "c8", "name": "Glen Mercer", "label": "work", "phone": "614-555-0131", "email": "gmercer@ohiofreight.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c9", "name": "Dana Parker", "label": "mobile", "phone": "614-555-0185", "email": "", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c10", "name": "Ken Ishikawa", "label": "mobile", "phone": "614-555-0122", "email": "", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c11", "name": "Ken Ishii", "label": "mobile", "phone": "614-555-0151", "email": "", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c12", "name": "Dr. Patel's Office", "label": "work", "phone": "614-555-0190", "email": "", "favorite": False, "aliases": ["the doctor"], "recent": False},
    ],
    "recent_calls": [
        {"call_id": "k1", "contact_id": "c7", "number": "6145550110", "direction": "incoming", "time": "2026-03-14 08:52", "video": False},
        {"call_id": "k2", "contact_id": "c3", "number": "3805550117", "direction": "missed", "time": "2026-03-13 19:05", "video": False},
        {"call_id": "k3", "contact_id": None, "number": "2172441176", "direction": "outgoing", "time": "2026-03-13 12:30", "video": True},
        {"call_id": "k4", "contact_id": "c1", "number": "6145550142", "direction": "outgoing", "time": "2026-03-12 17:44", "video": False},
    ],
    "message_threads": [
        {"thread_id": "t1", "name": None, "participants": ["c5"], "messages": [
            {"from": "c5", "text": "Are we still on for lunch?", "time": "2026-03-14 09:30", "read": False}]},
        {"thread_id": "t2", "name": "The Lindqvist Family", "participants": ["c7", "c4"], "messages": [
            {"from": "c4", "text": "Photos from Sunday are up!", "time": "2026-03-13 21:02", "read": True},
            {"from": "me", "text": "Love them", "time": "2026-03-13 21:10", "read": True}]},
        {"thread_id": "t3", "name": None, "participants": ["c1"], "messages": [
            {"from": "me", "text": "Running 10 minutes late", "time": "2026-03-12 17:40", "read": True}]},
    ],
    "email_inbox": [
        {"email_id": "m1", "from_name": "CVS Pharmacy", "from_email": "noreply@cvs.com", "subject": "Your prescription is ready", "snippet": "Your order is ready for pickup at...", "time": "2026-03-14 07:15", "read": False},
        {"email_id": "m2", "from_name": "Glen Mercer", "from_email": "gmercer@ohiofreight.com", "subject": "Shift swap", "snippet": "Could you take my Tuesday shift?", "time": "2026-03-13 16:20", "read": True},
    ],
    "sent": [],
    "folders": ["Desktop", "Documents", "Downloads", "Pictures"],
    "files": [
        {"file_id": "f1", "name": "Lease agreement.pdf", "folder": "Downloads", "kind": "pdf", "modified": "2026-03-10T11:02", "size_kb": 840},
        {"file_id": "f2", "name": "Lease addendum.pdf", "folder": "Downloads", "kind": "pdf", "modified": "2026-03-11T09:15", "size_kb": 210},
    ],
    "calendar": [
        {"event_id": "e1", "title": "Physical therapy", "start": "2026-03-14 11:00", "end": "2026-03-14 12:00", "location": "Riverside PT", "attendees": [], "online": False},
        {"event_id": "e2", "title": "Meeting with Anika Shore", "start": "2026-03-16 10:00", "end": "2026-03-16 10:30", "location": "", "attendees": ["Anika Shore"], "online": True, "online_app": "Zoom"},
        {"event_id": "e3", "title": "Meeting with Anita Shaw", "start": "2026-03-16 15:00", "end": "2026-03-16 16:00", "location": "Library", "attendees": ["Anita Shaw"], "online": False},
        {"event_id": "e4", "title": "Dinner with Mom", "start": "2026-03-17 18:30", "end": "2026-03-17 20:00", "location": "Lucia's", "attendees": ["Carol Whitfield"], "online": False},
    ],
    "windows": [
        {"window_id": "w1", "app_id": _pa["spotify"], "title": "Spotify", "focused": False, "minimized": True, "content": ""},
        {"window_id": "w2", "app_id": _pa["ios_contacts"], "title": "Contacts", "focused": True, "minimized": False, "content": ""},
    ],
    "settings": {"wifi": True, "bluetooth": True, "flashlight": False, "do_not_disturb": False, "airplane_mode": False,
                 "dark_mode": False, "location": True, "hotspot": False, "night_shift": False, "auto_rotate": True,
                 "captions": False, "large_text": False, "brightness": 6, "volume": 5},
    "media": {
        "library": {
            _pa["spotify"]: [
                {"media_id": "s1", "title": "Lanterns on the River", "artist": "The Copper Owls", "kind": "song"},
                {"media_id": "s2", "title": "Lanterns", "artist": "Mira Lowe", "kind": "song"},
                {"media_id": "s3", "title": "River of Glass", "artist": "The Copper Owls", "kind": "song"},
                {"media_id": "s4", "title": "Morning Run Mix", "artist": "", "kind": "playlist"},
            ],
            _pa["ios_podcasts"]: [
                {"media_id": "p1", "title": "The Ghosts of Bluebird Canyon", "show": "The Curious Kitchen", "kind": "podcast_episode", "released": "2026-03-13"},
                {"media_id": "p2", "title": "Leaving Home", "show": "The Curious Kitchen", "kind": "podcast_episode", "released": "2026-03-06"},
                {"media_id": "p3", "title": "Why We Panic", "show": "Slow Science", "kind": "podcast_episode", "released": "2026-03-12"},
            ],
            _pa["audible"]: [
                {"media_id": "b1", "title": "The Lighthouse Keeper's Daughter", "artist": "Ada Penrose", "kind": "audiobook"},
                {"media_id": "b2", "title": "The Hidden Orchard", "artist": "Leo Marsh", "kind": "audiobook"},
            ],
        },
        "now_playing": {"app_id": _pa["spotify"], "media_id": "s2", "state": "paused", "position_s": 71,
                        "device_id": None, "liked": None, "favorite": False},
    },
    "smart_home": [
        {"device_id": "d1", "name": "Living Room Lights", "room": "living room", "type": "light", "state": {"on": True, "level": 80}, "aliases": []},
        {"device_id": "d2", "name": "Den Lights", "room": "den", "type": "light", "state": {"on": False, "level": 0}, "aliases": []},
        {"device_id": "d3", "name": "Kitchen Light", "room": "kitchen", "type": "light", "state": {"on": True, "level": 100}, "aliases": []},
        {"device_id": "d4", "name": "Thermostat", "room": "hallway", "type": "thermostat", "state": {"mode": "heat", "setpoint": 68, "current": 66, "last_mode": "heat"}, "aliases": []},
        {"device_id": "d5", "name": "Front Door", "room": "entry", "type": "lock", "state": {"locked": False}, "aliases": ["front door lock"]},
        {"device_id": "d6", "name": "Den Speakers", "room": "den", "type": "speaker", "state": {"on": False, "volume": 4}, "aliases": []},
        {"device_id": "d7", "name": "Living Room TV", "room": "living room", "type": "tv", "state": {"on": False, "channel": "", "volume": 12}, "aliases": []},
    ],
    "alarms": [
        {"alarm_id": "a1", "time": "06:45", "day": None, "repeat": ["mon", "tue", "wed", "thu", "fri"], "label": "Work", "enabled": True},
        {"alarm_id": "a2", "time": "21:00", "day": None, "repeat": [], "label": "Pills", "enabled": True},
    ],
    "timers": [],
    "reminders": [{"reminder_id": "r1", "text": "Call the pharmacy", "time": "2026-03-14 13:00"}],
    "lists": [
        {"list_id": "l1", "name": "Shopping", "aliases": ["grocery"], "items": ["milk", "eggs"]},
        {"list_id": "l2", "name": "Gift ideas", "aliases": ["gift"], "items": []},
    ],
    "medications": [
        {"med_id": "x1", "drug": "Hydroxyzine", "dose": "1 mg", "times": ["06:00"], "refills_left": 2, "reminders": []},
        {"med_id": "x2", "drug": "Hydralazine", "dose": "600 mg", "times": [], "refills_left": 0, "reminders": []},
        {"med_id": "x3", "drug": "Vitamin D", "dose": "1000 mg", "times": [], "refills_left": 5, "reminders": []},
    ],
    "saved_places": [
        {"place_id": "pl1", "name": "Home", "address": "48 Maple Ave, Columbus, OH", "aliases": []},
        {"place_id": "pl2", "name": "Mom's house", "address": "1220 Oak St, Dublin, OH", "aliases": ["mom's"]},
    ],
    "call_state": {"status": "idle", "contact_id": None, "number": None, "video": False},
    "notifications": [
        {"notif_id": "n1", "app_id": _pa["ios_messages"], "title": "Wren Fairchild", "text": "Are we still on for lunch?", "time": "2026-03-14 09:30"},
    ],
    "activity": [],
}

_DESK_APPS = ["windows_explorer", "edge", "chrome", "windows_settings", "windows_store", "windows_mail",
              "windows_photos", "windows_clock", "windows_notepad", "windows_wordpad", "ms_word", "ms_excel",
              "ms_powerpoint", "ms_outlook", "ms_teams", "zoom", "acrobat", "spotify", "vlc", "windows_snipping",
              "windows_paint", "slack", "onedrive", "windows_camera"]
_da = {a["logo_key"]: a["app_id"] for a in _apps(_DESK_APPS)}

DESKTOP = {
    "schema_version": SCHEMA_VERSION,
    "state_id": "example-desktop",
    "device_type": "desktop",
    "os_style": "windows",
    "now": "2026-03-17T14:20",
    "theme": "dark",
    "wallpaper": "windows_bloom_dark",
    "user": {"name": "Marcus Lee", "home_city": "Pittsburgh"},
    "screen": {"view": "desktop", "app": None, "focus": "w2"},
    "apps": _apps(_DESK_APPS),
    "home_layout": {"dock": [_da[k] for k in ["windows_explorer", "edge", "ms_word", "ms_excel", "ms_outlook",
                                              "ms_teams", "spotify", "windows_settings"]],
                    "desktop_icons": ["f1", "f2", "f3", "f4", "f5"]},
    "contacts": [
        {"contact_id": "c1", "name": "Noor Haddad", "label": "work", "phone": "", "email": "noor.haddad@northpeak.com", "favorite": True, "aliases": [], "recent": True},
        {"contact_id": "c2", "name": "Noor Hadid", "label": "work", "phone": "", "email": "nhadid@steelcityarts.org", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c3", "name": "Priya Raman", "label": "work", "phone": "", "email": "priya.raman@northpeak.com", "favorite": False, "aliases": [], "recent": True},
        {"contact_id": "c4", "name": "Tom Okafor", "label": "home", "phone": "412-555-0144", "email": "tom.okafor@mail.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c5", "name": "Tomas Okoro", "label": "work", "phone": "", "email": "tokoro@northpeak.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c6", "name": "Grace Lin", "label": "home", "phone": "412-555-0181", "email": "grace.lin@mail.com", "favorite": True, "aliases": [], "recent": False},
        {"contact_id": "c7", "name": "Greg Lind", "label": "work", "phone": "", "email": "glind@northpeak.com", "favorite": False, "aliases": [], "recent": False},
        {"contact_id": "c8", "name": "Facilities Desk", "label": "work", "phone": "", "email": "facilities@northpeak.com", "favorite": False, "aliases": [], "recent": False},
    ],
    "recent_calls": [],
    "message_threads": [],
    "email_inbox": [
        {"email_id": "m1", "from_name": "Priya Raman", "from_email": "priya.raman@northpeak.com", "subject": "Q1 budget numbers", "snippet": "Attached are the updated numbers for...", "time": "2026-03-17 13:58", "read": False},
        {"email_id": "m2", "from_name": "Noor Haddad", "from_email": "noor.haddad@northpeak.com", "subject": "Thursday offsite", "snippet": "Can you book the room for...", "time": "2026-03-17 11:12", "read": True},
        {"email_id": "m3", "from_name": "Greg Lind", "from_email": "glind@northpeak.com", "subject": "Re: invoice 2291", "snippet": "Thanks, received.", "time": "2026-03-16 17:40", "read": True},
    ],
    "sent": [],
    "folders": ["Desktop", "Documents", "Documents/Taxes", "Downloads", "Pictures"],
    "files": [
        {"file_id": "f1", "name": "Budget 2026.xlsx", "folder": "Desktop", "kind": "xlsx", "modified": "2026-03-17T13:40", "size_kb": 88},
        {"file_id": "f2", "name": "Budget draft.docx", "folder": "Desktop", "kind": "docx", "modified": "2026-03-16T10:05", "size_kb": 41},
        {"file_id": "f3", "name": "Q1 report.pdf", "folder": "Desktop", "kind": "pdf", "modified": "2026-03-15T09:30", "size_kb": 1320},
        {"file_id": "f4", "name": "Q1 report notes.txt", "folder": "Desktop", "kind": "txt", "modified": "2026-03-15T09:45", "size_kb": 3},
        {"file_id": "f5", "name": "Offsite agenda.docx", "folder": "Desktop", "kind": "docx", "modified": "2026-03-17T11:30", "size_kb": 22},
        {"file_id": "f6", "name": "Q4 report.pdf", "folder": "Documents", "kind": "pdf", "modified": "2026-01-10T16:00", "size_kb": 1210},
        {"file_id": "f7", "name": "W-2 2025.pdf", "folder": "Documents/Taxes", "kind": "pdf", "modified": "2026-02-02T08:12", "size_kb": 95},
        {"file_id": "f8", "name": "Invoice 2291.pdf", "folder": "Downloads", "kind": "pdf", "modified": "2026-03-16T17:20", "size_kb": 64},
        {"file_id": "f9", "name": "Invoice 2219.pdf", "folder": "Downloads", "kind": "pdf", "modified": "2026-03-02T10:00", "size_kb": 61},
    ],
    "calendar": [
        {"event_id": "e1", "title": "Budget review", "start": "2026-03-17 15:00", "end": "2026-03-17 16:00", "location": "", "attendees": ["Priya Raman", "Noor Haddad"], "online": True, "online_app": "Microsoft Teams"},
        {"event_id": "e2", "title": "1:1 with Tom", "start": "2026-03-18 10:00", "end": "2026-03-18 10:30", "location": "", "attendees": ["Tom Okafor"], "online": True, "online_app": "Zoom"},
        {"event_id": "e3", "title": "Offsite planning", "start": "2026-03-19 09:00", "end": "2026-03-19 12:00", "location": "Room 4B", "attendees": ["Noor Haddad"], "online": False},
    ],
    "windows": [
        {"window_id": "w1", "app_id": _da["ms_excel"], "title": "Budget 2026.xlsx - Excel", "focused": False, "minimized": False, "content": "", "file_id": "f1"},
        {"window_id": "w2", "app_id": _da["ms_word"], "title": "Budget draft.docx - Word", "focused": True, "minimized": False, "content": "Draft for Q2 planning.", "file_id": "f2"},
        {"window_id": "w3", "app_id": _da["edge"], "title": "Pittsburgh weather - Microsoft Edge", "focused": False, "minimized": True, "content": ""},
        {"window_id": "w4", "app_id": _da["spotify"], "title": "Spotify", "focused": False, "minimized": True, "content": ""},
    ],
    "settings": {"wifi": True, "bluetooth": False, "flashlight": False, "do_not_disturb": False, "airplane_mode": False,
                 "dark_mode": True, "location": True, "hotspot": False, "night_shift": False, "auto_rotate": False,
                 "captions": False, "large_text": False, "brightness": 7, "volume": 3},
    "media": {"library": {_da["spotify"]: [
        {"media_id": "s1", "title": "Focus Flow", "artist": "", "kind": "playlist"},
        {"media_id": "s2", "title": "Deep Focus", "artist": "", "kind": "playlist"},
        {"media_id": "s3", "title": "Clair de Lune", "artist": "Claude Debussy", "kind": "song"}]},
        "now_playing": None},
    "smart_home": [],
    "alarms": [],
    "timers": [],
    "reminders": [],
    "lists": [{"list_id": "l1", "name": "To-do", "aliases": ["todo", "to do"], "items": ["Send invoice 2291"]}],
    "medications": [],
    "saved_places": [],
    "call_state": {"status": "idle", "contact_id": None, "number": None, "video": False},
    "notifications": [
        {"notif_id": "n1", "app_id": _da["ms_outlook"], "title": "Priya Raman", "text": "Q1 budget numbers", "time": "2026-03-17 13:58"},
    ],
    "activity": [],
}

EXAMPLES = {"phone": PHONE, "desktop": DESKTOP}
