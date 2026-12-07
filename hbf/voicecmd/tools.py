"""VoiceCmd tool schema: 31 tools for voice control of a phone or a desktop computer.

One schema for both device types and both parts (SAP-Cmd and the synthetic scenarios). Every episode exposes all tools,
so choosing the tool is part of the task. Format: (name, group, description, [(arg, json_type, description, required,
default, match)]), where `match` tells the grader how to compare the argument (hbf/voicecmd/grader.py):

    entity    resolved against the device state (contact, app, file, event, device, ...): equal iff the same object
    enum      one of a fixed vocabulary, case/spacing-insensitive (synonyms in state.ENUM_SYNONYMS)
    time      clock time / date-time, parsed relative to state.now ("7:50 AM" == "07:50" == "7.50am")
    duration  seconds ("30 minutes" == "30 min" == 1800)
    level     0-10 or up / down / max / min / mute (volume, brightness)
    number    numeric (seconds)
    value     numeric when both parse as numbers (temperature, light level), else enum-like (mode, channel)
    text      free text, fuzzy (token F1 >= 0.8 after normalisation)
    name      short title chosen by the user (document title, alarm label): exact after normalisation
    items     list of free-text items, compared as a set (each fuzzy)
    bool      true / false

    from hbf.voicecmd import tools
    tools.openai_tools()      # chat-completions schemas, all 31
    tools.TOOL_NAMES, tools.ARG_MATCH["call_contact"]["name"] == "entity"
"""
from __future__ import annotations

GROUPS = ["apps_windows", "people", "time", "media", "settings_home", "files_documents", "places_health", "lists",
          "search"]

MEDIA_ACTIONS = ["pause", "resume", "stop", "next", "previous", "like", "dislike", "add_to_favorites",
                 "skip_forward", "skip_backward", "next_chapter", "restart"]
CALL_ACTIONS = ["answer", "decline", "hang_up", "redial"]
SETTINGS = ["wifi", "bluetooth", "flashlight", "do_not_disturb", "airplane_mode", "dark_mode", "location",
            "hotspot", "night_shift", "auto_rotate", "captions", "large_text"]
HOME_ACTIONS = ["on", "off", "lock", "unlock", "set", "increase", "decrease", "open", "close", "set_mode",
                "set_channel"]

# (name, group, description, [(arg, type, description, required, default, match)])
TOOLS = [
    # --- apps and windows
    ("open_app", "apps_windows", "Open (or bring to the front) an installed app.", [
        ("app", "string", "App name exactly as shown on the device, e.g. 'Camera'", True, None, "entity")]),
    ("close_app", "apps_windows", "Close an open app or all of its windows.", [
        ("app", "string", "Name of the open app, e.g. 'Microsoft Word'", True, None, "entity")]),
    ("switch_window", "apps_windows", "Bring an already open window to the front.", [
        ("window", "string", "Window title or the app it belongs to, e.g. 'Budget.xlsx - Excel'", True, None, "entity")]),
    ("take_screenshot", "apps_windows", "Take a screenshot of the current screen.", []),
    # --- people
    ("call_contact", "people", "Start a phone or video call with a contact or a phone number.", [
        ("name", "string", "Contact name as saved (e.g. 'Talia Brandt') or a phone number (e.g. '412-555-0188')", True, None, "entity"),
        ("video", "boolean", "true for a video call, default false", False, False, "bool")]),
    ("call_control", "people", "Control the current or incoming phone call, or redial the last number.", [
        ("action", "string", "One of: " + ", ".join(CALL_ACTIONS), True, None, "enum")]),
    ("send_message", "people", "Send a text message to a contact, a phone number or a group conversation.", [
        ("name", "string", "Contact name, phone number or group conversation name", True, None, "entity"),
        ("text", "string", "Message text", True, None, "text")]),
    ("compose_email", "people", "Write and send an email.", [
        ("to", "string", "Contact name or email address", True, None, "entity"),
        ("subject", "string", "Subject line (optional)", False, None, "text"),
        ("body", "string", "Message body (optional)", False, None, "text")]),
    ("join_meeting", "people", "Join an online meeting from the calendar.", [
        ("name", "string", "Event title or the person the meeting is with", True, None, "entity")]),
    # --- time
    ("set_alarm", "time", "Set an alarm.", [
        ("time", "string", "Alarm time, e.g. '7:30 AM', 'Tuesday 9:45 AM' or 'in 2 hours'", True, None, "time"),
        ("label", "string", "Alarm label (optional)", False, None, "name"),
        ("repeat", "string", "Repeat days (optional): 'every day', 'weekdays', 'Friday', 'Tuesday-Friday'", False, None, "enum")]),
    ("cancel_alarm", "time", "Delete an existing alarm.", [
        ("time", "string", "Time of the alarm to delete, e.g. '6:45 AM'", True, None, "time")]),
    ("set_timer", "time", "Start a countdown timer.", [
        ("duration", "string", "Timer length, e.g. '20 minutes'", True, None, "duration"),
        ("label", "string", "Timer label (optional), e.g. 'tea'", False, None, "name")]),
    ("create_reminder", "time", "Create a reminder.", [
        ("text", "string", "What to be reminded about", True, None, "text"),
        ("time", "string", "When (optional), e.g. 'tomorrow 9 AM' or 'in 15 minutes'", False, None, "time")]),
    ("create_event", "time", "Add an event to the calendar.", [
        ("title", "string", "Event title", True, None, "text"),
        ("time", "string", "Start date and time, e.g. 'Friday 3 PM'", True, None, "time")]),
    ("cancel_event", "time", "Cancel (delete) a calendar event.", [
        ("title", "string", "Event title or the person the meeting is with", True, None, "entity"),
        ("time", "string", "Start time of the event, only needed when several events match", False, None, "time")]),
    ("reschedule_event", "time", "Move a calendar event to a new date and time.", [
        ("title", "string", "Event title or the person the meeting is with", True, None, "entity"),
        ("time", "string", "New start date and time", True, None, "time")]),
    # --- media
    ("play_media", "media", "Play a song, album, playlist, podcast episode, audiobook, show or channel.", [
        ("title", "string", "Title as shown in the library, e.g. 'With or Without You'", True, None, "entity"),
        ("artist", "string", "Artist or author (optional; needed when two items share the title)", False, None, "entity"),
        ("app", "string", "App to play it in (optional), e.g. 'Spotify'", False, None, "entity"),
        ("device", "string", "Speaker or TV to play on (optional), e.g. 'den speakers'", False, None, "entity")]),
    ("media_control", "media", "Control what is playing now.", [
        ("action", "string", "One of: " + ", ".join(MEDIA_ACTIONS), True, None, "enum"),
        ("seconds", "integer", "For skip_forward / skip_backward: how far, in seconds", False, None, "number")]),
    ("set_volume", "media", "Set the media volume.", [
        ("level", "string", "0-10, or 'up', 'down', 'max', 'min', 'mute'", True, None, "level")]),
    # --- settings and home
    ("toggle_setting", "settings_home", "Turn a device setting on or off.", [
        ("setting", "string", "One of: " + ", ".join(SETTINGS), True, None, "enum"),
        ("state", "string", "'on' or 'off'", True, None, "enum")]),
    ("set_brightness", "settings_home", "Set the screen brightness.", [
        ("level", "string", "0-10, or 'up', 'down', 'max', 'min'", True, None, "level")]),
    ("smart_home", "settings_home", "Control a smart-home device (lights, thermostat, locks, TV, plugs, kettle, oven, blinds).", [
        ("device", "string", "Device name or room + type as shown in the home app, e.g. 'living room lights'", True, None, "entity"),
        ("action", "string", "One of: " + ", ".join(HOME_ACTIONS), True, None, "enum"),
        ("value", "string", "Level, temperature, mode or channel for set / increase / decrease / set_mode / set_channel", False, None, "value")]),
    # --- files and documents
    ("open_file", "files_documents", "Open a file.", [
        ("name", "string", "File name as shown, e.g. 'Q3 report.pdf'", True, None, "entity")]),
    ("search_files", "files_documents", "Search the files on the device.", [
        ("query", "string", "Search words", True, None, "text")]),
    ("create_document", "files_documents", "Create a new document in an app and open it.", [
        ("app", "string", "App, e.g. 'Word', 'Notes', 'Excel'", True, None, "entity"),
        ("title", "string", "Document title", True, None, "name")]),
    ("type_text", "files_documents", "Type (dictate) text into the open document, message or field.", [
        ("text", "string", "The text, with punctuation as symbols", True, None, "text")]),
    # --- places and health
    ("navigate_to", "places_health", "Start turn-by-turn directions to a place.", [
        ("place", "string", "Saved place (e.g. 'mom's house') or a place name / address", True, None, "entity")]),
    ("medication_reminder", "places_health", "Add a daily reminder to take a medication.", [
        ("drug", "string", "Medication name", True, None, "entity"),
        ("time", "string", "Clock time, or 'breakfast', 'lunch', 'dinner', 'bedtime'", True, None, "time")]),
    ("refill_prescription", "places_health", "Request a refill of a prescription at the user's pharmacy.", [
        ("drug", "string", "Medication name", True, None, "entity")]),
    # --- lists
    ("add_to_list", "lists", "Add items to a list (shopping list, gift list, to-do list, ...).", [
        ("list", "string", "List name, e.g. 'shopping', 'gift', 'ALDI'", True, None, "entity"),
        ("items", "array", "Items to add", True, None, "items")]),
    # --- search
    ("web_search", "search", "Search the web and show the results.", [
        ("query", "string", "Search query", True, None, "text")]),
]

TOOL_NAMES = [t[0] for t in TOOLS]
TOOL_GROUP = {t[0]: t[1] for t in TOOLS}
ARGS = {t[0]: [a[0] for a in t[3]] for t in TOOLS}
REQUIRED = {t[0]: [a[0] for a in t[3] if a[3]] for t in TOOLS}
DEFAULTS = {t[0]: {a[0]: a[4] for a in t[3] if not a[3]} for t in TOOLS}
ARG_MATCH = {t[0]: {a[0]: a[5] for a in t[3]} for t in TOOLS}
ARG_TYPES = {t[0]: {a[0]: a[1] for a in t[3]} for t in TOOLS}
assert len(set(TOOL_NAMES)) == len(TOOL_NAMES) == 31

SYSTEM_PROMPT = (
    "You are the voice assistant of the user's {device}. The user speaks a request; carry it out by calling the "
    "tools. Use names exactly as they appear on the device (contacts, apps, files, events, devices). Call every tool "
    "the request needs, in order, and nothing else. Do not ask for confirmation unless the request cannot be "
    "resolved.")


def openai_tools() -> list[dict]:
    out = []
    for name, _, desc, args in TOOLS:
        props = {}
        for a, t, d, _, _, _ in args:
            props[a] = {"type": t, "description": d}
            if t == "array":
                props[a]["items"] = {"type": "string"}
        out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": props, "required": [a[0] for a in args if a[3]]}}})
    return out


def system_prompt(device_type: str) -> str:
    return SYSTEM_PROMPT.format(device="phone" if device_type == "phone" else "computer")
