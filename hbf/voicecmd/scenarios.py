"""VoiceCmd Part 2: synthetic phone / desktop scenarios (train / dev / test).

    python -m hbf.voicecmd.scenarios plans [--limit 20]          # CPU: plans (state + reference calls + request) per split
    python -m hbf.voicecmd.llm_jobs [--backend vllm|api] [--limit 20] # GPU: utterances (Qwen3.8-27B), validation, manifests
    python -m hbf.voicecmd.scenarios stats                        # CPU: counts, disjointness, similarity report

A plan = a device state built by hbf/voicecmd/worldgen (target among confounds, values from the split's partition),
the reference call(s), and a request description for the utterance writer. Three kinds (configs/voicecmd/voicecmd_v1):
* single:   one call, values named ("Turn the den lights down to 20 percent.")
* two_step: two calls in one request ("Open a new Word document called Garden plan and type ...")
* deictic:  the target is identified only through the screen / state ("Call the person who texted me last",
            "Open the PDF on my desktop", "Close this window"); the utterance must not name it.
No scripted self-corrections, no fillers. The LLM writes the utterance and reports the free-text values it used
(message text, reminder text, ...); the reference takes those. Validation: every named value present, deictic targets
not named, no self-correction / filler patterns, length, every reference call executes on the state, max difflib ratio
< similarity_drop (0.95) against the SAP Digital Assistant Command prompts. Cross-split similarity is reported by
`stats` (values are disjoint by construction; short commands share templates by nature).
Manifests: manifests/voicecmd/voicecmd_syn_{split}_v1.jsonl (condition text); states:
$DATA_DIR/voicecmd/states/syn_{split}_v1/{item_id}.json (meta.state_path, meta.state_sha256).
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from hbf.voicecmd import catalog as C
from hbf.voicecmd import pools as P
from hbf.voicecmd import simulator as SIM
from hbf.voicecmd import state as S
from hbf.voicecmd import tools as T
from hbf.voicecmd.worldgen import World

REPO = Path(__file__).resolve().parents[2]
from hbf.common.io_utils import DATA_DIR as DATA
CFG = REPO / "configs/voicecmd/voicecmd_v1.yaml"
PROMPT_VERSION = "voicecmd_syn_prompt_v1"
SPLIT_SALT = {"train": 0, "dev": 1, "test": 2}


def call(_tool, **args):
    return {"name": _tool, "arguments": {k: v for k, v in args.items() if v is not None}}


def spoken_time(hhmm: str) -> str:
    h, m = map(int, hhmm.split(":"))
    ap = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{m:02d} {ap}" if m else f"{h12} {ap}"


def spoken_duration(sec: int) -> str:
    if sec % 3600 == 0:
        h = sec // 3600
        return f"{h} hour" + ("s" if h > 1 else "")
    if sec > 3600:
        return f"{sec // 3600} hour {sec % 3600 // 60} minutes"
    m = sec // 60
    return f"{m} minute" + ("s" if m > 1 else "")


def _weekday_name(d: dt.date) -> str:
    return d.strftime("%A")


class Maker:
    """One builder per tool: adds the target (+ confounds) to the world and returns the call + request text."""

    def __init__(self, w: World, rng: random.Random, split: str):
        self.w, self.rng, self.split = w, rng, split
        self.dev = w.st["device_type"]

    # each method returns dict(calls, request, must, free, deictic, screen) or None
    def _r(self, calls, request, must=(), free=None, deictic=None, avoid=(), screen=None):
        return {"calls": calls, "request": request, "must": list(must), "free": free or {}, "deictic": deictic,
                "avoid": list(avoid), "screen": screen}

    def _scr(self, *keys, view="app", focus=None):
        aid = self.w.app_id_of(*keys)
        if aid is None:
            aid = self.w.app(keys[0])["app_id"]
        return {"view": view, "app": aid, "focus": focus}

    def _target_name(self):
        return self.w._fresh_name()

    # ---- people
    def call_contact(self, deictic=False):
        if self.dev != "phone":
            return None
        name = self._target_name()
        c = self.w.contact(name)
        os_ = self.w.st["os_style"]
        phone_app = ("ios_phone", "google_phone")
        if deictic:
            mode = self.rng.choice(["texted", "missed"])
            if mode == "texted":
                self._newest_thread_from(c)
                return self._r([call("call_contact", name=name)], "call the person who sent the most recent text message",
                               deictic="the person who texted me last (most recent message thread)", avoid=[name],
                               screen=self._scr("ios_messages", "google_messages"))
            self._newest_call_from(c, "missed")
            return self._r([call("call_contact", name=name)], "call back the most recent missed call",
                           deictic="the person whose call I just missed (most recent missed call)", avoid=[name],
                           screen=self._scr(*phone_app, focus="recents"))
        video = self.rng.random() < 0.2
        return self._r([call("call_contact", name=name, video=True if video else None)],
                       f'{"video " if video else ""}call the contact "{name}"', must=[name],
                       screen=self._scr("ios_contacts", "google_contacts"))

    def _newest_thread_from(self, c):
        t = (self.w.now - dt.timedelta(minutes=self.rng.randint(2, 40))).strftime("%Y-%m-%d %H:%M")
        th = {"thread_id": self.w._id("message_threads", "t"), "name": None, "participants": [c["contact_id"]],
              "messages": [{"from": c["contact_id"], "text": self.rng.choice(P.MESSAGE_TEXTS), "time": t, "read": False}]}
        self.w.st["message_threads"].insert(0, th)
        self.w._newest_marker = t
        return th

    def _newest_call_from(self, c, direction):
        if not c.get("phone"):
            c["phone"] = self.w._phone()
        t = (self.w.now - dt.timedelta(minutes=self.rng.randint(2, 40))).strftime("%Y-%m-%d %H:%M")
        self.w.st["recent_calls"].insert(0, {"call_id": self.w._id("recent_calls", "k"), "contact_id": c["contact_id"],
                                             "number": S.digits(c["phone"]), "direction": direction, "time": t,
                                             "video": False})

    def send_message(self, deictic=False):
        if self.dev != "phone":
            return None
        text = self.rng.choice(P.MESSAGE_TEXTS)
        if deictic:
            name = self._target_name()
            c = self.w.contact(name)
            self._newest_thread_from(c)
            return self._r([call("send_message", name=name, text=text)],
                           f'reply to the most recent text message, saying roughly: "{text}"',
                           free={"0.text": text}, deictic="the person who texted me last (reply to that text)", avoid=[name],
                           screen=self._scr("ios_messages", "google_messages"))
        if self.rng.random() < 0.2:
            fam = P.pool("name_token", P.names()[1], self.split)
            name = f"The {self.rng.choice(fam)} Family"
            self.w.group_thread(name)
        else:
            name = self._target_name()
            self.w.contact(name)
        return self._r([call("send_message", name=name, text=text)],
                       f'text "{name}" saying roughly: "{text}"', must=[name], free={"0.text": text},
                       screen=self._scr("ios_messages", "google_messages"))

    def compose_email(self, deictic=False):
        name = self._target_name()
        c = self.w.contact(name)
        if not c.get("email"):
            c["email"] = re.sub(r"[^a-z.]", "", name.lower().replace(" ", ".")) + "@mail.com"
        subj = self.rng.choice(P.pool("file_topic", P.FILE_TOPICS, self.split))
        body = self.rng.choice(P.EMAIL_BODIES).format(t=subj.lower() if not subj[:2].isupper() else subj)
        mail = ("ios_mail", "gmail", "ms_outlook", "windows_mail")
        if deictic:
            body = self.rng.choice(P.REPLY_BODIES)
            t = (self.w.now - dt.timedelta(minutes=self.rng.randint(5, 90))).strftime("%Y-%m-%d %H:%M")
            self.w.st["email_inbox"].insert(0, {"email_id": self.w._id("email_inbox", "m"), "from_name": name,
                                                "from_email": c["email"], "subject": subj, "snippet": body + "...",
                                                "time": t, "read": False})
            return self._r([call("compose_email", to=name, body=body)],
                           f'email back the sender of the newest email in the inbox, with the message roughly: "{body}"',
                           free={"0.body": body}, deictic="the person who sent me the latest email", avoid=[name],
                           screen=self._scr(*mail))
        with_subj = self.rng.random() < 0.6
        return self._r([call("compose_email", to=name, subject=subj if with_subj else None, body=body)],
                       f'email "{name}"' + (f' with the subject "{subj}"' if with_subj else "") + f', saying roughly: "{body}"',
                       must=[name], free={"0.body": body, **({"0.subject": subj} if with_subj else {})},
                       screen=self._scr(*mail))

    def call_control(self, deictic=False):
        if self.dev != "phone":
            return None
        name = self._target_name()
        c = self.w.contact(name)
        act = self.rng.choice(["answer", "decline", "hang_up", "redial"])
        phone_app = ("ios_phone", "google_phone")
        if act in ("answer", "decline"):
            self.w.st["call_state"] = {"status": "ringing", "contact_id": c["contact_id"], "number": S.digits(c["phone"]), "video": False}
            req, focus = ("answer the incoming call" if act == "answer" else "decline the incoming call"), "incoming_call"
        elif act == "hang_up":
            self.w.st["call_state"] = {"status": "active", "contact_id": c["contact_id"], "number": S.digits(c["phone"]), "video": False}
            req, focus = "hang up the current call", "active_call"
        else:
            self._newest_call_from(c, "outgoing")
            req, focus = "redial the last number called", "recents"
        others = {"answer": ["decline", "remind me", "message"], "decline": ["answer", "remind me", "message"],
                  "hang_up": ["mute", "speaker", "keypad", "add call"], "redial": ["other recent calls", "keypad", "voicemail"]}[act]
        if act == "redial":
            for _ in range(2):
                o = self.w._add_contact(self.w._fresh_name())
                if not o.get("phone"):
                    o["phone"] = self.w._phone()
                self.w.st["recent_calls"].append({"call_id": self.w._id("recent_calls", "k"), "contact_id": o["contact_id"],
                                                  "number": S.digits(o["phone"]), "direction": self.rng.choice(["incoming", "missed"]),
                                                  "time": self.w._past(2), "video": False})
            self.w.st["recent_calls"].sort(key=lambda x: x["time"], reverse=True)
        self.w.note("call_control", act, others)
        return self._r([call("call_control", action=act)], req, avoid=[name], screen=self._scr(*phone_app, focus=focus))

    def join_meeting(self, deictic=False):
        app_name = self.rng.choice(["Zoom", "Microsoft Teams", "Google Meet"])
        key = {"Zoom": "zoom", "Microsoft Teams": "ms_teams", "Google Meet": "google_meet"}[app_name]
        self.w.app(key)
        if deictic:
            title = self.rng.choice(P.EVENT_TYPES)
            start = (self.w.now + dt.timedelta(minutes=self.rng.choice([0, 2, 5]))).strftime("%Y-%m-%d %H:%M")
            # make it the earliest online event
            e = self.w.event(title, start=start, online=True, online_app=app_name)
            for x in self.w.st["calendar"]:
                if x["event_id"] != e["event_id"] and x["start"] <= start:
                    x["start"] = (dt.datetime.fromisoformat(start) + dt.timedelta(hours=2)).strftime("%Y-%m-%d %H:%M")
            self.w.st["calendar"].sort(key=lambda x: x["start"])
            return self._r([call("join_meeting", name=title)], "join the meeting that is starting now",
                           deictic="the meeting that's starting now (my next meeting)", avoid=[title],
                           screen=self._scr("ios_calendar", "google_calendar"))
        who = self._target_name()
        title = f"Meeting with {who}" if self.rng.random() < 0.5 else f"{self.rng.choice(P.EVENT_TYPES)} with {who.split()[0]}"
        self.w.event(title, attendees=[who], online=True, online_app=app_name)
        say = who if title.startswith("Meeting with") else title
        return self._r([call("join_meeting", name=say)], f'join the online meeting "{say}"', must=[say],
                       screen=self._scr("ios_calendar", "google_calendar"))

    # ---- time
    def set_alarm(self, deictic=False):
        hhmm = f"{self.rng.randint(4, 23):02d}:{self.rng.choice([0, 0, 15, 30, 45, 10, 20, 40, 50]):02d}"
        rep = self.rng.random() < 0.3
        repeat = self.rng.choice(["every day", "weekdays", "weekends", "Monday", "Friday", "Tuesday through Thursday"]) if rep else None
        label = self.rng.choice(["Medication", "Gym", "Work", "Bus", "School pickup", "Walk the dog"]) if self.rng.random() < 0.2 else None
        rel = (not rep and not label and self.rng.random() < 0.2)
        must = []
        if rel:
            mins = self.rng.choice([10, 15, 20, 30, 45, 60, 90, 120])
            t = f"in {spoken_duration(mins * 60)}"
            req = f"set an alarm {t}"
            must = [t.replace("in ", "")]
        else:
            t = spoken_time(hhmm)
            req = f"set an alarm for {t}" + (f" repeating {repeat}" if repeat else "") + (f' labelled "{label}"' if label else "")
            must = [t] + ([repeat] if repeat else []) + ([label] if label else [])
        pt = S.parse_time(t, self.w.now)
        if not pt or not pt["time"]:
            return None   # unparseable time phrase: the plan is redrawn
        self.w.alarms_near(pt["time"])
        return self._r([call("set_alarm", time=t, repeat=repeat, label=label)], req, must=must,
                       screen=self._scr("ios_clock", "android_clock", "windows_clock", focus="alarms"))

    def cancel_alarm(self, deictic=False):
        hhmm = f"{self.rng.randint(4, 23):02d}:{self.rng.choice([0, 15, 30, 45]):02d}"
        self.w.alarm(hhmm)
        t = spoken_time(hhmm)
        return self._r([call("cancel_alarm", time=t)], f"delete the {t} alarm", must=[t],
                       screen=self._scr("ios_clock", "android_clock", "windows_clock", focus="alarms"))

    def set_timer(self, deictic=False):
        sec = self.rng.choice([1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 45, 60, 90]) * 60
        label = self.rng.choice(["tea", "pasta", "laundry", "eggs", "workout", "break", "cookies", "rice", "nap"]) if self.rng.random() < 0.35 else None
        d = spoken_duration(sec)
        self.w.timers_running(sec, label)
        return self._r([call("set_timer", duration=d, label=label)], f"start a {d} timer" + (f' for the "{label}"' if label else ""),
                       must=[d] + ([label] if label else []),
                       screen=self._scr("ios_clock", "android_clock", "windows_clock", focus="timers"))

    def _future_phrase(self):
        r = self.rng
        kind = r.choice(["rel", "tomorrow", "weekday", "today"])
        hhmm = f"{r.randint(7, 20):02d}:{r.choice([0, 0, 30, 15, 45]):02d}"
        if kind == "rel":
            return f"in {spoken_duration(r.choice([10, 15, 20, 30, 45, 60, 120]) * 60)}"
        if kind == "tomorrow":
            return f"tomorrow at {spoken_time(hhmm)}"
        if kind == "weekday":
            d = self.w.now.date() + dt.timedelta(days=r.randint(2, 6))
            return f"{_weekday_name(d)} at {spoken_time(hhmm)}"
        h = max(self.w.now.hour + 1, 9)
        if h > 22:
            return f"tomorrow at {spoken_time(hhmm)}"
        return f"today at {spoken_time(f'{h:02d}:{r.choice([0, 30]):02d}')}"

    def create_reminder(self, deictic=False):
        text = self.rng.choice(P.REMINDER_TEXTS)
        when = self._future_phrase() if self.rng.random() < 0.7 else None
        self.w.reminders_other(text)
        return self._r([call("create_reminder", text=text, time=when)],
                       f'remind me to "{text}"' + (f" {when}" if when else " (no time)"),
                       must=[self._time_core(when)] if when else [], free={"0.text": text},
                       screen=self._scr("ios_reminders", "google_keep", "todoist", "ms_onenote"))

    def _time_core(self, phrase):
        m = re.search(r"\d{1,2}(:\d{2})? (AM|PM)", phrase)
        if m:
            return m.group(0)
        return phrase.replace("in ", "")

    def create_event(self, deictic=False):
        title = self.rng.choice(P.EVENT_TYPES) if self.rng.random() < 0.6 else \
            f"{self.rng.choice(['Lunch', 'Coffee', 'Dinner', 'Call'])} with {self.w._fresh_name().split()[0]}"
        when = self._future_phrase()
        while when.startswith("in "):
            when = self._future_phrase()
        self.w.events_near(S.resolve_datetime(when, self.w.now), title)
        return self._r([call("create_event", title=title, time=when)], f'add "{title}" to the calendar {when}',
                       must=[self._time_core(when)], free={"0.title": title},
                       screen=self._scr("ios_calendar", "google_calendar"))

    def _meeting_target(self):
        who = self._target_name()
        if self.rng.random() < 0.6:
            title = f"Meeting with {who}"
            e = self.w.event(title, attendees=[who])
            return e, who
        title = self.rng.choice(P.EVENT_TYPES)
        e = self.w.event(title)
        return e, title

    def cancel_event(self, deictic=False):
        if deictic:
            e, say = self._meeting_target()
            # make it the next event
            soon = (self.w.now + dt.timedelta(minutes=self.rng.randint(30, 180))).strftime("%Y-%m-%d %H:%M")
            e["start"], e["end"] = soon, (dt.datetime.fromisoformat(soon) + dt.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
            for x in self.w.st["calendar"]:
                if x["event_id"] != e["event_id"] and x["start"] <= soon:
                    x["start"] = (dt.datetime.fromisoformat(soon) + dt.timedelta(hours=3)).strftime("%Y-%m-%d %H:%M")
                    x["end"] = (dt.datetime.fromisoformat(x["start"]) + dt.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
            self.w.st["calendar"].sort(key=lambda x: x["start"])
            return self._r([call("cancel_event", title=e["title"])], "cancel my next calendar event",
                           deictic="my next appointment / event (the earliest upcoming one)", avoid=[say],
                           screen=self._scr("ios_calendar", "google_calendar"))
        e, say = self._meeting_target()
        return self._r([call("cancel_event", title=say)], f'cancel "{say}"' + (" (the meeting with this person)" if say != e["title"] else ""),
                       must=[say], screen=self._scr("ios_calendar", "google_calendar"))

    def reschedule_event(self, deictic=False):
        e, say = self._meeting_target()
        when = self._future_phrase()
        while when.startswith("in "):
            when = self._future_phrase()
        return self._r([call("reschedule_event", title=say, time=when)],
                       f'move "{say}" to {when}' + (" (the meeting with this person)" if say != e["title"] else ""),
                       must=[say, self._time_core(when)], screen=self._scr("ios_calendar", "google_calendar"))

    # ---- media
    def _title_in_split(self, cls="media_title"):
        for _ in range(200):
            t = self.w._title()
            if P.split_of(cls, t) == self.split and not P.blocked(cls, t):
                return t
        return self.w._title()

    def play_media(self, deictic=False):
        kind = self.rng.choice(["song", "song", "playlist", "podcast_episode", "audiobook", "show"])
        title = self._title_in_split()
        if kind == "song":
            artist = self.w._artist()
            app, item = self.w.media(title, "song", artist=artist)
            with_artist = self.rng.random() < 0.5
            if self.rng.random() < 0.3:   # the same title by another artist: the artist is then needed
                other = self.w._artist()
                self.w._lib(app["app_id"]).append({"media_id": self.w._media_id(), "title": title, "kind": "song", "artist": other})
                self.w.note("media_same_title", f"{title} by {artist}", [f"{title} by {other}"])
                with_artist = True
            return self._r([call("play_media", title=title, artist=artist if with_artist else None)],
                           f'play the song "{title}"' + (f' by {artist}' if with_artist else ""),
                           must=[title] + ([artist] if with_artist else []), screen={"view": "app", "app": app["app_id"], "focus": "library"})
        if kind == "podcast_episode":
            show = self.w._show_name()
            app, item = self.w.media(title, "podcast_episode", show=show)
            return self._r([call("play_media", title=show)], f'play the latest episode of the podcast "{show}"', must=[show],
                           screen={"view": "app", "app": app["app_id"], "focus": "library"})
        app, item = self.w.media(title, kind)
        with_app = self.rng.random() < 0.5
        return self._r([call("play_media", title=title, app=app["name"] if with_app else None)],
                       f'play the {kind.replace("_", " ")} "{title}"' + (f' on {app["name"]}' if with_app else ""),
                       must=[title] + ([app["name"]] if with_app else []), screen={"view": "app", "app": app["app_id"], "focus": "library"})

    def media_control(self, deictic=False):
        kind = self.rng.choice(["song", "song", "podcast_episode", "audiobook"])
        item = self.w.now_playing(kind=kind if kind != "song" else "song",
                                  state=self.rng.choice(["playing", "playing", "paused"]))
        np_ = self.w.st["media"]["now_playing"]
        acts = ["next", "previous", "like", "dislike", "add_to_favorites", "skip_forward", "skip_backward", "restart"]
        acts.append("resume" if np_["state"] == "paused" else "pause")
        act = self.rng.choice(acts)
        sec = self.rng.choice([10, 15, 30, 45, 60, 120]) if act.startswith("skip_") else None
        desc = {"next": "skip to the next track", "previous": "go back to the previous track", "like": "like what's playing",
                "dislike": "dislike what's playing", "add_to_favorites": "add what's playing to favorites",
                "skip_forward": f"skip ahead {sec} seconds", "skip_backward": f"go back {sec} seconds",
                "restart": "start what's playing over from the beginning", "pause": "pause the playback", "resume": "resume the playback"}[act]
        if sec and sec >= 60:
            desc = desc.replace(f"{sec} seconds", spoken_duration(sec))
        self.w.note("media_control", act, [a for a in ("previous", "pause" if np_["state"] == "playing" else "resume", "next",
                                                      "like", "add_to_favorites") if a != act][:4])
        return self._r([call("media_control", action=act, seconds=sec)], desc, avoid=[item["title"]],
                       screen={"view": "app", "app": np_["app_id"], "focus": "now_playing"})

    def set_volume(self, deictic=False):
        cur = self.w.st["settings"]["volume"]
        lv = self.rng.choice(["up", "down", "max", "mute", self.rng.choice([v for v in range(0, 11) if v != cur])])
        desc = {"up": "turn the volume up", "down": "turn the volume down", "max": "turn the volume all the way up",
                "mute": "mute the volume"}.get(lv, f"set the volume to {lv}")
        self.w.note("control", "volume", ["brightness", "do_not_disturb", "media playback controls"])
        if self.rng.random() < 0.6 and not self.w.st["media"]["now_playing"]:
            self.w.now_playing()
        return self._r([call("set_volume", level=str(lv))], desc, must=[str(lv)] if isinstance(lv, int) else [],
                       screen={"view": "home" if self.dev == "phone" else "desktop", "app": None, "focus": "control_center"})

    def toggle_setting(self, deictic=False):
        opts = ["wifi", "bluetooth", "do_not_disturb", "airplane_mode", "dark_mode", "night_shift", "captions", "large_text"]
        if self.dev == "phone":
            opts += ["flashlight", "location", "hotspot", "auto_rotate"]
        setting = self.rng.choice(opts)
        state = "off" if self.w.st["settings"][setting] else "on"
        human = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "do_not_disturb": "Do Not Disturb", "airplane_mode": "airplane mode",
                 "dark_mode": "dark mode", "night_shift": "the night light", "captions": "captions", "large_text": "larger text",
                 "flashlight": "the flashlight", "location": "location services", "hotspot": "the hotspot",
                 "auto_rotate": "auto-rotate"}[setting]
        groups = [["wifi", "bluetooth", "hotspot", "airplane_mode"], ["dark_mode", "night_shift", "large_text", "captions"],
                  ["do_not_disturb", "airplane_mode", "flashlight", "location", "auto_rotate"]]
        grp = next(g for g in groups if setting in g)
        self.w.note("setting", setting, [x for x in grp if x != setting][:3])
        return self._r([call("toggle_setting", setting=setting, state=state)], f"turn {state} {human}",
                       screen={"view": "app", "app": self.w.app_id_of("ios_settings", "android_settings", "windows_settings", "macos_settings"),
                               "focus": None})

    def set_brightness(self, deictic=False):
        lv = self.rng.choice(["up", "down", "max", "min", self.rng.randint(1, 9)])
        desc = {"up": "make the screen brighter", "down": "make the screen dimmer", "max": "turn the brightness all the way up",
                "min": "turn the brightness all the way down"}.get(lv, f"set the brightness to {lv}")
        self.w.note("control", "brightness", ["volume", "night_shift", "dark_mode"])
        return self._r([call("set_brightness", level=str(lv))], desc, must=[str(lv)] if isinstance(lv, int) else [],
                       screen={"view": "home" if self.dev == "phone" else "desktop", "app": None, "focus": "control_center"})

    def smart_home(self, deictic=False):
        if self.dev != "phone":
            return None
        home = self.w.app_id_of("ios_home", "google_home") or self.w.app(self.rng.choice(["google_home", "alexa"]))["app_id"]
        typ = self.rng.choice(["light", "light", "light", "thermostat", "lock", "tv", "blinds", "plug", "fan"])
        room = self.rng.choice(P.ROOMS)
        if typ == "thermostat":
            d = self.w.device("thermostat", room="hallway")
            act = self.rng.choice(["set", "increase", "decrease", "set_mode"])
            if act == "set":
                v = self.rng.randint(62, 78)
                c, desc, must = call("smart_home", device="thermostat", action="set", value=str(v)), f"set the thermostat to {v} degrees", [str(v)]
            elif act == "set_mode":
                v = self.rng.choice([m for m in ("heat", "cool", "off") if m != d["state"]["mode"]])
                c, desc, must = call("smart_home", device="thermostat", action="set_mode", value=v), {"heat": "turn on the heat", "cool": "turn on the air conditioning", "off": "turn the heating and cooling off"}[v], []
            else:
                v = self.rng.choice([None, 1, 2, 3, 5])
                c = call("smart_home", device="thermostat", action=act, value=str(v) if v else None)
                desc = f"{'raise' if act == 'increase' else 'lower'} the temperature" + (f" by {v} degrees" if v else "")
                must = [str(v)] if v else []
        else:
            d = self.w.device(typ, room=room)
            s = d["state"]
            if typ == "light":
                act = self.rng.choice(["on", "off", "set"])
                if act == "set":
                    v = self.rng.choice([10, 20, 25, 30, 40, 50, 60, 75, 80])
                    c, desc, must = call("smart_home", device=d["name"], action="set", value=str(v)), f'dim "{d["name"]}" to {v} percent', [str(v)]
                else:
                    s["on"] = act == "off"
                    s["level"] = 80 if s["on"] else 0
                    c, desc, must = call("smart_home", device=d["name"], action=act), f'turn {act} "{d["name"]}"', []
            elif typ == "lock":
                act = "unlock" if s["locked"] else "lock"
                c, desc, must = call("smart_home", device=d["name"], action=act), f'{act} "{d["name"]}"', []
            elif typ == "tv":
                ch = self.rng.choice(P.CHANNELS)
                c, desc, must = call("smart_home", device=d["name"], action="set_channel", value=ch), f'put "{d["name"]}" on {ch}', [ch]
            elif typ == "blinds":
                act = "close" if s["open"] else "open"
                c, desc, must = call("smart_home", device=d["name"], action=act), f'{act} "{d["name"]}"', []
            else:
                act = "off" if s.get("on") else "on"
                c, desc, must = call("smart_home", device=d["name"], action=act), f'turn {act} "{d["name"]}"', []
        return self._r([c], desc + " (say the room and the device the way people do)", must=must,
                       screen={"view": "app", "app": home, "focus": None})

    # ---- apps / windows
    def _target_app(self):
        os_ = self.w.st["os_style"]
        core = set(C.CORE[os_])
        cands = [k for k in C.available(os_) if not P.blocked("app", k)
                 and (k in core or P.split_of("app", k) == self.split)]
        return self.rng.choice(cands)

    def open_app(self, deictic=False):
        k = self._target_app()
        a = self.w.app_with_neighbours(k)
        return self._r([call("open_app", app=a["name"])], f'open the app "{a["name"]}"', must=[a["name"]],
                       screen={"view": "home" if self.dev == "phone" else "desktop", "app": None, "focus": None})

    def close_app(self, deictic=False):
        k = self._target_app()
        a = self.w.app_with_neighbours(k)
        others = [x["logo_key"] for x in self.w.st["apps"] if x["logo_key"] != k]
        self.rng.shuffle(others)
        if self.dev == "desktop":
            opened = [self.w.window(o) for o in others[:self.rng.randint(2, 3)]]
            self.w.window(k, focused=True)
            names = [x["name"] for x in self.w.st["apps"] if x["app_id"] in {w_["app_id"] for w_ in opened}]
            self.w.note("open_window", a["name"], names)
            if deictic:
                return self._r([call("close_app", app=a["name"])], "close the window in front", deictic="this window (the one in front)",
                               avoid=[a["name"]], screen={"view": "desktop", "app": None, "focus": "windows"})
            return self._r([call("close_app", app=a["name"])], f'close "{a["name"]}"', must=[a["name"]],
                           screen={"view": "desktop", "app": None, "focus": "windows"})
        opened = [self.w.window(o) for o in others[:3]]
        self.w.window(k, focused=deictic)
        self.w.note("open_window", a["name"], [x["name"] for x in self.w.st["apps"] if x["app_id"] in {w_["app_id"] for w_ in opened}])
        if deictic:
            return self._r([call("close_app", app=a["name"])], "close the app that is open on the screen",
                           deictic="this app (the one on the screen)", avoid=[a["name"]],
                           screen={"view": "app", "app": a["app_id"], "focus": None})
        return self._r([call("close_app", app=a["name"])], f'close "{a["name"]}"', must=[a["name"]],
                       screen={"view": "home", "app": None, "focus": "app_switcher"})

    def _doc_apps(self):
        if self.w.st["os_style"] == "windows":
            return {"docx": ("ms_word", "Word"), "xlsx": ("ms_excel", "Excel"), "pptx": ("ms_powerpoint", "PowerPoint"),
                    "pdf": ("acrobat", "Adobe Acrobat"), "txt": ("windows_notepad", "Notepad")}
        return {"docx": ("macos_pages", "Pages"), "xlsx": ("macos_numbers", "Numbers"), "pptx": ("macos_keynote", "Keynote"),
                "pdf": ("macos_preview", "Preview"), "txt": ("macos_textedit", "TextEdit")}

    def _mac_ext(self, ext):
        return {"docx": "pages", "xlsx": "numbers", "pptx": "key"}.get(ext, ext) if self.w.st["os_style"] == "macos" else ext

    def switch_window(self, deictic=False):
        if self.dev != "desktop":
            return None
        topics = [t for t in P.pool("file_topic", P.FILE_TOPICS, self.split) if "jpg" not in P.topic_kinds(t)]
        apps = self._doc_apps()
        tgt_topic = self.rng.choice(topics)
        ext = self.rng.choice([e for e in P.topic_kinds(tgt_topic) if e in apps])
        k, an = apps[ext]
        e2 = self._mac_ext(ext)
        title = f"{tgt_topic}.{e2} - {an}"
        self.w.window(k, title=title, file_name=f"{tgt_topic}.{e2}")
        # confounds: the same app with another file, another app with a same-topic file (when plausible)
        alts = [t for t in topics if t != tgt_topic and ext in P.topic_kinds(t)]
        alt = self.rng.choice(alts)
        self.w.window(k, title=f"{alt}.{e2} - {an}", file_name=f"{alt}.{e2}")
        other_ext = [e for e in P.topic_kinds(tgt_topic) + ["pdf"] if e != ext and e in apps]
        conf = [f"{alt}.{e2} - {an}"]
        if other_ext:
            k2, an2 = apps[other_ext[0]]
            t2 = f"{tgt_topic}.{self._mac_ext(other_ext[0])} - {an2}"
            self.w.window(k2, title=t2, focused=True, file_name=f"{tgt_topic}.{self._mac_ext(other_ext[0])}")
            conf.append(t2)
        else:
            k2 = self.rng.choice(["chrome", "edge", "spotify"] if self.w.st["os_style"] == "windows" else ["ios_safari", "spotify", "ios_mail"])
            conf.append(self.w.window(k2, focused=True)["title"])
        self.w.note("window", title, conf)
        kind_word = P.KIND_WORD[ext]
        return self._r([call("switch_window", window=title)], f'switch to the "{tgt_topic}" {kind_word} window',
                       must=[tgt_topic], screen={"view": "desktop", "app": None, "focus": "windows"})

    def take_screenshot(self, deictic=False):
        return self._r([call("take_screenshot")], "take a screenshot",
                       screen={"view": "home" if self.dev == "phone" else "desktop", "app": None, "focus": None})

    # ---- files / documents
    def open_file(self, deictic=False):
        topics = P.pool("file_topic", P.FILE_TOPICS, self.split)
        topic = self.rng.choice(topics)
        ext = self.rng.choice(P.topic_kinds(topic))
        if self.dev == "phone":
            files_app = self.w.app_id_of("ios_files", "google_files") or self.w.app(
                "ios_files" if self.w.st["os_style"] == "ios" else "google_files")["app_id"]
            f = self.w.file(f"{topic}.{ext}", folder=self.rng.choice(["Downloads", "Documents"]))
            return self._r([call("open_file", name=f["name"])], f'open the {P.KIND_WORD[ext]} "{topic}"', must=[topic],
                           screen={"view": "app", "app": files_app, "focus": f["folder"]})
        if deictic:
            mode = self.rng.choice(["pdf_desktop", "newest_download"])
            if mode == "pdf_desktop":
                topic = self.rng.choice([t for t in topics if "pdf" in P.topic_kinds(t)])
                f = self.w.file(f"{topic}.pdf", folder="Desktop", n_confounds=2)
                for x in self.w.st["files"]:          # only one PDF on the desktop
                    if x["file_id"] != f["file_id"] and x["folder"] == "Desktop" and x["kind"] == "pdf":
                        x["folder"] = "Documents"
                        if x["file_id"] in self.w.st["home_layout"]["desktop_icons"]:
                            self.w.st["home_layout"]["desktop_icons"].remove(x["file_id"])
                made = []
                for t2 in self.rng.sample([t for t in topics if t != topic], 3):   # other kinds on the desktop
                    e = next((k for k in P.topic_kinds(t2) if k != "pdf"), None)
                    if e:
                        made.append(self.w._add_file(f"{t2}.{e}", "Desktop")["name"])
                self.w.note("desktop_file", f["name"], made)
                return self._r([call("open_file", name=f["name"])], "open the PDF that is on the desktop",
                               deictic="the PDF on my desktop (the only PDF there)", avoid=[topic],
                               screen={"view": "desktop", "app": None, "focus": "Desktop"})
            f = self.w.file(f"{topic}.{ext}", folder="Downloads", n_confounds=3)
            f["modified"] = (self.w.now - dt.timedelta(minutes=self.rng.randint(1, 20))).strftime("%Y-%m-%dT%H:%M")
            for x in self.w.st["files"]:
                if x["file_id"] != f["file_id"] and x["folder"] == "Downloads" and x["modified"] >= f["modified"]:
                    x["modified"] = (self.w.now - dt.timedelta(days=self.rng.randint(1, 20))).strftime("%Y-%m-%dT%H:%M")
            if sum(x["folder"] == "Downloads" for x in self.w.st["files"]) < 3:
                for t2 in self.rng.sample([t for t in topics if t != topic], 2):
                    x = self.w._add_file(f"{t2}.{P.topic_kinds(t2)[0]}", "Downloads")
                    x["modified"] = (self.w.now - dt.timedelta(days=self.rng.randint(1, 20))).strftime("%Y-%m-%dT%H:%M")
            explorer = self.w.app_id_of("windows_explorer", "macos_finder")
            return self._r([call("open_file", name=f["name"])], "open the file downloaded most recently",
                           deictic="the file I downloaded last (newest in Downloads)", avoid=[topic],
                           screen={"view": "app", "app": explorer, "focus": "Downloads"})
        f = self.w.file(f"{topic}.{ext}")
        return self._r([call("open_file", name=f["name"])], f'open the {P.KIND_WORD[ext]} "{topic}"', must=[topic],
                       screen={"view": "desktop", "app": None, "focus": f["folder"]})

    def search_files(self, deictic=False):
        topics = P.pool("file_topic", P.FILE_TOPICS, self.split)
        q = self.rng.choice(topics)
        self.w.file(f"{q}.{P.topic_kinds(q)[0]}", folder="Documents")
        return self._r([call("search_files", query=q)], f'search my files for "{q}"', free={"0.query": q},
                       screen={"view": "desktop" if self.dev == "desktop" else "app",
                               "app": None if self.dev == "desktop" else self.w.app_id_of("ios_files", "google_files"), "focus": None})

    def create_document(self, deictic=False, with_text=False):
        if self.dev != "desktop":
            return None
        apps = self._doc_apps()
        ext = self.rng.choice(["docx", "docx", "xlsx", "pptx", "txt"])
        k, say_app = apps[ext]
        a = self.w.app_with_neighbours(k)
        topics = [t for t in P.pool("file_topic", P.FILE_TOPICS, self.split)
                  if (ext in P.topic_kinds(t)) or (ext == "txt" and "docx" in P.topic_kinds(t))]
        title = self.rng.choice(topics)
        # an existing document with a similar name (the new one must be created, not opened)
        self.w.file(f"{title}.{self._mac_ext(ext)}", folder="Documents", n_confounds=2)
        self.w.st["files"] = [f for f in self.w.st["files"] if S.norm(f["name"]) != S.norm(f"{title}.{self._mac_ext(ext)}")]
        calls = [call("create_document", app=say_app if self.rng.random() < 0.5 else a["name"], title=title)]
        word = {"docx": "document", "xlsx": "spreadsheet", "pptx": "presentation", "txt": "note"}[ext]
        req = f'create a new {say_app} {word} called "{title}"'
        free, must = {}, [title]
        if with_text:
            text = self.rng.choice(P.DOC_TEXTS).format(t=title.lower() if not title[:2].isupper() else title)
            calls.append(call("type_text", text=text))
            req += f', then type: "{text}"'
            free["1.text"] = text
        return self._r(calls, req, must=must, screen={"view": "desktop", "app": None, "focus": None}, free=free)

    def type_text(self, deictic=False):
        if self.dev != "desktop":
            return None
        apps = self._doc_apps()
        ext = self.rng.choice(["docx", "txt"])
        k, an = apps[ext]
        topic = self.rng.choice([t for t in P.pool("file_topic", P.FILE_TOPICS, self.split) if "docx" in P.topic_kinds(t)])
        others = []
        for t2 in self.rng.sample([t for t in P.pool("file_topic", P.FILE_TOPICS, self.split) if t != topic and "docx" in P.topic_kinds(t)], 2):
            others.append(self.w.window(apps["docx"][0], title=f"{t2}.{self._mac_ext('docx')} - {apps['docx'][1]}",
                                        file_name=f"{t2}.{self._mac_ext('docx')}")["title"])
        w_ = self.w.window(k, title=f"{topic}.{self._mac_ext(ext)} - {an}", focused=True, content="",
                           file_name=f"{topic}.{self._mac_ext(ext)}")
        self.w.note("window", w_["title"], others)
        text = self.rng.choice(P.DOC_TEXTS).format(t=topic.lower() if not topic[:2].isupper() else topic)
        return self._r([call("type_text", text=text)], f'type this into the document that is open in front: "{text}"',
                       free={"0.text": text}, screen={"view": "desktop", "app": None, "focus": w_["window_id"]})

    # ---- places / health / lists / search
    def navigate_to(self, deictic=False):
        if self.dev != "phone":
            return None
        maps = self.w.app_id_of("ios_maps", "google_maps") or self.w.app("google_maps")["app_id"]
        if self.rng.random() < 0.5:
            name = self.rng.choice(P.SAVED_PLACE_NAMES[1:])
            self.w.place(name)
            return self._r([call("navigate_to", place=name)], f'get directions to the saved place "{name}"', must=[name],
                           screen={"view": "app", "app": maps, "focus": "saved_places"})
        last = self.rng.choice(P.pool("name_token", P.names()[1], self.split))
        p = self.w.business(last, self.rng.choice(P.BUSINESS_TYPES))
        return self._r([call("navigate_to", place=p["name"])], f'navigate to "{p["name"]}"', must=[p["name"]],
                       screen={"view": "app", "app": maps, "focus": "saved_places"})

    def _health_screen(self):
        aid = self.w.app_id_of("medisafe", "ios_health", "cvs", "walgreens") or self.w.app("medisafe")["app_id"]
        return {"view": "app", "app": aid, "focus": "medications"}

    def medication_reminder(self, deictic=False):
        if self.dev != "phone":
            return None
        drug = self.rng.choice(P.drug_pool(self.split))
        self.w.drug(drug)
        if self.rng.random() < 0.4:
            t = self.rng.choice(["breakfast", "lunch", "dinner", "bedtime"])
            req, must = f'remind me every day to take "{drug}" at {t}', [drug, t]
        else:
            t = spoken_time(f"{self.rng.randint(6, 22):02d}:{self.rng.choice([0, 0, 30]):02d}")
            req, must = f'remind me every day to take "{drug}" at {t}', [drug, t]
        return self._r([call("medication_reminder", drug=drug, time=t)], req, must=must, screen=self._health_screen())

    def refill_prescription(self, deictic=False):
        if self.dev != "phone":
            return None
        drug = self.rng.choice(P.drug_pool(self.split))
        self.w.drug(drug, refills=self.rng.randint(1, 4))
        return self._r([call("refill_prescription", drug=drug)], f'order a refill of "{drug}"', must=[drug],
                       screen=self._health_screen())

    def add_to_list(self, deictic=False):
        name, aliases = self.rng.choice(P.LIST_NAMES)
        self.w.list_(name, aliases)
        pool = ["oat milk", "frozen peas", "dish soap", "AA batteries", "olive oil", "paper plates", "dog food",
                "bananas", "a birthday card", "sunscreen", "trash bags", "printer paper", "light bulbs", "honey",
                "tomato sauce", "cereal", "hand soap", "coffee filters", "a phone charger", "rice", "yogurt",
                "shampoo", "a picture frame", "tea bags", "garlic", "string lights", "tennis balls", "duct tape"]
        items = self.rng.sample(pool, self.rng.randint(1, 3))
        app = self.w.app_id_of("ios_reminders", "google_keep", "todoist", "ms_onenote") or self.w.app("todoist")["app_id"]
        say_list = aliases[0] if aliases and self.rng.random() < 0.5 else name
        return self._r([call("add_to_list", list=say_list, items=items)], f'add {", ".join(items)} to the "{say_list}" list',
                       must=[say_list] + items, screen={"view": "app", "app": app, "focus": "lists"})

    def web_search(self, deictic=False):
        q = f"{self.rng.choice(['hours for', 'reviews of', 'directions to'])} {self.rng.choice(P.pool('name_token', P.names()[1], self.split))} {self.rng.choice(P.BUSINESS_TYPES)}"
        browser = self.w.app_id_of("ios_safari", "chrome", "edge")
        return self._r([call("web_search", query=q)], f'search the web for "{q}"', free={"0.query": q},
                       screen={"view": "app", "app": browser, "focus": None})


PHONE_TOOLS = {"call_contact": 8, "send_message": 7, "compose_email": 3, "call_control": 3, "join_meeting": 2,
               "set_alarm": 5, "cancel_alarm": 3, "set_timer": 4, "create_reminder": 4, "create_event": 3,
               "cancel_event": 3, "reschedule_event": 3, "play_media": 6, "media_control": 4, "set_volume": 3,
               "toggle_setting": 4, "set_brightness": 2, "smart_home": 8, "open_app": 6, "close_app": 2,
               "take_screenshot": 0, "open_file": 1, "navigate_to": 4, "medication_reminder": 4,
               "refill_prescription": 2, "add_to_list": 4, "web_search": 0}
DESKTOP_TOOLS = {"open_app": 7, "close_app": 5, "switch_window": 5, "take_screenshot": 0, "open_file": 9,
                 "search_files": 3, "create_document": 6, "type_text": 4, "compose_email": 6, "join_meeting": 4,
                 "create_event": 3, "cancel_event": 2, "reschedule_event": 2, "create_reminder": 3, "play_media": 3,
                 "media_control": 2, "set_volume": 3, "toggle_setting": 3, "set_brightness": 2, "add_to_list": 2,
                 "set_alarm": 1, "set_timer": 1, "web_search": 0}
DEICTIC = {"phone": ["call_contact", "send_message", "compose_email", "cancel_event", "join_meeting", "close_app"],
           "desktop": ["open_file", "close_app", "compose_email", "join_meeting", "cancel_event"]}


def deictic_target_ok(plan_state: dict, deictic: str, call: dict) -> bool:
    """Recompute the deictic target from the final state; it must be the referenced object, uniquely."""
    st, a = plan_state, call["arguments"]
    now = st["now"].replace("T", " ")
    names = {c["contact_id"]: c["name"] for c in st["contacts"]}
    if deictic.startswith("the person who texted me last"):
        th = sorted(st["message_threads"], key=lambda t: max(m["time"] for m in t["messages"]), reverse=True)
        tops = [t for t in th if t["messages"][-1]["from"] != "me"]
        return bool(tops) and not tops[0].get("name") and names.get(tops[0]["messages"][-1]["from"]) == a["name"] and \
            (len(tops) < 2 or max(m["time"] for m in tops[0]["messages"]) > max(m["time"] for m in tops[1]["messages"]))
    if deictic.startswith("the person whose call I just missed"):
        ms = sorted([c for c in st["recent_calls"] if c["direction"] == "missed"], key=lambda c: c["time"], reverse=True)
        return bool(ms) and names.get(ms[0]["contact_id"]) == a["name"] and (len(ms) < 2 or ms[0]["time"] > ms[1]["time"])
    if deictic.startswith("the person who sent me the latest email"):
        ib = sorted(st["email_inbox"], key=lambda e: e["time"], reverse=True)
        return bool(ib) and ib[0]["from_name"] == a["to"] and (len(ib) < 2 or ib[0]["time"] > ib[1]["time"])
    if deictic.startswith("the meeting that's starting now"):
        ev = sorted([e for e in st["calendar"] if e.get("online") and e["end"] > now], key=lambda e: e["start"])
        return bool(ev) and ev[0]["title"] == a["name"] and (len(ev) < 2 or ev[0]["start"] < ev[1]["start"])
    if deictic.startswith("my next appointment"):
        ev = sorted([e for e in st["calendar"] if e["start"] > now], key=lambda e: e["start"])
        return bool(ev) and ev[0]["title"] == a["title"] and (len(ev) < 2 or ev[0]["start"] < ev[1]["start"]) and \
            sum(e["title"] == a["title"] for e in st["calendar"]) == 1
    if deictic.startswith("this window"):
        f = [w for w in st["windows"] if w["focused"]]
        apps = {x["app_id"]: x["name"] for x in st["apps"]}
        return len(f) == 1 and apps[f[0]["app_id"]] == a["app"]
    if deictic.startswith("this app"):
        apps = {x["app_id"]: x["name"] for x in st["apps"]}
        return apps.get(st["screen"].get("app")) == a["app"]
    if deictic.startswith("the PDF on my desktop"):
        pdfs = [f for f in st["files"] if f["folder"] == "Desktop" and f["kind"] == "pdf"]
        return len(pdfs) == 1 and pdfs[0]["name"] == a["name"]
    if deictic.startswith("the file I downloaded last"):
        dl = sorted([f for f in st["files"] if f["folder"] == "Downloads"], key=lambda f: f["modified"], reverse=True)
        return bool(dl) and dl[0]["name"] == a["name"] and (len(dl) < 2 or dl[0]["modified"] > dl[1]["modified"])
    raise ValueError(f"unknown deictic kind: {deictic}")


def _pick(rng, weights: dict, exclude=()):
    items = [(k, v) for k, v in weights.items() if k not in exclude and v > 0]
    tot = sum(v for _, v in items)
    x = rng.random() * tot
    for k, v in items:
        x -= v
        if x <= 0:
            return k
    return items[-1][0]


NO_CONFOUND_DROPS: Counter = Counter()   # plans dropped because a maker left fewer than 2 confounds (should stay 0)


def make_plan(idx: int, split: str, cfg: dict) -> dict | None:
    sc = cfg["scenarios"]
    rng = random.Random(f"{cfg['seed']}|{split}|{idx}")
    dev = "phone" if rng.random() < sc["device"]["phone"] else "desktop"
    os_ = rng.choice(S.OS_STYLES[dev])
    kr = rng.random()
    kinds = sc["kinds"]
    kind = "single" if kr < kinds["single"] else "two_step" if kr < kinds["single"] + kinds["two_step"] else "deictic"
    item_id = f"vcsyn-{split}-{idx:05d}"
    w = World(rng, split, dev, os_, item_id)
    m = Maker(w, rng, split)
    weights = PHONE_TOOLS if dev == "phone" else DESKTOP_TOOLS
    parts = []
    def build(tool, **kw):
        """Run one maker; it must leave >= 1 confound record with >= 2 confounds (rule: every case)."""
        n0 = len(w.confounds)
        r = getattr(m, tool)(**kw)
        if r is not None and not any(len(c["confounds"]) >= 2 for c in w.confounds[n0:]):
            r["no_confounds"] = True
        return r

    if kind == "deictic":
        tool = rng.choice(DEICTIC[dev])
        r = build(tool, deictic=True)
        if r is None or not r["deictic"]:
            return None
        parts = [r]
    elif kind == "single":
        tool = _pick(rng, weights)
        r = build(tool)
        if r is None:
            return None
        parts = [r]
    else:
        if dev == "desktop" and rng.random() < 0.3:
            parts = [build("create_document", with_text=True)]
        else:
            t1 = _pick(rng, weights, exclude=("take_screenshot", "web_search"))
            t2 = _pick(rng, weights, exclude=(t1, "take_screenshot", "web_search", "call_control", "media_control",
                                              "close_app", "switch_window", "type_text"))
            r1, r2 = build(t1), build(t2)
            if r1 is None or r2 is None:
                return None
            parts = [r1, r2]
    if any(r.get("no_confounds") for r in parts):
        NO_CONFOUND_DROPS.update(c["name"] for r in parts if r.get("no_confounds") for c in r["calls"])
        return None
    calls, free, must, avoid = [], {}, [], []
    for r in parts:
        off = len(calls)
        calls += r["calls"]
        free.update({f"{int(k.split('.')[0]) + off}.{k.split('.')[1]}": v for k, v in r["free"].items()})
        must += r["must"]
        avoid += r["avoid"]
    try:
        st = w.finish(screen=parts[0]["screen"])
    except ValueError:
        return None
    from hbf.voicecmd import screencheck
    screencheck.fix(st, calls, item_id)        # target row on the screen shown (own rng: plan draws unchanged)
    screencheck.platform_apps(st)
    final, res = SIM.run_calls(st, calls)
    if not all(x["ok"] for x in res):
        return None
    if screencheck.problems(st, calls):
        return None
    if parts[0]["deictic"] and not deictic_target_ok(st, parts[0]["deictic"], calls[0]):
        return None
    tools_used = [c["name"] for c in calls]
    return {"item_id": item_id, "split": split, "kind": kind, "device_type": dev, "os_style": os_, "tools": tools_used,
            "calls": calls, "requests": [r["request"] for r in parts], "deictic": parts[0]["deictic"],
            "must": must, "avoid": avoid, "free": free, "state": st, "confounds": w.confounds}


# ------------------------------------------------------------------------------------------------ LLM
SYSTEM = """You write the exact words a person says to the voice assistant on their {device}. The request is described
to you; write it the way a real user would say it out loud: natural, short and direct (most requests are 4-15 words; a
two-part request can be a little longer), in everyday words.
Rules:
- Say every quoted value exactly as written (names, titles, numbers, times, places). Never invent other names or values.
- No filler words (um, uh, like, you know), no self-corrections ("no wait", "I mean", "actually", "scratch that"),
  no false starts, no small talk, no wake word ("Hey Siri", "Alexa", "OK Google").
- Vary the phrasing: commands ("Call ..."), polite requests ("Can you ...", "Please ..."), and plain statements of
  need ("I need to ...") are all fine.
- When the request says to refer to something ONLY by a description, use that kind of description (e.g. "the person who
  texted me last", "this window") and do NOT say the name or title given as forbidden.
- For message texts, reminder texts, email subjects / bodies, typed text and search words you may adjust the wording
  slightly so it sounds natural, but keep the meaning; report the exact words you used for each of them.
Return JSON: {{"utterance": "...", "free_text": {{"<key>": "<exact words used in the utterance>"}}}}."""

OUT_SCHEMA = {"type": "object", "properties": {"utterance": {"type": "string"},
                                               "free_text": {"type": "object", "additionalProperties": {"type": "string"}}},
              "required": ["utterance", "free_text"]}

GENERIC = {"appointment", "meeting", "class", "review", "lesson", "practice", "call", "check", "with", "the", "and",
           "report", "plan", "notes", "list", "file", "window", "document", "photo", "app", "group", "therapy", "exam",
           "shift", "conference", "rehearsal", "planning", "kickoff", "pickup", "service", "club", "sync", "lunch",
           "dinner", "coffee", "interview", "inspection", "draft", "budget", "schedule", "form", "letter"}

BAD_RE = re.compile(r"\b(um+|uh+|er+m?|hmm+|you know|no wait|i mean|scratch that|actually,? (no|make that)|"
                    r"hey siri|alexa|ok google|hey google|cortana)\b", re.I)


def user_prompt(plan: dict) -> str:
    lines = [f"Device: {plan['device_type']} ({plan['os_style']})."]
    if len(plan["requests"]) == 1:
        lines.append(f"Request: {plan['requests'][0]}.")
    else:
        lines.append("Request (two things in one breath, in this order): " + "; then ".join(plan["requests"]) + ".")
    if plan["deictic"]:
        lines.append(f"Refer to the target ONLY as: {plan['deictic']}. Forbidden to say: "
                     + ", ".join(f'"{a}"' for a in plan["avoid"]) + ".")
    if plan["free"]:
        lines.append("Free-text keys to report in free_text: " + ", ".join(f'"{k}" (planned: "{v}")'
                                                                         for k, v in plan["free"].items()) + ".")
    else:
        lines.append("free_text: {} (no free text in this request).")
    return "\n".join(lines)


def _n(s):
    return S.norm(str(s).replace("a.m.", "am").replace("p.m.", "pm"))


def _contains(utt_n: str, val: str) -> bool:
    v = _n(val)
    if not v:
        return True
    if f" {v} " in f" {utt_n} ":
        return True
    # times: '7 AM' == '7:00 AM'; '7:50 PM' allowed as '7:50pm'
    m = re.fullmatch(r"(\d{1,2})(?: (\d{2}))? (am|pm)", v)
    if m:
        h, mi, ap = m.groups()
        pats = [rf"\b{h} {mi} ?{ap}\b" if mi else rf"\b{h}( 00)? ?{ap}\b"]
        return any(re.search(p, utt_n) for p in pats)
    # numbers spoken as digits / list names singular-plural
    return f" {v}s " in f" {utt_n} " or (v.endswith("s") and f" {v[:-1]} " in f" {utt_n} ")


def check(plan: dict, out: dict) -> tuple[list[str], dict]:
    """Validate one generated utterance; returns (errors, final reference calls)."""
    errs = []
    utt = (out.get("utterance") or "").strip()
    un = _n(utt)
    if not utt:
        return ["empty"], {}
    nw = len(utt.split())
    if nw > (32 if len(plan["calls"]) > 1 else 24) or nw < 2:
        errs.append(f"length {nw}")
    if BAD_RE.search(utt):
        errs.append(f"filler/self-correction: {BAD_RE.search(utt).group(0)}")
    for v in plan["must"]:
        if not _contains(un, v):
            errs.append(f"missing value: {v}")
    for a in plan["avoid"]:
        if plan["deictic"] and _contains(un, a):
            errs.append(f"deictic names target: {a}")
        elif plan["deictic"] and len(a.split()) > 1:
            allowed = set(_n(plan["deictic"] + " " + " ".join(plan["requests"])).split()) | GENERIC
            hit = [t for t in _n(a).split() if len(t) > 3 and t not in allowed and f" {t} " in f" {un} "]
            if hit:
                errs.append(f"deictic names part of target: {a} ({hit[0]})")
    calls = json.loads(json.dumps(plan["calls"]))
    ft = out.get("free_text") or {}
    from hbf.voicecmd.grader import token_f1
    for k, planned in plan["free"].items():
        got = ft.get(k)
        if not got:
            errs.append(f"free text {k} not reported")
            continue
        if _n(got) not in un:
            errs.append(f"free text {k} not in utterance")
            continue
        if token_f1(got, planned) < 0.4:
            errs.append(f"free text {k} drifted")
            continue
        ci, arg = k.split(".")
        calls[int(ci)]["arguments"][arg] = got.strip().strip('"').rstrip(".,!?")
    if not errs:
        _, res = SIM.run_calls(plan["state"], calls)
        if not all(r["ok"] for r in res):
            errs.append(f"reference fails: {res}")
    return errs, calls


def max_sim(text: str, corpus: list[tuple[str, str]]) -> tuple[float, str | None]:
    best, who = 0.0, None
    a = text.lower()
    for sid, t in corpus:
        for x, y in ((a, t), (t, a)):
            sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
            if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
                continue
            r = sm.ratio()
            if r > best:
                best, who = r, sid
    return best, who


def sap_corpus() -> list[tuple[str, str]]:
    p = DATA / "voicecmd/sap/sapcmd_prompts.jsonl"
    seen = {}
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            seen.setdefault(r["prompt_text"].strip().lower(), f"sap:{len(seen)}")
    return [(v, k) for k, v in seen.items()]


def block_sap_values():
    """Block every value a SAP-Cmd reference uses from the synthetic splits (names, drugs, titles, places, apps)."""
    sel = DATA / "voicecmd/sap/sapcmd_references.jsonl"
    if not sel.exists():
        return 0
    n = 0
    for line in open(sel):
        r = json.loads(line)
        for c in r.get("calls") or []:
            for k, v in c["arguments"].items():
                if not isinstance(v, str):
                    continue
                if k == "name" and not re.search(r"\d{3}", v):
                    P.block("name_token", v.split())
                elif k == "drug":
                    P.block("drug", [v])
                elif k in ("title",):
                    P.block("media_title", [v])
                    P.block("file_topic", [v])
                elif k == "place":
                    P.block("place", [v])
                n += 1
    return n


def plans_for(split: str, n: int, cfg: dict) -> list[dict]:
    out, idx = [], 0
    while len(out) < n:
        p = make_plan(idx, split, cfg)
        idx += 1
        if p is not None:
            out.append(p)
        if idx > n * 3 + 100:
            raise RuntimeError(f"too many failed plans for {split}")
    return out


def run_llm(cfg: dict, limit: int | None, backend, root: Path, splits: list[str], concurrency: int = 16) -> dict:
    """backend: hbf.voicecmd.api.Backend (hosted API or local vLLM). Writes manifests (full run: manifests/voicecmd/;
    dry run: root) and states under root/states/."""
    from hbf.common.schema import write_manifest
    sc = cfg["scenarios"]
    n_blocked = block_sap_values()
    print(f"[scenarios] SAP-Cmd values blocked from the synthetic splits: {n_blocked}", flush=True)
    sap = sap_corpus()
    counts = sc["counts"]
    summary = {}
    corpus_hold: list[tuple[str, str]] = []
    work = root / "syn_work"
    work.mkdir(parents=True, exist_ok=True)
    for split in splits:
        mp_full = REPO / "manifests/voicecmd" / f"voicecmd_syn_{split}_v1.jsonl"
        if not limit and mp_full.exists():
            print(f"[scenarios:{split}] {mp_full} exists: skipped (resumable; delete it to regenerate)", flush=True)
            corpus_hold += [(r["item_id"], r["text"].lower()) for r in map(json.loads, open(mp_full))]
            continue
        target = limit if limit else counts[split]
        n_plans = (limit * 2 if limit else int(target * 1.25) + 20)
        plans = plans_for(split, n_plans, cfg)
        if limit:   # dry run: a mix of kinds and devices
            plans = plans[:limit]
        print(f"[scenarios:{split}] {len(plans)} plans for target {target}", flush=True)
        system = {d: SYSTEM.format(device="phone" if d == "phone" else "computer") for d in ("phone", "desktop")}
        corpus = sap   # cross-split similarity is reported by `stats`, not used to drop (values are disjoint)

        def one(plan, attempt):
            prompt = user_prompt(plan)
            seed = (cfg["seed"] + 1_000_003 * attempt + 7 * int(plan["item_id"].split("-")[-1]) + SPLIT_SALT[split]) % 2 ** 31
            try:
                out, meta = backend.chat_json(system[plan["device_type"]], prompt, sc["temperature"], sc["top_p"],
                                              sc["max_tokens"], schema=OUT_SCHEMA, seed=seed)
                if not isinstance(out.get("utterance"), str):
                    raise ValueError("no utterance")
                out.setdefault("free_text", {})
            except Exception as e:  # noqa: BLE001
                return plan, None, [f"llm error: {type(e).__name__}: {e}"[:200]], prompt, None, None, None
            errs, calls = check(plan, out)
            sim = max_sim(out["utterance"], corpus) if not errs else (0.0, None)
            if sim[0] >= sc["similarity_drop"]:
                errs.append(f"near-duplicate {sim[1]} ({sim[0]:.3f})")
            return plan, out, errs, prompt, meta, calls, sim

        done, pending, stats = {}, list(plans), Counter()
        log = work / f"attempts_{split}.jsonl"
        log.write_text("")
        for attempt in range(sc["attempts"]):
            if not pending:
                break
            with ThreadPoolExecutor(concurrency) as ex:
                res = list(ex.map(lambda p: one(p, attempt), pending))
            with open(log, "a") as f:
                for plan, out, errs, prompt, meta, calls, sim in res:
                    f.write(json.dumps({"item_id": plan["item_id"], "attempt": attempt, "out": out, "errors": errs},
                                       ensure_ascii=False) + "\n")
                    for e in errs:
                        stats[re.sub(r"[:(].*", "", e).strip()] += 1
                    if not errs:
                        done[plan["item_id"]] = (plan, out, calls, sim, prompt, meta, attempt)
            pending = [p for p, out, errs, *_ in res if errs]
            print(f"[scenarios:{split}] attempt {attempt}: valid {len(done)}/{len(plans)}", flush=True)
        keep = [done[p["item_id"]] for p in plans if p["item_id"] in done][:target]
        recs = []
        sdir = root / f"states/syn_{split}_v1"
        sdir.mkdir(parents=True, exist_ok=True)
        for plan, out, calls, sim, prompt, meta, attempt in keep:
            sp = sdir / f"{plan['item_id']}.json"
            blob = json.dumps(plan["state"], ensure_ascii=False, indent=1)
            sp.write_text(blob)
            recs.append({"item_id": plan["item_id"], "source": "voicecmd/syn", "condition": "text", "severity": None,
                         "vc_model": None, "audio_path": None, "text": re.sub(r'\s+', ' ', out["utterance"].replace('"', '').replace('“', '').replace('”', '')).strip(),
                         "reference": {"calls": calls}, "image_path": None, "split": split,
                         "meta": {"kind": plan["kind"], "device_type": plan["device_type"], "os_style": plan["os_style"],
                                  "tools": plan["tools"], "deictic": plan["deictic"], "state_path": str(sp),
                                  "state_sha256": hashlib.sha256(blob.encode()).hexdigest(),
                                  "state_schema": S.SCHEMA_VERSION, "confounds": plan["confounds"],
                                  "max_sim": {"ratio": round(sim[0], 4), "closest": sim[1]},
                                  "generator": {**meta, "prompt_version": PROMPT_VERSION, "system_prompt": "scenarios.SYSTEM",
                                                "prompt": prompt, "attempt": attempt, "plan_seed": cfg["seed"]}}})
            corpus_hold.append((plan["item_id"], out["utterance"].strip().lower()))
        mdir = root if limit else REPO / "manifests/voicecmd"
        mp = mdir / f"voicecmd_syn_{split}_v1.jsonl"
        if limit and mp.exists():
            mp.unlink()
        write_manifest(mp, recs)
        summary[split] = {"plans": len(plans), "valid": len(done), "kept": len(recs), "errors": dict(stats.most_common(12)),
                          "manifest": str(mp)}
        print(f"[scenarios:{split}] {summary[split]}", flush=True)
    return summary


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plans", "stats"])
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(CFG))
    if args.cmd == "plans":
        block_sap_values()
        for split in ("test", "dev", "train"):
            ps = plans_for(split, args.limit, cfg)
            c = Counter((p["kind"], p["device_type"]) for p in ps)
            print(split, dict(c), Counter(t for p in ps for t in p["tools"]).most_common(8))
            for p in ps[:6]:
                print("  ", p["item_id"], p["kind"], p["tools"], "|", user_prompt(p).replace("\n", " | ")[:300])
    else:
        from hbf.voicecmd.syn_stats import report
        report(cfg)


if __name__ == "__main__":
    main()
