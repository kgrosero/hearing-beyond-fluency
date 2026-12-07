"""Device-state generator with confounds (rule: in every case the target is among distractors).

    from hbf.voicecmd.worldgen import World
    w = World(rng, split="test", device_type="phone", os_style="ios", state_id="...")   # split None = SAP-Cmd
    w.contact("Talia Brandt")            # the target + >= 1 sound-alike / same-first-name confound, 8-15 contacts total
    w.app("spotify")                     # the target + its near neighbours, 16-30 apps total
    st = w.finish(screen=...)            # fills the rest (filler contacts, calendar, media, home, ...) and validates

Values come from hbf/voicecmd/pools.py in the item's split (disjoint across train / dev / test; SAP-Cmd values are
blocked from all synthetic splits). Confounds are chosen for confusability: same first name, phonetic key (Soundex-like)
or character similarity >= 0.75 for names; near-neighbour apps (catalog.NEAR_NEIGHBOURS); same artist / similar title
for media; same room or same type for devices; look-alike drugs; same topic with another number / extension for files;
nearby or AM/PM-swapped times for alarms and events.
"""
from __future__ import annotations

import datetime as dt
import random
import re

from hbf.voicecmd import catalog as C
from hbf.voicecmd import pools as P
from hbf.voicecmd import state as S


class World:
    def __init__(self, rng: random.Random, split: str | None, device_type: str, os_style: str, state_id: str,
                 now: str | None = None):
        self.rng, self.split = rng, split
        if now is None:
            d = dt.date(2026, 1, 5) + dt.timedelta(days=rng.randrange(0, 330))
            now = f"{d.isoformat()}T{rng.randrange(7, 21):02d}:{rng.choice(range(0, 60, 1)):02d}"
        self.st = S.empty_state(state_id, device_type, os_style, now)
        self.st["theme"] = rng.choice(["light", "light", "dark"])
        self.st["wallpaper"] = f"{os_style}_{rng.randrange(1, 9)}"
        self.now = S.now_of(self.st)
        self._used_names = set()
        first, last = P.names()
        self.first = P.pool("name_token", first, split)
        self.last = P.pool("name_token", last, split)
        self.st["user"] = {"name": self._fresh_name(), "home_city": ""}
        self.confounds: list[dict] = []   # (kind, target, confound) records for the report
        self._apps_added = []

    # ------------------------------------------------------------------ ids / names
    def _id(self, key, prefix):
        items = self.st[key]
        idk = {"contacts": "contact_id", "apps": "app_id", "files": "file_id", "calendar": "event_id",
               "smart_home": "device_id", "alarms": "alarm_id", "lists": "list_id", "medications": "med_id",
               "saved_places": "place_id", "message_threads": "thread_id", "recent_calls": "call_id",
               "email_inbox": "email_id", "windows": "window_id", "reminders": "reminder_id",
               "notifications": "notif_id", "timers": "timer_id"}[key]
        n = len(items) + 1
        ids = {x[idk] for x in items}
        while f"{prefix}{n}" in ids:
            n += 1
        return f"{prefix}{n}"

    def _fresh_name(self):
        for _ in range(200):
            n = f"{self.rng.choice(self.first)} {self.rng.choice(self.last)}"
            if n not in self._used_names:
                self._used_names.add(n)
                return n
        raise RuntimeError("name pool exhausted")

    def _similar_tokens(self, tok, pool, k, exclude=()):
        scored = [(P.similar(tok, t), t) for t in pool if P.nkey(t) != P.nkey(tok) and t not in exclude]
        scored = [x for x in scored if x[0] >= 0.6]
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = [t for _, t in scored[: max(k * 3, 6)]]
        self.rng.shuffle(top)
        return top[:k]

    # ------------------------------------------------------------------ contacts
    def _add_contact(self, name, **kw):
        if any(S.norm(c["name"]) == S.norm(name) for c in self.st["contacts"]):
            return next(c for c in self.st["contacts"] if S.norm(c["name"]) == S.norm(name))
        self._used_names.add(name)
        has_phone = self.st["device_type"] == "phone" or self.rng.random() < 0.4
        email_dom = self.rng.choice(["mail.com", "inbox.net", "post.org", "webmail.com", "fastmail.net"])
        user = re.sub(r"[^a-z.]", "", name.lower().replace(" ", "."))
        c = {"contact_id": self._id("contacts", "c"), "name": name, "label": self.rng.choice(["mobile", "mobile", "home", "work"]),
             "phone": self._phone() if has_phone else "", "email": f"{user}@{email_dom}" if self.rng.random() < 0.7 else "",
             "favorite": self.rng.random() < 0.2, "aliases": [], "recent": self.rng.random() < 0.3}
        c.update(kw)
        self.st["contacts"].append(c)
        return c

    def _phone(self):
        return f"{self.rng.choice(['412', '614', '303', '512', '919', '206', '602', '503', '317', '901'])}-555-01{self.rng.randrange(0, 100):02d}"

    def contact(self, name, n_confounds=None, **kw):
        """Target contact + confounds: one with the same first name (when the name has two parts), and sound-alikes
        of the full name (similar first and / or last name)."""
        c = self._add_contact(name, **kw)
        parts = name.split()
        n_conf = n_confounds if n_confounds is not None else self.rng.choice([2, 2, 3])
        made = []
        if len(parts) >= 2 and parts[0][0].isalpha() and not name.lower().startswith(("the ", "dr")):
            sim_last = self._similar_tokens(parts[-1], self.last, 3)
            sim_first = self._similar_tokens(parts[0], self.first, 3)
            cands = []
            if sim_last:
                cands.append(f"{parts[0]} {sim_last[0]}")                         # same first name, sound-alike last
            if sim_first and sim_last[1:]:
                cands.append(f"{sim_first[0]} {sim_last[1]}")                     # both sound alike
            if sim_first:
                cands.append(f"{sim_first[-1]} {parts[-1]}")                     # sound-alike first, same last
            cands.append(f"{parts[0]} {self.rng.choice(self.last)}")            # same first name
            for cn in cands:
                if len(made) >= n_conf:
                    break
                if cn != name and cn not in self._used_names:
                    self._add_contact(cn)
                    made.append(cn)
        else:
            for _ in range(n_conf):
                cn = self._fresh_name()
                self._add_contact(cn)
                made.append(cn)
        tries = 0
        while len(made) < n_conf and tries < 50:   # top up: same first name / sound-alike first name, random last name
            tries += 1
            first = parts[0] if (tries % 2 and len(parts) >= 2) else (self._similar_tokens(parts[0], self.first, 3) or [self.rng.choice(self.first)])[-1]
            cn = f"{first} {self.rng.choice(self.last)}"
            if cn != name and cn not in self._used_names:
                self._add_contact(cn)
                made.append(cn)
        self.confounds.append({"kind": "contact", "target": name, "confounds": made})
        return c

    def group_thread(self, name, members=2):
        ids = [self._add_contact(self._fresh_name())["contact_id"] for _ in range(members)]
        t = {"thread_id": self._id("message_threads", "t"), "name": name, "participants": ids,
             "messages": [{"from": ids[0], "text": self.rng.choice(P.MESSAGE_TEXTS), "time": self._past(3), "read": True}]}
        self.st["message_threads"].append(t)
        # a confound group with a similar name
        last = self.rng.choice(self.last)
        alt = re.sub(r"(?i)^the (\w+) family$", f"The {last} Family", name) if re.match(r"(?i)^the \w+ family$", name) \
            else name + " 2"
        t2 = {"thread_id": self._id("message_threads", "t"), "name": alt, "participants": ids[:1] + [
            self._add_contact(self._fresh_name())["contact_id"]], "messages": [
            {"from": ids[0], "text": self.rng.choice(P.MESSAGE_TEXTS), "time": self._past(5), "read": True}]}
        self.st["message_threads"].append(t2)
        other = self._add_contact(self._fresh_name())
        t3 = {"thread_id": self._id("message_threads", "t"), "name": self.rng.choice(["Book club", "Soccer parents", "Neighbors",
              "Work friends", "Cousins", "Game night"]), "participants": [ids[1], other["contact_id"]], "messages": [
            {"from": other["contact_id"], "text": self.rng.choice(P.MESSAGE_TEXTS), "time": self._past(6), "read": True}]}
        self.st["message_threads"].append(t3)
        self.confounds.append({"kind": "group", "target": name, "confounds": [alt, t3["name"]]})
        return t

    # ------------------------------------------------------------------ apps
    def app(self, logo_key, name=None, aliases=None):
        """Install an app (catalog key, or a custom app if the key is unknown: `name` required) + its near neighbours."""
        if any(a["logo_key"] == logo_key for a in self.st["apps"]):
            return next(a for a in self.st["apps"] if a["logo_key"] == logo_key)
        if logo_key in C.APPS:
            rec = C.app_record(logo_key, self._id("apps", "app"))
        else:
            rec = {"app_id": self._id("apps", "app"), "name": name, "logo_key": logo_key, "category": "utilities",
                   "aliases": list(aliases or [])}
        if any(S.norm(a["name"]) == S.norm(rec["name"]) for a in self.st["apps"]):
            return next(a for a in self.st["apps"] if S.norm(a["name"]) == S.norm(rec["name"]))
        self.st["apps"].append(rec)
        self._apps_added.append(rec["app_id"])
        return rec

    def app_with_neighbours(self, logo_key, k=None):
        a = self.app(logo_key)
        avail = set(C.available(self.st["os_style"]))
        neigh = []
        for grp in C.NEAR_NEIGHBOURS:
            if logo_key in grp:
                neigh += [x for x in grp if x != logo_key and x in avail]
        self.rng.shuffle(neigh)
        cat = C.APPS[logo_key][1] if logo_key in C.APPS else a["category"]
        same_cat = [x for x in sorted(avail) if x != logo_key and C.APPS[x][1] == cat and x not in neigh]  # sorted: hash-seed independent
        self.rng.shuffle(same_cat)
        made, want = [], (k or self.rng.randint(2, 4))
        for nk in neigh + same_cat:
            if len(made) >= want:
                break
            r = self.app(nk)
            if r["logo_key"] == nk and r["name"] != a["name"] and r["name"] not in made:
                made.append(r["name"])
            elif any(x["logo_key"] == nk for x in self.st["apps"]) and r["name"] not in made and r["name"] != a["name"]:
                made.append(r["name"])
        self.confounds.append({"kind": "app", "target": a["name"], "confounds": made})
        return a

    def note(self, kind, target, confounds):
        """Record confounds that are already on screen (controls, toggles, other windows)."""
        self.confounds.append({"kind": kind, "target": target, "confounds": list(confounds)})

    def alarms_near(self, hhmm, k=None):
        """Existing alarms close to (but not at) a new alarm's time: AM / PM swap, +-1 h, +-15 min."""
        h, m = map(int, hhmm.split(":"))
        alts = [f"{(h + 12) % 24:02d}:{m:02d}", f"{(h + 1) % 24:02d}:{m:02d}", f"{(h - 1) % 24:02d}:{m:02d}",
                f"{h:02d}:{(m + 15) % 60:02d}", f"{h:02d}:{(m + 45) % 60:02d}"]
        self.rng.shuffle(alts)
        made = [self._add_alarm(t, self.rng.choice([[], list(S.WEEKDAYS[:5])]), "")["time"]
                for t in alts[: (k or self.rng.randint(2, 3))] if t != hhmm]
        self.note("alarm", hhmm, made)

    def timers_running(self, sec, label, k=None):
        made = []
        for _ in range(k or 2):
            d = self.rng.choice([x for x in (60, 120, 300, 600, 900, 1200, 1800, 2700, 3600) if x != sec])
            lab = self.rng.choice(["tea", "pasta", "laundry", "eggs", "workout", "break", "cookies", "rice", "nap", ""])
            if lab and lab == label:
                lab = ""
            self.st["timers"].append({"timer_id": self._id("timers", "m"), "duration_s": d, "label": lab,
                                      "remaining_s": self.rng.randint(10, d)})
            made.append(f"{d // 60} min {lab}".strip())
        self.note("timer", f"{sec // 60} min {label or ''}".strip(), made)

    def reminders_other(self, text, k=None):
        others = [t for t in P.REMINDER_TEXTS if t != text]
        made = []
        for t in self.rng.sample(others, k or 2):
            self.st["reminders"].append({"reminder_id": self._id("reminders", "r"), "text": t, "time": self._future_slot()})
            made.append(t)
        self.note("reminder", text, made)

    def events_near(self, when: str, title: str, k=None):
        """Existing events on the same day as a new event (`when` = 'YYYY-MM-DD HH:MM')."""
        base = dt.datetime.fromisoformat(when)
        made = []
        for off in self.rng.sample([-180, -120, -60, 60, 90, 120, 180], k or 2):
            t = base + dt.timedelta(minutes=off)
            if t <= self.now:
                t += dt.timedelta(hours=5)
            et = self.rng.choice([x for x in P.EVENT_TYPES if S.norm(x) != S.norm(title)])
            made.append(self._add_event(et, t.strftime("%Y-%m-%d %H:%M"), [], self.rng.random() < 0.3, None)["title"])
        self.note("event_slot", f"{title} @ {when}", made)

    def business(self, last, btype, k=None):
        """A named business shown as a saved / searched place, with confounds: same name with another business type,
        a similar name with the same type."""
        name = f"{last} {btype}"
        p = self._add_place(name)
        made = []
        others = [b for b in P.BUSINESS_TYPES if b != btype]
        made.append(self._add_place(f"{last} {self.rng.choice(others)}")["name"])
        sims = self._similar_tokens(last, self.last, 2)
        for sm in sims:
            made.append(self._add_place(f"{sm} {btype}")["name"])
        if len(made) < 2:
            made.append(self._add_place(f"{self.rng.choice(self.last)} {btype}")["name"])
        self.note("place", name, made)
        return p

    def _fill_apps(self, lo=16, hi=30):
        os_ = self.st["os_style"]
        for k in C.CORE[os_]:
            self.app(k)
        target_n = self.rng.randint(lo, hi)
        avail = [k for k in C.available(os_) if k not in {a["logo_key"] for a in self.st["apps"]}]
        self.rng.shuffle(avail)
        for k in avail:
            if len(self.st["apps"]) >= target_n:
                break
            self.app(k)

    # ------------------------------------------------------------------ media
    def _media_app(self, kind):
        os_ = self.st["os_style"]
        pref = {"song": ["spotify", "ios_music", "youtube_music", "pandora"], "playlist": ["spotify", "ios_music", "youtube_music"],
                "album": ["spotify", "ios_music"], "podcast_episode": ["ios_podcasts", "spotify", "pocket_casts"],
                "audiobook": ["audible", "ios_books", "kindle"], "show": ["netflix", "hulu", "max", "peacock", "ios_tv", "prime_video"],
                "movie": ["netflix", "prime_video", "disney_plus", "max"], "video": ["youtube"], "channel": ["youtube"],
                "radio": ["iheartradio", "pandora"]}[kind]
        avail = set(C.available(os_))
        for k in pref:
            if k in avail and any(a["logo_key"] == k for a in self.st["apps"]):
                return next(a for a in self.st["apps"] if a["logo_key"] == k)
        for k in pref:
            if k in avail:
                return self.app(k)
        return self.app(pref[0])

    def _lib(self, app_id):
        return self.st["media"]["library"].setdefault(app_id, [])

    def _media_id(self):
        n = sum(len(v) for v in self.st["media"]["library"].values()) + 1
        return f"md{n}"

    def _in_split(self, cls, make):
        """Draw a generated value whose partition is this world's split (titles, band and show names are disjoint
        across train / dev / test like every other open-class value)."""
        for _ in range(400):
            v = make()
            if self.split is None or (P.split_of(cls, v) == self.split and not P.blocked(cls, v)):
                return v
        raise RuntimeError(f"no {cls} value for split {self.split}")

    def _title(self):
        return self._in_split("media_title", lambda: f"{self.rng.choice(P.TITLE_ADJ)} {self.rng.choice(P.TITLE_NOUN)}")

    def _artist(self):
        if self.rng.random() < 0.5:
            return self._fresh_name()
        return self._in_split("band", lambda: f"The {self.rng.choice(P.TITLE_ADJ)} {self.rng.choice(P.BAND_NOUN)}")

    def media(self, title, kind="song", artist=None, show=None, app_key=None, n_confounds=None, released=None):
        """Target media item + confounds in the same app: same artist / show, similar titles."""
        app = self.app(app_key) if app_key else self._media_app(kind)
        lib = self._lib(app["app_id"])
        item = {"media_id": self._media_id(), "title": title, "kind": kind}
        if artist:
            item["artist"] = artist
        if show:
            item["show"] = show
            item["released"] = released or (self.now.date() - dt.timedelta(days=self.rng.randint(1, 6))).isoformat()
        lib.append(item)
        made = []
        n_conf = n_confounds if n_confounds is not None else self.rng.randint(2, 4)
        words = title.split()
        for i in range(n_conf):
            if show:   # older episodes of the same show + another show
                t = self._title() if i else self._title()
                conf = {"media_id": self._media_id(), "title": t, "kind": kind, "show": show if i % 2 == 0 else self._show_name(),
                        "released": (dt.date.fromisoformat(item["released"]) - dt.timedelta(days=7 * (i + 1))).isoformat()}
            else:
                if words and i % 2 == 0 and len(words) >= 2:
                    t = self._in_split("media_title", lambda: " ".join(words[:-1] + [self.rng.choice(P.TITLE_NOUN)]))
                elif words and i % 3 == 1:
                    t = self._in_split("media_title", lambda: f"{self.rng.choice(P.TITLE_ADJ)} {words[-1]}")
                else:
                    t = self._title()
                if S.norm(t) == S.norm(title):
                    t = self._title()
                conf = {"media_id": self._media_id(), "title": t, "kind": kind}
                if artist:
                    conf["artist"] = artist if i % 2 == 0 else self._artist()
            lib.append(conf)
            made.append(conf["title"])
        self.rng.shuffle(lib)
        self.confounds.append({"kind": "media", "target": title, "confounds": made})
        return app, item

    def _show_name(self):
        return self._in_split("show", lambda: f"The {self.rng.choice(P.PODCAST_WORDS)} {self.rng.choice(P.PODCAST_NOUNS)}")

    def now_playing(self, kind="song", state="playing"):
        if not self.st["media"]["library"]:
            self.media(self._title(), kind=kind, artist=self._artist() if kind == "song" else None,
                       show=self._show_name() if kind == "podcast_episode" else None)
        app_id = next(iter(self.st["media"]["library"]))
        item = self.rng.choice(self.st["media"]["library"][app_id])
        self.st["media"]["now_playing"] = {"app_id": app_id, "media_id": item["media_id"], "state": state,
                                           "position_s": self.rng.randrange(20, 600), "device_id": None,
                                           "liked": None, "favorite": False}
        return item

    # ------------------------------------------------------------------ smart home
    def device(self, typ, room=None, name=None, state=None, aliases=None):
        """Target device + confounds: the same type in other rooms and another device in the same room."""
        room = room or self.rng.choice(P.ROOMS)
        name = name or self._device_name(typ, room)
        d = self._add_device(typ, room, name, state, aliases)
        made = []
        other_rooms = [r for r in P.ROOMS if r != room]
        self.rng.shuffle(other_rooms)
        if typ not in ("thermostat",):
            for r in other_rooms[: self.rng.randint(2, 3)]:
                made.append(self._add_device(typ, r, self._device_name(typ, r))["name"])
        other_types = [t for t in ("light", "speaker", "tv", "plug", "fan", "blinds") if t != typ]
        self.rng.shuffle(other_types)
        for t2 in other_types[: (2 if typ == "thermostat" else 1)]:
            made.append(self._add_device(t2, room, self._device_name(t2, room))["name"])
        self.confounds.append({"kind": "device", "target": name, "confounds": made})
        return d

    def _device_name(self, typ, room):
        word = {"light": self.rng.choice(["Light", "Lights", "Lamp"]), "speaker": "Speaker", "tv": "TV", "plug": "Plug",
                "fan": "Fan", "blinds": "Blinds", "lock": "Door", "thermostat": "Thermostat", "kettle": "Kettle",
                "oven": "Oven", "camera": "Camera", "doorbell": "Doorbell", "vacuum": "Vacuum"}[typ]
        return f"{room.title()} {word}" if typ not in ("thermostat",) else "Thermostat"

    def _default_state(self, typ):
        r = self.rng
        return {"light": lambda: {"on": (on := r.random() < 0.5), "level": r.choice([40, 60, 80, 100]) if on else 0},
                "thermostat": lambda: {"mode": (m := r.choice(["heat", "cool", "off"])), "setpoint": r.randint(66, 74),
                                       "current": r.randint(64, 76), "last_mode": m if m != "off" else "heat"},
                "lock": lambda: {"locked": r.random() < 0.5}, "tv": lambda: {"on": False, "channel": "", "volume": r.randint(8, 20)},
                "speaker": lambda: {"on": False, "volume": r.randint(3, 7)}, "plug": lambda: {"on": r.random() < 0.5},
                "fan": lambda: {"on": False, "speed": 0}, "blinds": lambda: {"open": r.random() < 0.5},
                "kettle": lambda: {"on": False}, "oven": lambda: {"on": False, "temperature": 0},
                "camera": lambda: {"on": True}, "doorbell": lambda: {"on": True}, "vacuum": lambda: {"on": False}}[typ]()

    def _add_device(self, typ, room, name, state=None, aliases=None):
        for d in self.st["smart_home"]:
            if S.norm(d["name"]) == S.norm(name):
                if state:
                    d["state"].update(state)
                return d
        d = {"device_id": self._id("smart_home", "d"), "name": name, "room": room, "type": typ,
             "state": {**self._default_state(typ), **(state or {})}, "aliases": list(aliases or [])}
        self.st["smart_home"].append(d)
        return d

    # ------------------------------------------------------------------ calendar
    def _past(self, max_days):
        t = self.now - dt.timedelta(minutes=self.rng.randrange(60, max_days * 24 * 60))  # deictic targets are < 60 min old
        return t.strftime("%Y-%m-%d %H:%M")

    def event(self, title, start=None, attendees=None, online=False, online_app=None, n_confounds=None):
        """Target event + confounds: another event with the same person at another time and / or a similar title."""
        start = start or self._future_slot()
        e = self._add_event(title, start, attendees or [], online, online_app)
        made = []
        n_conf = n_confounds if n_confounds is not None else self.rng.randint(2, 3)
        for i in range(n_conf + 3):
            if len(made) >= n_conf:
                break
            if attendees and i == 0:
                sim = self._similar_tokens(attendees[0].split()[0], self.first, 1) or [self.rng.choice(self.first)]
                other = f"{sim[0]} {self.rng.choice(self.last)}"
                t = re.sub(re.escape(attendees[0]), other, title) if attendees[0] in title else f"Meeting with {other}"
                made.append(self._add_event(t, self._future_slot(), [other], online, online_app)["title"])
            else:
                t = self.rng.choice(P.EVENT_TYPES)
                if S.norm(t) == S.norm(title):
                    continue
                made.append(self._add_event(t, self._future_slot(), [], self.rng.random() < 0.3, None)["title"])
        self.confounds.append({"kind": "event", "target": title, "confounds": made})
        return e

    def _future_slot(self):
        d = self.now.date() + dt.timedelta(days=self.rng.randint(0, 6))
        h = self.rng.randint(8, 18)
        start = dt.datetime(d.year, d.month, d.day, h, self.rng.choice([0, 15, 30, 45]))
        if start <= self.now + dt.timedelta(hours=4):   # keep the next few hours free for deictic "next event" targets
            start += dt.timedelta(days=1)
        return start.strftime("%Y-%m-%d %H:%M")

    def _add_event(self, title, start, attendees, online, online_app):
        e = {"event_id": self._id("calendar", "e"), "title": title, "start": start,
             "end": (dt.datetime.fromisoformat(start) + dt.timedelta(minutes=self.rng.choice([30, 60, 60, 90]))).strftime("%Y-%m-%d %H:%M"),
             "location": "", "attendees": list(attendees), "online": bool(online)}
        if online:
            e["online_app"] = online_app or self.rng.choice(["Zoom", "Microsoft Teams", "Google Meet"])
        self.st["calendar"].append(e)
        self.st["calendar"].sort(key=lambda x: x["start"])
        return e

    # ------------------------------------------------------------------ alarms / timers / reminders
    def alarm(self, time_hhmm, repeat=None, label="", n_confounds=None):
        a = self._add_alarm(time_hhmm, repeat or [], label)
        h, m = map(int, time_hhmm.split(":"))
        alts = [f"{(h + 12) % 24:02d}:{m:02d}", f"{(h + 1) % 24:02d}:{m:02d}", f"{h:02d}:{(m + 15) % 60:02d}",
                f"{(h - 1) % 24:02d}:{m:02d}"]
        self.rng.shuffle(alts)
        made = [self._add_alarm(t, self.rng.choice([[], list(S.WEEKDAYS[:5])]), "")["time"]
                for t in alts[: (n_confounds or self.rng.randint(2, 3))] if t != time_hhmm]
        self.confounds.append({"kind": "alarm", "target": time_hhmm, "confounds": made})
        return a

    def _add_alarm(self, t, repeat, label):
        for a in self.st["alarms"]:
            if a["time"] == t:
                return a
        a = {"alarm_id": self._id("alarms", "a"), "time": t, "day": None, "repeat": repeat, "label": label,
             "enabled": True}
        self.st["alarms"].append(a)
        self.st["alarms"].sort(key=lambda x: x["time"])
        return a

    # ------------------------------------------------------------------ lists / meds / places / files
    def list_(self, name, aliases=None, n_confounds=None):
        l = self._add_list(name, aliases or [])
        others = [x for x in P.LIST_NAMES if S.norm(x[0]) != S.norm(name)]
        self.rng.shuffle(others)
        made = [self._add_list(n, a)["name"] for n, a in others[: (n_confounds or self.rng.randint(2, 3))]]
        self.confounds.append({"kind": "list", "target": name, "confounds": made})
        return l

    def _add_list(self, name, aliases):
        for l in self.st["lists"]:
            if S.norm(l["name"]) == S.norm(name):
                return l
        items = self.rng.sample(["milk", "eggs", "bread", "coffee", "paper towels", "apples", "batteries", "tape",
                                 "rice", "dish soap", "socks", "sunscreen", "light bulbs"], self.rng.randint(0, 3))
        l = {"list_id": self._id("lists", "l"), "name": name, "aliases": list(aliases), "items": items}
        self.st["lists"].append(l)
        return l

    def drug(self, name, refills=None, n_confounds=None):
        m = self._add_drug(name, refills)
        pool = [d for d in P.drug_pool(self.split) if S.norm(d) != S.norm(name)]
        pool.sort(key=lambda d: (-P.similar(name, d), d))
        k = n_confounds or self.rng.randint(2, 3)
        made = [self._add_drug(d)["drug"] for d in pool[:k]]
        self.confounds.append({"kind": "drug", "target": name, "confounds": made})
        return m

    def _add_drug(self, name, refills=None):
        for m in self.st["medications"]:
            if S.norm(m["drug"]) == S.norm(name):
                return m
        m = {"med_id": self._id("medications", "x"), "drug": name,
             "dose": self.rng.choice(["5 mg", "10 mg", "20 mg", "25 mg", "50 mg", "100 mg", "500 mg", "1 tablet", "2 capsules"]),
             "times": sorted(self.rng.sample(["07:00", "08:00", "12:00", "18:00", "21:00"], self.rng.randint(0, 2))),
             "refills_left": refills if refills is not None else self.rng.randint(0, 4), "reminders": []}
        self.st["medications"].append(m)
        return m

    def place(self, name, address=None, aliases=None, n_confounds=None):
        p = self._add_place(name, address, aliases)
        others = [x for x in P.SAVED_PLACE_NAMES if S.norm(x) != S.norm(name)]
        # sound-alike saved places first (Mom's house / Grandma's house / Dad's house)
        others.sort(key=lambda x: -P.similar(x, name))
        k = n_confounds or self.rng.randint(2, 4)
        made = [self._add_place(n)["name"] for n in others[:2][:k]]
        rest = others[2:]
        self.rng.shuffle(rest)
        made += [self._add_place(n)["name"] for n in rest[: max(0, k - 2)]]
        self.confounds.append({"kind": "place", "target": name, "confounds": made})
        return p

    def _street(self):
        st = P.pool("street", [f"{l} {s}" for l in P.names()[1][::7] for s in P.STREET_SUFFIX], self.split)
        return f"{self.rng.randint(10, 9999)} {self.rng.choice(st)}"

    def _add_place(self, name, address=None, aliases=None):
        for p in self.st["saved_places"]:
            if S.norm(p["name"]) == S.norm(name):
                return p
        p = {"place_id": self._id("saved_places", "pl"), "name": name, "address": address or self._street(),
             "aliases": list(aliases or [])}
        self.st["saved_places"].append(p)
        return p

    def file(self, name, folder=None, n_confounds=None):
        """Target file + similar names: same topic with another number / extension, a sibling topic word."""
        folder = folder or ("Desktop" if self.st["device_type"] == "desktop" else self.rng.choice(["Downloads", "Documents"]))
        f = self._add_file(name, folder)
        base, ext = (name.rsplit(".", 1) + [""])[:2]
        cands = []
        m = re.search(r"(\d+)", base)
        if m:
            n = int(m.group(1))
            cands += [base.replace(m.group(1), str(n + d), 1) + "." + ext for d in (1, -1, 2) if n + d >= 0]
        kinds = P.topic_kinds(re.sub(r"\s*\d+$", "", base))
        other_ext = [e for e in kinds + ["pdf"] if e != ext]
        if other_ext:
            cands.append(f"{base}.{self.rng.choice(other_ext)}")
        cands.append(f"{base} (1).{ext}")
        if ext not in ("jpg", "png"):
            cands.append(f"{base} notes.{self.rng.choice(['txt', 'docx'])}")
            cands.append(f"{base} draft.{ext}")
        topics = P.pool("file_topic", P.FILE_TOPICS, self.split)
        sims = self._similar_tokens(base, topics, 3)
        cands += [f"{s}.{ext}" for s in sims if ext in P.topic_kinds(s) + ["pdf"]]
        self.rng.shuffle(cands)
        made = []
        for cn in cands:
            if len(made) >= (n_confounds or self.rng.randint(2, 4)):
                break
            if S.norm(cn) != S.norm(name) and not any(S.norm(f["name"]) == S.norm(cn) for f in self.st["files"]):
                made.append(self._add_file(cn, self.rng.choice([folder, folder, "Documents", "Downloads"]))["name"])
        self.confounds.append({"kind": "file", "target": name, "confounds": made})
        return f

    def _add_file(self, name, folder):
        for f in self.st["files"]:
            if S.norm(f["name"]) == S.norm(name):
                return f
        if folder not in self.st["folders"]:
            self.st["folders"].append(folder)
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else "txt"
        kind = ext if ext in S.FILE_KINDS else "txt"
        mod = self.now - dt.timedelta(minutes=self.rng.randrange(30, 60 * 24 * 40))
        f = {"file_id": self._id("files", "f"), "name": name, "folder": folder, "kind": kind,
             "modified": mod.strftime("%Y-%m-%dT%H:%M"), "size_kb": self.rng.randint(3, 3000)}
        self.st["files"].append(f)
        if folder == "Desktop" and self.st["device_type"] == "desktop":
            self.st["home_layout"]["desktop_icons"].append(f["file_id"])
        return f

    def window(self, app_key, title=None, focused=False, content="", file_name=None):
        a = self.app(app_key)
        if focused:
            for w in self.st["windows"]:
                w["focused"] = False
        w = {"window_id": self._id("windows", "w"), "app_id": a["app_id"], "title": title or a["name"],
             "focused": focused, "minimized": False, "content": content}
        if file_name:
            f = self._add_file(file_name, "Documents")
            w["file_id"] = f["file_id"]
        self.st["windows"].append(w)
        return w

    # ------------------------------------------------------------------ fillers
    def _fill(self):
        r, st = self.rng, self.st
        self._fill_apps()
        lo = 8
        while len(st["contacts"]) < r.randint(lo, 15):
            self._add_contact(self._fresh_name())
        contacts = st["contacts"]
        for _ in range(r.randint(2, 5)):
            c = r.choice(contacts)
            if c.get("phone"):
                st["recent_calls"].append({"call_id": self._id("recent_calls", "k"), "contact_id": c["contact_id"],
                                           "number": S.digits(c["phone"]), "direction": r.choice(S.CALL_DIRECTIONS),
                                           "time": self._past(6), "video": r.random() < 0.15})
        st["recent_calls"].sort(key=lambda x: x["time"], reverse=True)
        for c in r.sample(contacts, min(len(contacts), r.randint(2, 4))):
            if any(t["participants"] == [c["contact_id"]] and not t.get("name") for t in st["message_threads"]):
                continue
            st["message_threads"].append({"thread_id": self._id("message_threads", "t"), "name": None,
                                          "participants": [c["contact_id"]], "messages": [
                {"from": r.choice([c["contact_id"], "me"]), "text": r.choice(P.MESSAGE_TEXTS), "time": self._past(4),
                 "read": r.random() < 0.7}]})
        st["message_threads"].sort(key=lambda t: max(m["time"] for m in t["messages"]), reverse=True)
        for c in r.sample(contacts, min(len(contacts), r.randint(1, 4))):
            if c.get("email"):
                st["email_inbox"].append({"email_id": self._id("email_inbox", "m"), "from_name": c["name"],
                                          "from_email": c["email"], "subject": r.choice(P.FILE_TOPICS),
                                          "snippet": r.choice(P.MESSAGE_TEXTS) + "...", "time": self._past(5),
                                          "read": r.random() < 0.6})
        st["email_inbox"].sort(key=lambda x: x["time"], reverse=True)
        if len(st["calendar"]) < 3:
            for _ in range(r.randint(2, 4)):
                self._add_event(r.choice(P.EVENT_TYPES), self._future_slot(), [], r.random() < 0.3, None)
        if not st["alarms"] and r.random() < 0.7:
            for _ in range(r.randint(1, 3)):
                self._add_alarm(f"{r.randint(5, 9):02d}:{r.choice([0, 15, 30, 45]):02d}", r.choice([[], list(S.WEEKDAYS[:5])]), "")
        if not st["reminders"] and r.random() < 0.6:
            st["reminders"].append({"reminder_id": "r1", "text": r.choice(P.REMINDER_TEXTS), "time": self._future_slot()})
        if not st["lists"]:
            for n, a in r.sample(P.LIST_NAMES, r.randint(1, 3)):
                self._add_list(n, a)
        if not st["medications"] and r.random() < 0.6:
            for d in r.sample(P.drug_pool(self.split), r.randint(1, 3)):
                self._add_drug(d)
        if not st["saved_places"]:
            for n in r.sample(P.SAVED_PLACE_NAMES, r.randint(2, 4)):
                self._add_place(n)
        if st["device_type"] == "phone" and not st["smart_home"] and r.random() < 0.6:
            for t in r.sample(["light", "light", "thermostat", "lock", "tv", "speaker"], 3):
                room = r.choice(P.ROOMS)
                self._add_device(t, room, self._device_name(t, room))
        if not st["media"]["library"]:
            self.media(self._title(), "song", artist=self._artist(), n_confounds=r.randint(2, 4))
            self.confounds.pop()
        if not st["files"]:
            topics = P.pool("file_topic", P.FILE_TOPICS, self.split)
            for t in r.sample(topics, r.randint(2, 5) if st["device_type"] == "desktop" else r.randint(0, 2)):
                self._add_file(f"{t}.{r.choice(P.topic_kinds(t))}",
                               "Desktop" if st["device_type"] == "desktop" else "Downloads")
        st["settings"].update({"wifi": r.random() < 0.9, "bluetooth": r.random() < 0.6, "dark_mode": st["theme"] == "dark",
                               "brightness": r.randint(3, 8), "volume": r.randint(2, 8),
                               "do_not_disturb": r.random() < 0.15})
        if st["device_type"] == "phone" and r.random() < 0.6:
            th = st["message_threads"][0] if st["message_threads"] else None
            if th:
                m = th["messages"][-1]
                sender = next((c["name"] for c in contacts if c["contact_id"] == m["from"]), None)
                if sender:
                    msg_app = next((a for a in st["apps"] if a["logo_key"] in ("ios_messages", "google_messages")), None)
                    if msg_app:
                        st["notifications"].append({"notif_id": "n1", "app_id": msg_app["app_id"], "title": sender,
                                                    "text": m["text"], "time": m["time"]})

    def _layout(self):
        st, r = self.st, self.rng
        ids = [a["app_id"] for a in st["apps"]]
        if st["device_type"] == "phone":
            dock_keys = {"ios": ["ios_phone", "ios_messages", "ios_safari", "ios_music", "ios_mail", "ios_camera"],
                         "android": ["google_phone", "google_messages", "chrome", "android_camera", "gmail"]}[st["os_style"]]
            dock = [a["app_id"] for k in dock_keys for a in st["apps"] if a["logo_key"] == k][:4]
            rest = [i for i in ids if i not in dock]
            r.shuffle(rest)
            pages = [rest[i:i + 24] for i in range(0, len(rest), 24)] or [[]]
            st["home_layout"] = {"pages": pages, "dock": dock}
        else:
            prefer = ["windows_explorer", "macos_finder", "edge", "ios_safari", "chrome"]
            dock = [a["app_id"] for k in prefer for a in st["apps"] if a["logo_key"] == k]
            rest = [i for i in ids if i not in dock]
            r.shuffle(rest)
            st["home_layout"]["dock"] = (dock + rest)[: r.randint(8, 14)]
            # every app added as a target or confound must be visible somewhere: put the rest in the dock too
            for i in self._apps_added:
                if i not in st["home_layout"]["dock"]:
                    st["home_layout"]["dock"].append(i)

    def finish(self, screen: dict | None = None) -> dict:
        self._fill()
        self._layout()
        if screen:
            self.st["screen"] = screen
        errs = S.validate_state(self.st)
        if errs:
            raise ValueError(f"generated state invalid: {errs}")
        return self.st

    # ------------------------------------------------------------------ helpers for screens
    def app_id_of(self, *logo_keys):
        for k in logo_keys:
            for a in self.st["apps"]:
                if a["logo_key"] == k:
                    return a["app_id"]
        return None
