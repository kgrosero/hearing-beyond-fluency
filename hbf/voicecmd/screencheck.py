"""Target-on-screen check and fixer for VoiceCmd device states (rule: the target is always on screen among
confounds; voicecmd-images found send_message / compose_email screens without the recipient).

    python -m hbf.voicecmd.screencheck --manifest manifests/voicecmd/voicecmd_syn_test_v1.jsonl [--fix]

`problems(state, calls)` lists first-call targets the screen would not show. `fix(state, calls, item_id)` repairs a state
in place WITHOUT touching existing entities or the reference: it only adds entities (a message thread with the
recipient, an inbox email from the recipient, the same for 1-2 look-alike contacts so the target stays among
confounds) and points `screen.focus` at the target's list row (contact / thread / event id) so a long list scrolls to it.
The fixer uses its own rng (seeded by the item id), so plan generation draws are unchanged and utterances / ids stay
valid. With --fix the state files are rewritten and the manifest's meta.state_sha256 updated (manifest v1 is not
committed yet; after the first commit a fix means a new version).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
from pathlib import Path

from hbf.voicecmd import pools as P
from hbf.voicecmd import state as S

MSG_KEYS = {"ios_messages", "google_messages"}
MAIL_KEYS = {"ios_mail", "gmail", "ms_outlook", "windows_mail"}
CONTACT_KEYS = {"ios_contacts", "google_contacts"}
CAL_KEYS = {"ios_calendar", "google_calendar", "ms_outlook"}
CONTACTS_PER_SCREEN = 7    # contact rows that always fit on a phone screen (images render check, train: 7-9 on iOS, 8-10 on Android)


def _screen_key(st):
    aid = st["screen"].get("app")
    a = next((x for x in st["apps"] if x["app_id"] == aid), None)
    return a["logo_key"] if a else None


def _lookalikes(st, name, k=2):
    toks = set(S.norm(name).split())
    cands = [c for c in st["contacts"] if S.norm(c["name"]) != S.norm(name) and (toks & set(S.norm(c["name"]).split())
                                                                                 or P.similar(c["name"], name) >= 0.6)]
    return cands[:k]


def platform_apps(st: dict) -> list[str]:
    """Swap apps that do not exist on the state's OS (e.g. ios_clock on Android) for the platform's own app with the
    SAME display name (logo_key / category only; names, ids and references are untouched). Returns the swaps."""
    from hbf.voicecmd import catalog as C
    letter = C.OS_LETTER[st["os_style"]]
    installed = {a["logo_key"] for a in st["apps"]}
    out = []
    for a in st["apps"]:
        k = a["logo_key"]
        if k not in C.APPS or letter in C.APPS[k][2]:
            continue
        alt = next((x for x, v in C.APPS.items() if letter in v[2] and v[0] == a["name"] and x not in installed), None)
        if alt:
            out.append(f"{k}->{alt}")
            installed.discard(k)
            installed.add(alt)
            a["logo_key"], a["category"] = alt, C.APPS[alt][1]
    return out


def problems(st: dict, calls: list[dict]) -> list[str]:
    if not calls:
        return []
    c = calls[0]
    name, a = c.get("name"), c.get("arguments", {})
    key = _screen_key(st)
    out = []
    if name == "send_message" and key in MSG_KEYS:
        r = S.resolve_thread(st, a.get("name"))
        if r and r[0] == "contact" and not any(t["participants"] == [r[1]["contact_id"]] and not t.get("name")
                                               for t in st["message_threads"]):
            out.append("send_message: recipient has no thread on the threads screen")
    if name == "compose_email" and key in MAIL_KEYS:
        to = S.resolve_email(st, a.get("to"))
        if to and not any(e["from_email"].lower() == to for e in st["email_inbox"]):
            out.append("compose_email: recipient not in the inbox shown")
    if name == "play_media" and st["screen"].get("focus") == "library":
        r = S.resolve_media(st, a.get("title"), a.get("app"), a.get("artist"))
        if r and r[0] != st["screen"].get("app"):
            out.append("play_media: item is in another app's library")
    # long lists need a focus row, or the target may be below the fold (images render check, train 2026-11-28)
    if name in ("call_contact", "send_message") and key in CONTACT_KEYS and len(st["contacts"]) > CONTACTS_PER_SCREEN \
            and st["screen"].get("focus") is None:
        out.append(f"risk: {name}: {len(st['contacts'])} contacts without screen.focus (the target may be below the fold)")
    if name in ("open_app", "close_app") and st["device_type"] == "phone" and st["screen"].get("view") == "home" \
            and st["screen"].get("focus") is None:
        app = S.resolve_app(st, a.get("app"))
        lay = st["home_layout"]
        if app and app["app_id"] not in (lay["pages"][0] if lay.get("pages") else []) and app["app_id"] not in lay.get("dock", []):
            out.append(f"risk: {name}: app is not on the first home page and screen.focus is null")
    return out


def fix(st: dict, calls: list[dict], item_id: str) -> list[str]:
    """Repair in place; returns the list of repairs made."""
    rng = random.Random(f"screenfix|{item_id}")
    now = S.now_of(st)
    done = []
    if not calls:
        return done
    c = calls[0]
    name, a = c["name"], c["arguments"]
    key = _screen_key(st)

    def tid():
        ids = {t["thread_id"] for t in st["message_threads"]}
        n = len(ids) + 1
        while f"t{n}" in ids:
            n += 1
        return f"t{n}"

    def mid():
        ids = {e["email_id"] for e in st["email_inbox"]}
        n = len(ids) + 1
        while f"m{n}" in ids:
            n += 1
        return f"m{n}"

    def past(lo, hi):
        return (now - dt.timedelta(minutes=rng.randint(lo, hi))).strftime("%Y-%m-%d %H:%M")

    if name == "send_message" and key in MSG_KEYS:
        r = S.resolve_thread(st, a["name"])
        if r and r[0] == "contact":
            people = [r[1]] + _lookalikes(st, r[1]["name"])
            for p in people:
                if not any(t["participants"] == [p["contact_id"]] and not t.get("name") for t in st["message_threads"]):
                    st["message_threads"].append({"thread_id": tid(), "name": None, "participants": [p["contact_id"]],
                                                  "messages": [{"from": rng.choice([p["contact_id"], "me"]),
                                                                "text": rng.choice(P.MESSAGE_TEXTS), "time": past(120, 6000),
                                                                "read": True}]})
            st["message_threads"].sort(key=lambda t: max(m["time"] for m in t["messages"]), reverse=True)
            th = next(t for t in st["message_threads"] if t["participants"] == [r[1]["contact_id"]] and not t.get("name"))
            st["screen"]["focus"] = st["screen"].get("focus") or None
            done.append(f"threads for {', '.join(p['name'] for p in people)}")
            if len(st["message_threads"]) > 7:
                st["screen"]["focus"] = th["thread_id"]
    if name == "compose_email" and key in MAIL_KEYS:
        to = S.resolve_email(st, a["to"])
        tgt = next((x for x in st["contacts"] if (x.get("email") or "").lower() == to), None)
        if to and not any(e["from_email"].lower() == to for e in st["email_inbox"]):
            people = ([tgt] if tgt else []) + (_lookalikes(st, tgt["name"]) if tgt else [])
            newest = max((e["time"] for e in st["email_inbox"]), default=None)
            for p in people:
                if not p.get("email"):
                    continue
                if any(e["from_email"].lower() == p["email"].lower() for e in st["email_inbox"]):
                    continue
                t = past(100, 2000)
                if newest and t >= newest:   # never become the newest email (deictic "latest email" items)
                    t = (dt.datetime.fromisoformat(newest) - dt.timedelta(minutes=rng.randint(5, 60))).strftime("%Y-%m-%d %H:%M")
                topic = rng.choice(P.FILE_TOPICS)
                st["email_inbox"].append({"email_id": mid(), "from_name": p["name"], "from_email": p["email"],
                                          "subject": topic, "snippet": rng.choice(P.EMAIL_BODIES).format(t=topic.lower()) + "...",
                                          "time": t, "read": rng.random() < 0.6})
            st["email_inbox"].sort(key=lambda e: e["time"], reverse=True)
            done.append(f"inbox emails from {', '.join(p['name'] for p in people)}")
    if name in ("open_app", "close_app") and st["device_type"] == "phone" and st["screen"].get("view") == "home" \
            and st["screen"].get("focus") is None:
        app = S.resolve_app(st, a.get("app"))
        lay = st["home_layout"]
        if app and app["app_id"] not in (lay["pages"][0] if lay.get("pages") else []) and app["app_id"] not in lay.get("dock", []):
            st["screen"]["focus"] = app["app_id"]     # the renderer opens the home page that holds the app
            done.append("focus app (home page)")
    if name == "call_contact" and key in CONTACT_KEYS and len(st["contacts"]) > CONTACTS_PER_SCREEN \
            and st["screen"].get("focus") is None:
        r = S.resolve_contact(st, a["name"])
        if r and r[0] == "contact":
            st["screen"]["focus"] = r[1]["contact_id"]
            done.append("focus contact")
    if name in ("join_meeting", "cancel_event", "reschedule_event") and key in CAL_KEYS:
        e = S.resolve_event(st, a.get("name") or a.get("title"), a.get("time") if name == "cancel_event" else None)
        if e and st["screen"].get("focus") is None:
            st["screen"]["focus"] = e["event_id"]
            done.append("focus event")
    if name == "play_media" and st["screen"].get("focus") == "library":
        r = S.resolve_media(st, a.get("title"), a.get("app"), a.get("artist"))
        if r and r[0] != st["screen"].get("app"):
            st["screen"]["app"] = r[0]
            done.append("library app")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--platform-apps", action="store_true", help="also swap apps missing on the OS (same display name)")
    ap.add_argument("--only", help="fix only the item ids listed in this file (first column; tsv header allowed)")
    ap.add_argument("--verbose", action="store_true", help="print each item with a problem")
    args = ap.parse_args(argv)
    from hbf.voicecmd import simulator as SIM
    only = None
    if args.only:
        only = {l.split("\t")[0].strip() for l in open(args.only) if l.strip() and not l.startswith("item_id")}
    for mpath in args.manifest:
        recs = [json.loads(l) for l in open(mpath)]
        n_bad, fixed, changed = 0, [], False
        for r in recs:
            sp = Path(r["meta"]["state_path"])
            st = json.loads(sp.read_text())
            calls = r["reference"]["calls"]
            pr = problems(st, calls)
            n_bad += bool(pr)
            if args.verbose and pr:
                print(f"  ! {r['item_id']}: {pr}")
            if args.fix and (only is None or r["item_id"] in only):
                before = json.dumps(st, sort_keys=True)
                rep = fix(st, calls, r["item_id"])
                if args.platform_apps:
                    rep += platform_apps(st)
                if json.dumps(st, sort_keys=True) != before:
                    assert not S.validate_state(st), (r["item_id"], S.validate_state(st))
                    _, res = SIM.run_calls(st, calls)
                    assert all(x["ok"] for x in res), (r["item_id"], res)
                    assert not problems(st, calls), (r["item_id"], problems(st, calls))
                    blob = json.dumps(st, ensure_ascii=False, indent=1)
                    sp.write_text(blob)
                    r["meta"]["state_sha256"] = hashlib.sha256(blob.encode()).hexdigest()
                    fixed.append((r["item_id"], rep))
                    changed = True
        print(f"{mpath}: {len(recs)} items, {n_bad} with the target off screen or at risk (long list / later page "
              f"without focus)" +
              (f"; fixed / refocused {len(fixed)}" if args.fix else ""))
        for iid, rep in fixed:
            print(f"  {iid}: {'; '.join(rep)}")
        if changed:
            with open(mpath, "w") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
