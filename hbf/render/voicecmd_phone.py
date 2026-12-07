"""Phone screen templates (iOS-like and Android-like) for the VoiceCmd screenshots.

Each builder takes (vm, look, opts) and returns (html, shown) where `shown` lists the entities drawn on screen by
kind ({"contacts": [...names], "apps": [...]}). The renderer uses `shown` to check that the reference entity is
visible and to count the candidates (picture-only chance level). Builders never know the target: they draw the state
in its own order (alphabetical for contacts, newest first for logs, by start for events, library order for media).
"""
from __future__ import annotations

import datetime as dt
import random

from hbf.render.voicecmd_ui import (Look, art, avatar, esc, ext_of, file_icon, fmt_time, home_indicator, logo_src,
                                    page, status_bar)

# ----------------------------------------------------------------------------------------------- helpers
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
       "December"]


def pdt(s: str) -> dt.datetime:
    return dt.datetime.strptime(s.replace("T", " ")[:16], "%Y-%m-%d %H:%M")


def rel_day(t: dt.datetime, now: dt.datetime, look: Look, style: str = "ios") -> str:
    """Log timestamps as phones print them: today -> time, yesterday, weekday within a week, else a short date."""
    d = (now.date() - t.date()).days
    if d <= 0:
        return fmt_time(t.strftime("%H:%M"), look.clock24, ampm=not look.clock24)
    if d == 1:
        return "Yesterday"
    if d < 7:
        return WD[t.weekday()] if style == "ios" else WD[t.weekday()][:3]
    return f"{t.month}/{t.day}/{t.strftime('%y')}" if style == "ios" else f"{MON[t.month - 1][:3]} {t.day}"


def hhmm(t: dt.datetime, look: Look, ampm: bool = True) -> str:
    return fmt_time(t.strftime("%H:%M"), look.clock24, ampm=ampm and not look.clock24)


def window(items: list, n: int, focus_idx: int | None, rng: random.Random) -> list:
    """A screenful of a long list: from the top, or around the focus entity (scroll position varied by seed)."""
    if len(items) <= n:
        return items
    if focus_idx is None:
        return items[:n]
    start = max(0, min(len(items) - n, focus_idx - rng.randint(1, n - 2)))
    return items[start:start + n]


def nav_title_ios(title: str, look: Look, left: str = "", right: str = "", large: bool = True, search: bool = True) -> str:
    acc = look.accent
    mid = (f'<div style="position:absolute;left:0;right:0;text-align:center;color:var(--fg);font-weight:600;pointer-events:none">{esc(title) if "&" not in title else title}</div>'
           if title and not large else "")
    top = (f'<div class="row" style="height:44px;padding:0 16px;justify-content:space-between;color:{acc};font-size:17px;position:relative">'
           f'{mid}<div>{left}</div><div>{right}</div></div>')
    big = f'<div style="font-size:34px;font-weight:700;letter-spacing:.2px;padding:2px 16px 8px">{esc(title)}</div>' if large else ""
    srch = ('<div style="margin:0 16px 10px;height:36px;border-radius:10px;background:var(--search);display:flex;'
            'align-items:center;padding:0 8px;color:var(--fg2);font-size:17px"><span class="ms" style="font-size:20px">'
            'search</span>&nbsp;Search<span style="flex:1"></span><span class="ms" style="font-size:20px">mic</span></div>'
            if search else "")
    return f'<div style="padding-top:50px">{top}{big}{srch}</div>'


IOS_EXTRA = """
body{--search:#eeeef0} body.dark{--search:#1c1c1e}
.lst{padding-left:16px}
.it{display:flex;align-items:center;min-height:calc(44px*var(--rh));border-bottom:.5px solid var(--sep);padding-right:16px}
.hdr{font-size:15px;font-weight:600;color:var(--fg2);padding:6px 16px 4px;background:var(--grouped)}
.tabbar{position:absolute;bottom:0;left:0;right:0;height:84px;border-top:.5px solid var(--sep);background:var(--tabbg);
display:flex;justify-content:space-around;padding-top:7px;font-size:10px;color:#999;z-index:40}
body{--tabbg:rgba(249,249,249,.94)} body.dark{--tabbg:rgba(22,22,22,.94)}
.tab{display:flex;flex-direction:column;align-items:center;gap:2px;width:70px}
.tab .ms{font-size:27px}
.tab.on{color:var(--accent)}
.grp{background:var(--card);border-radius:10px;margin:0 16px 22px;overflow:hidden}
.grp .it{padding-left:16px;margin-left:0}
.gwrap{background:var(--grouped);position:absolute;inset:0}
.fab{position:absolute;right:16px;bottom:96px;height:56px;min-width:56px;border-radius:16px;background:var(--fabbg);
display:flex;align-items:center;justify-content:center;gap:10px;padding:0 18px;font-weight:500;color:var(--fabfg);
box-shadow:0 3px 6px rgba(0,0,0,.18);z-index:41}
body{--fabbg:#d3e3fd;--fabfg:#041e49} body.dark{--fabbg:#004a77;--fabfg:#c2e7ff}
"""

AND_EXTRA = """
.top{padding:44px 16px 8px}
.srch{height:56px;border-radius:28px;background:var(--srch);display:flex;align-items:center;padding:0 18px;gap:14px;
color:var(--fg2);font-size:16px}
body{--srch:#e9edf6} body.dark{--srch:#2a2c31}
.it{display:flex;align-items:center;min-height:calc(64px*var(--rh));padding:0 20px;gap:16px}
.hdr{font-size:14px;font-weight:500;color:var(--accent);padding:14px 20px 6px}
.fab{position:absolute;right:16px;bottom:96px;height:56px;min-width:56px;border-radius:16px;background:var(--fabbg);
display:flex;align-items:center;justify-content:center;gap:10px;padding:0 18px;font-weight:500;color:var(--fabfg);
box-shadow:0 3px 6px rgba(0,0,0,.18);z-index:41}
body{--fabbg:#d3e3fd;--fabfg:#041e49} body.dark{--fabbg:#004a77;--fabfg:#c2e7ff}
.navbar{position:absolute;bottom:0;left:0;right:0;height:80px;background:var(--navbg);display:flex;
justify-content:space-around;padding-top:12px;font-size:12px;font-weight:500;color:var(--fg2);z-index:40}
body{--navbg:#f0f3fa} body.dark{--navbg:#1d2024}
.nv{display:flex;flex-direction:column;align-items:center;gap:4px;width:80px}
.nv .pill{width:64px;height:32px;border-radius:16px;display:flex;align-items:center;justify-content:center}
.nv .ms{font-size:24px}
.nv.on{color:var(--fg)} .nv.on .pill{background:var(--pillbg)}
body{--pillbg:#d3e3fd} body.dark{--pillbg:#004a77}
"""


def ios_tabbar(tabs: list[tuple[str, str]], on: int) -> str:
    return '<div class="tabbar">' + "".join(
        f'<div class="tab{" on" if i == on else ""}"><span class="ms{" msf" if i == on else ""}">{ic}</span>{esc(t)}</div>'
        for i, (ic, t) in enumerate(tabs)) + "</div>"


def and_navbar(tabs: list[tuple[str, str]], on: int) -> str:
    return '<div class="navbar">' + "".join(
        f'<div class="nv{" on" if i == on else ""}"><div class="pill"><span class="ms{" msf" if i == on else ""}">{ic}'
        f'</span></div>{esc(t)}</div>' for i, (ic, t) in enumerate(tabs)) + "</div>"


def wrap(look: Look, vm: dict, inner: str, on_wall: bool = False, extra_css: str = "", dark_ind: bool | None = None) -> str:
    css = (IOS_EXTRA if look.os == "ios" else AND_EXTRA) + extra_css
    sb = status_bar(look, vm["now_hhmm"], on_wall=on_wall, wifi=vm["settings"].get("wifi", True)
                    and not vm["settings"].get("airplane_mode"))
    ind = home_indicator(look, look.wall_dark if on_wall else look.dark) if dark_ind is None else home_indicator(look, dark_ind)
    return page(look, sb + inner + ind, css)


# ----------------------------------------------------------------------------------------------- home screen
def widget(kind: str, vm: dict, look: Look, w: int, h: int) -> str:
    rng = look.rng
    base = (f"width:{w}px;height:{h}px;border-radius:22px;padding:14px;overflow:hidden;position:relative;"
            f"box-shadow:0 2px 10px rgba(0,0,0,.12);")
    now = vm["now"]
    if kind == "weather":
        t = rng.randint(28, 88)
        cond = rng.choice([("Partly Cloudy", "partly_cloudy_day"), ("Sunny", "sunny"), ("Cloudy", "cloud"),
                           ("Rain", "rainy"), ("Clear", "clear_day")])
        return (f'<div style="{base}background:linear-gradient(180deg,#3a7bd5,#6aa5e8);color:#fff">'
                f'<div style="font-size:15px;font-weight:600">{esc(vm["city"])} <span class="ms msf" style="font-size:12px">near_me</span></div>'
                f'<div style="font-size:44px;font-weight:300;line-height:1.1">{t}°</div>'
                f'<div style="position:absolute;left:14px;bottom:12px;font-size:13px;font-weight:500">'
                f'<span class="ms msf" style="font-size:18px">{cond[1]}</span><br>{cond[0]}<br>H:{t + rng.randint(3, 9)}° L:{t - rng.randint(5, 14)}°</div></div>')
    if kind == "calendar":
        evs = [e for e in vm["events"] if pdt(e["start"]).date() >= now.date()][:2]
        items = "".join(f'<div style="border-left:3px solid {c};padding-left:6px;margin-top:6px;font-size:12px;line-height:1.25">'
                        f'<div style="font-weight:600" class="ell">{esc(e["title"])}</div><div style="color:#8a8a8e">'
                        f'{esc(rel_day(pdt(e["start"]), now, look) if pdt(e["start"]).date() != now.date() else hhmm(pdt(e["start"]), look))}</div></div>'
                        for e, c in zip(evs, ["#ff3b30", "#5856d6"]))
        bg = "#1c1c1e" if look.dark else "#fff"
        fg = "#fff" if look.dark else "#000"
        return (f'<div style="{base}background:{bg};color:{fg}"><div style="color:#ff3b30;font-size:12px;font-weight:600;'
                f'text-transform:uppercase">{WD[now.weekday()]}</div><div style="font-size:34px;font-weight:300;line-height:1">{now.day}</div>'
                f'{items or "<div style=font-size:12px;color:#8a8a8e;margin-top:8px>No events today</div>"}</div>')
    if kind == "battery":
        bg = "#1c1c1e" if look.dark else "#fff"
        fg = "#fff" if look.dark else "#000"
        b = look.battery
        return (f'<div style="{base}background:{bg};color:{fg};display:flex;align-items:center;justify-content:center;flex-direction:column">'
                f'<div style="width:86px;height:86px;border-radius:50%;background:conic-gradient(#34c759 {b * 3.6}deg,#e5e5ea 0);'
                f'display:flex;align-items:center;justify-content:center"><div style="width:72px;height:72px;border-radius:50%;'
                f'background:{bg};display:flex;align-items:center;justify-content:center"><span class="ms msf" style="font-size:30px">'
                f'smartphone</span></div></div><div style="font-size:20px;font-weight:600;margin-top:8px">{b}%</div></div>')
    # clock
    bg = "#1c1c1e" if look.dark else "#fff"
    hh, mm = now.hour % 12, now.minute
    ticks = "".join(f'<div style="position:absolute;left:50%;top:6%;width:2px;height:7%;background:#999;transform-origin:50% 630%;'
                    f'transform:translateX(-50%) rotate({i * 30}deg)"></div>' for i in range(12))
    return (f'<div style="{base}background:{bg};display:flex;align-items:center;justify-content:center">'
            f'<div style="position:relative;width:{min(w, h) - 30}px;height:{min(w, h) - 30}px;border-radius:50%">{ticks}'
            f'<div style="position:absolute;left:50%;top:50%;width:4px;height:28%;background:{"#fff" if look.dark else "#000"};'
            f'border-radius:2px;transform-origin:50% 0;transform:translateX(-50%) rotate({180 + hh * 30 + mm / 2}deg)"></div>'
            f'<div style="position:absolute;left:50%;top:50%;width:3px;height:40%;background:{"#fff" if look.dark else "#000"};'
            f'border-radius:2px;transform-origin:50% 0;transform:translateX(-50%) rotate({180 + mm * 6}deg)"></div>'
            f'<div style="position:absolute;left:50%;top:50%;width:8px;height:8px;margin:-4px;border-radius:50%;background:#ff9500"></div>'
            f'</div></div>')


def home(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    rng = look.rng
    pages = vm["pages"] or [[a["app_id"] for a in vm["apps"]]]
    pi = 0
    if vm["focus"]:
        for i, p in enumerate(pages):
            if vm["focus"] in p:
                pi = i
    apps = [vm["app_by_id"][a] for a in pages[pi] if a in vm["app_by_id"]]
    dock = [vm["app_by_id"][a] for a in vm["dock"] if a in vm["app_by_id"]]
    ios = look.os == "ios"
    W = look.width
    # iOS: 4 x 6 grid; Android: 4 x 6, or 5 x 5 when the page fits (every app of the page is drawn)
    cols = 4 if ios or len(apps) > 25 or rng.random() < 0.6 else 5
    rows_avail = 6 if cols == 4 else 5
    slots = cols * rows_avail
    wid_kind = None
    if len(apps) <= slots - (4 if cols == 4 else 6) and rng.random() < 0.6:
        wid_kind = rng.choice(["weather", "calendar", "clock", "battery"])
    icon = 62 if ios else (56 if cols == 4 else 50)
    pad = 24 if ios else 18
    cw = (W - 2 * pad) / cols
    top0 = 66 if ios else 120
    bottom_reserved = 200 if ios else 190
    rh = min(92 if ios else 96, (look.height - top0 - bottom_reserved) / rows_avail)
    style = "ios" if ios else "android"
    lab_col = "#fff" if look.wall_dark else "#111"
    shadow = "0 1px 2px rgba(0,0,0,.45)" if look.wall_dark else "none"
    cells = []
    occupied = set()
    if wid_kind:
        wside = 2 if cols == 4 else 3
        wx = 0 if rng.random() < 0.6 else cols - wside
        for r in range(2):
            for c in range(wx, wx + wside):
                occupied.add((r, c))
        ww = int(cw * wside - (cw - icon))
        cells.append(f'<div style="position:absolute;left:{pad + wx * cw + (cw - icon) / 2:.0f}px;top:{top0}px">'
                     f'{widget(wid_kind, vm, look, ww, int(rh * 2 - 22))}</div>')
    badges = vm["badges"]
    k = 0
    shown = []
    for r in range(rows_avail):
        for c in range(cols):
            if (r, c) in occupied or k >= len(apps):
                continue
            a = apps[k]
            k += 1
            shown.append(a["name"])
            x = pad + c * cw + (cw - icon) / 2
            y = top0 + r * rh
            b = badges.get(a["app_id"])
            badge = f'<div class="badge">{b}</div>' if b else ""
            cells.append(f'<div style="position:absolute;left:{x:.0f}px;top:{y}px;width:{icon}px">'
                         f'<div style="position:relative;width:{icon}px;height:{icon}px"><img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, style, 180 if ios else 192)}" '
                         f'style="width:{icon}px;height:{icon}px;display:block">{badge}</div>'
                         f'<div style="position:absolute;left:-14px;right:-14px;text-align:center;margin-top:5px;font-size:{12 if ios else 12.5}px;'
                         f'color:{lab_col};text-shadow:{shadow};white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{esc(a["name"])}</div></div>')
    # dock
    H = look.height
    if ios:
        dk = "".join(f'<div style="position:relative"><img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "ios", 180)}" style="width:{icon}px;height:{icon}px;display:block">'
                     f'{"<div class=badge>%s</div>" % badges[a["app_id"]] if badges.get(a["app_id"]) else ""}</div>' for a in dock[:4])
        shown += [a["name"] for a in dock[:4]]
        dots = ("".join(f'<div style="width:7px;height:7px;border-radius:50%;background:{lab_col};opacity:{1 if i == pi else .4}"></div>'
                        for i in range(len(pages))))
        mid = (f'<div style="position:absolute;left:50%;bottom:120px;transform:translateX(-50%);height:30px;padding:0 14px;'
               f'border-radius:15px;background:rgba(120,120,128,.32);backdrop-filter:blur(20px);color:{lab_col};font-size:13px;'
               f'display:flex;align-items:center;gap:4px"><span class="ms" style="font-size:16px">search</span>Search</div>'
               if rng.random() < 0.6 else
               f'<div style="position:absolute;left:50%;bottom:128px;transform:translateX(-50%);display:flex;gap:8px">{dots}</div>')
        dock_html = (f'<div style="position:absolute;left:12px;right:12px;bottom:12px;height:94px;border-radius:32px;'
                     f'background:rgba(255,255,255,{.22 if look.wall_dark else .35});backdrop-filter:blur(30px) saturate(1.6);'
                     f'display:flex;justify-content:space-around;align-items:center;padding:0 10px">{dk}</div>{mid}')
    else:
        dk = "".join(f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "android", 192)}" style="width:{icon}px;height:{icon}px">' for a in dock[:5])
        shown += [a["name"] for a in dock[:5]]
        glance = (f'<div style="position:absolute;left:{pad + 6}px;top:48px;color:{lab_col};text-shadow:{shadow}">'
                  f'<div style="font-size:22px;font-weight:400">{WD[vm["now"].weekday()][:3]}, {MON[vm["now"].month - 1][:3]} {vm["now"].day}'
                  f'&nbsp;&nbsp;<span class="ms msf" style="font-size:20px">partly_cloudy_day</span> {rng.randint(30, 85)}°F</div></div>')
        srch = (f'<div style="position:absolute;left:{pad}px;right:{pad}px;bottom:34px;height:52px;border-radius:26px;'
                f'background:{"#303134" if look.dark else "rgba(255,255,255,.92)"};display:flex;align-items:center;padding:0 16px;gap:12px">'
                f'<b style="font-size:22px;font-family:roboto;color:#4285F4">G</b><span style="flex:1"></span>'
                f'<span class="ms" style="color:#4285F4;font-size:24px">mic</span><span class="ms" style="color:#34A853;font-size:24px">photo_camera</span></div>')
        dock_html = (glance + f'<div style="position:absolute;left:{pad}px;right:{pad}px;bottom:100px;display:flex;'
                     f'justify-content:space-around">{dk}</div>{srch}')
    body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper}"></div>' + "".join(cells) + dock_html)
    return wrap(look, vm, body, on_wall=True), {"apps": shown}


def app_library(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """iOS App Library list view / Android app drawer: every installed app, alphabetical."""
    apps = sorted(vm["apps"], key=lambda a: a["name"].lower())
    ios = look.os == "ios"
    rng = look.rng
    focus_idx = next((i for i, a in enumerate(apps) if a["app_id"] == vm["focus"]), None)
    if ios:
        n = int((look.height - 140) / (52 * look.density))
        vis = window(apps, n, focus_idx, rng)
        rows, last = [], None
        for a in vis:
            L = a["name"][0].upper()
            if L != last:
                rows.append(f'<div style="font-size:13px;font-weight:600;color:var(--fg2);padding:6px 20px 2px">{esc(L if L.isalpha() else "#")}</div>')
                last = L
            rows.append(f'<div class="row" style="height:calc(46px*var(--rh));padding:0 20px;gap:12px"><img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "ios", 120)}" '
                        f'style="width:36px;height:36px"><div style="font-size:17px">{esc(a["name"])}</div></div>')
        body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:blur(30px) brightness(.6)"></div>'
                f'<div style="position:absolute;inset:0;background:{"rgba(0,0,0,.55)" if look.dark else "rgba(255,255,255,.72)"}"></div>'
                f'<div style="position:relative;padding-top:58px"><div class="row" style="margin:0 16px 8px;gap:10px"><div class="row" style="flex:1;height:38px;border-radius:12px;'
                f'background:rgba(120,120,128,.24);padding:0 10px;gap:6px;color:var(--fg2)"><span class="ms" style="font-size:20px">search</span>'
                f'App Library</div><div style="color:var(--accent);font-size:17px">Cancel</div></div>{"".join(rows)}</div>')
        return wrap(look, vm, body), {"apps": [a["name"] for a in vis]}
    cols = 4 if look.width < 400 else 5
    icon = 54
    per_row_h = 104
    n = cols * int((look.height - 170) / per_row_h)
    vis = window(apps, n, focus_idx, rng)
    if focus_idx is not None and len(apps) > n:
        s = apps.index(vis[0])
        vis = apps[s - s % cols: s - s % cols + n]
    cw = look.width / cols
    cells = "".join(f'<div style="width:{cw:.1f}px;height:{per_row_h}px;display:flex;flex-direction:column;align-items:center">'
                    f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "android", 192)}" style="width:{icon}px;height:{icon}px">'
                    f'<div class="ell" style="width:{cw - 6:.0f}px;text-align:center;font-size:13px;margin-top:6px">{esc(a["name"])}</div></div>'
                    for a in vis)
    body = (f'<div style="position:absolute;inset:0;background:var(--grouped)"></div><div style="position:relative;padding-top:48px">'
            f'<div class="srch" style="margin:4px 16px 18px"><span class="ms">search</span>Search apps<span style="flex:1"></span>'
            f'<span class="ms">more_vert</span></div><div style="display:flex;flex-wrap:wrap">{cells}</div></div>')
    return wrap(look, vm, body), {"apps": [a["name"] for a in vis]}


def app_switcher(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Recent apps as a vertical deck of cards (each card's title bar shows the app's logo and name, so every open
    app is identifiable); the most recent card is at the bottom, in front."""
    wins = [w for w in (vm["windows"] or []) if vm["app_by_id"].get(w["app_id"])][:5]
    rng = look.rng
    W, H = look.width, look.height
    n = max(1, len(wins))
    cw = int(W * 0.86)
    top0, bottom = 90, H - 120
    ch = int((bottom - top0) * 0.62)
    step = (bottom - top0 - ch) / max(1, n - 1) if n > 1 else 0
    cards, shown = [], []
    for i, w in enumerate(wins):
        a = vm["app_by_id"][w["app_id"]]
        shown.append(a["name"])
        lines = "".join(f'<div style="height:10px;border-radius:5px;background:{"#3a3a3c" if look.dark else "#e5e5ea"};'
                        f'width:{rng.randint(40, 92)}%;margin:12px 16px"></div>' for _ in range(rng.randint(6, 12)))
        cards.append(f'<div style="position:absolute;left:{(W - cw) // 2}px;top:{top0 + i * step:.0f}px;width:{cw}px;height:{ch}px;z-index:{i + 1};'
                     f'border-radius:{26 if look.os == "ios" else 22}px;background:var(--bg);overflow:hidden;box-shadow:0 -6px 24px rgba(0,0,0,.45)">'
                     f'<div class="row" style="gap:10px;height:52px;padding:0 14px;background:var(--grouped);border-bottom:1px solid var(--sep)">'
                     f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "ios" if look.os == "ios" else "android", 120 if look.os == "ios" else 96)}" style="width:32px;height:32px">'
                     f'<div style="font-size:16px;font-weight:600">{esc(a["name"])}</div><span style="flex:1"></span><span class="ms sec">close</span></div>'
                     f'<div style="font-size:20px;font-weight:700;margin:10px 16px 0">{esc(w.get("title") or a["name"])}</div>{lines}</div>')
    body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:blur(24px) brightness(.55)"></div>' + "".join(cards)
            + '<div style="position:absolute;bottom:56px;left:0;right:0;text-align:center"><span style="padding:9px 18px;border-radius:20px;'
            'background:rgba(255,255,255,.85);color:#111;font-size:14px">Clear all</span></div>')
    return wrap(look, vm, body, on_wall=True, dark_ind=True), {"apps": shown}


# ----------------------------------------------------------------------------------------------- lock screen
def lock(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    now = vm["now"]
    ios = look.os == "ios"
    col = "#fff" if look.wall_dark else "#111"
    date = f"{WD[now.weekday()]}, {MON[now.month - 1]} {now.day}"
    t = fmt_time(now.strftime("%H:%M"), look.clock24)
    notes = []
    shown = []
    for n in vm["notifications"][:4]:
        a = vm["app_by_id"].get(n.get("app_id"))
        shown.append(n.get("title", ""))
        ago = (now - pdt(n["time"])).total_seconds() / 60
        when = "now" if ago < 1 else f"{int(ago)}m ago" if ago < 60 else f"{int(ago // 60)}h ago" if ago < 1440 else rel_day(pdt(n["time"]), now, look)
        ic = logo_src(a["logo_key"], a["name"], look.os, "ios" if ios else "android", 120 if ios else 96) if a else ""
        notes.append(f'<div class="row" style="align-items:flex-start;gap:10px;margin:0 10px 8px;padding:12px 14px;border-radius:{22 if ios else 26}px;'
                     f'background:{"rgba(40,40,40,.55)" if look.wall_dark else "rgba(255,255,255,.6)"};backdrop-filter:blur(20px);color:{col}">'
                     f'{"<img src=%s style=width:36px;height:36px;border-radius:9px>" % ic if ic else ""}'
                     f'<div class="grow"><div class="row"><b class="grow ell" style="font-size:15px">{esc(n.get("title", ""))}</b>'
                     f'<span style="font-size:13px;opacity:.7">{esc(when)}</span></div>'
                     f'<div style="font-size:15px;line-height:1.3">{esc(n.get("text", ""))}</div></div></div>')
    if ios:
        clock = (f'<div style="position:absolute;top:70px;left:0;right:0;text-align:center;color:{col}">'
                 f'<div style="font-size:21px;font-weight:600">{esc(date)}</div>'
                 f'<div style="font-size:96px;font-weight:700;letter-spacing:-2px;line-height:1">{t}</div></div>')
        bottom = (f'<div style="position:absolute;bottom:46px;left:46px;width:50px;height:50px;border-radius:50%;background:rgba(0,0,0,.3);'
                  f'display:flex;align-items:center;justify-content:center;color:#fff"><span class="ms msf">flashlight_on</span></div>'
                  f'<div style="position:absolute;bottom:46px;right:46px;width:50px;height:50px;border-radius:50%;background:rgba(0,0,0,.3);'
                  f'display:flex;align-items:center;justify-content:center;color:#fff"><span class="ms msf">photo_camera</span></div>')
    else:
        clock = (f'<div style="position:absolute;top:110px;left:0;right:0;text-align:center;color:{col}">'
                 f'<div style="font-size:110px;font-weight:300;line-height:.95">{t.replace(":", "<br>") if look.rng.random() < .4 else t}</div>'
                 f'<div style="font-size:18px;margin-top:10px">{esc(date)}</div></div>')
        bottom = (f'<div style="position:absolute;bottom:40px;left:36px;color:{col}"><span class="ms" style="font-size:28px">call</span></div>'
                  f'<div style="position:absolute;bottom:40px;right:36px;color:{col}"><span class="ms" style="font-size:28px">photo_camera</span></div>'
                  f'<div style="position:absolute;bottom:42px;left:0;right:0;text-align:center;color:{col}"><span class="ms" style="font-size:24px">fingerprint</span></div>')
    stack = f'<div style="position:absolute;left:0;right:0;top:{330 if ios else 400}px">{"".join(notes)}</div>'
    body = f'<div style="position:absolute;inset:0;background:{look.wallpaper}"></div>{clock}{stack}{bottom}'
    return wrap(look, vm, body, on_wall=True), {"notifications": shown, "contacts": shown}


# ----------------------------------------------------------------------------------------------- people
def contacts(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    ORG = {"office", "clinic", "pharmacy", "super", "dental", "dentist", "salon", "center", "centre", "school", "bank", "desk",
           "mom", "dad", "grandma", "grandpa", "hospital", "vet", "insurance", "garage", "plumbing", "shop", "store"}

    def person(c):
        parts = c["name"].split()
        return 2 <= len(parts) <= 3 and not ({p.strip(".'s").lower() for p in parts} & ORG) and not any(ch.isdigit() for ch in c["name"])

    def last_key(c):
        parts = c["name"].split()
        return (parts[-1] if person(c) and look.os == "ios" and opts.get("sort_last", True) else c["name"]).lower()
    cs = sorted(vm["contacts"], key=last_key if look.os == "ios" else (lambda c: c["name"].lower()))
    focus_idx = next((i for i, c in enumerate(cs) if c["contact_id"] == vm["focus"]), None)
    rng = look.rng
    if look.os == "ios":
        head = nav_title_ios("Contacts", look, left="Lists" if rng.random() < .5 else "", right='<span class="ms" style="font-size:26px">add</span>')
        # height-aware window: rows (44 px) plus a letter header (31 px) at each new letter; My Card (80 px) on top
        avail = look.height - 226 - (84 if opts.get("phone_tabs") else 0)
        letters = [last_key(c)[0].upper() for c in cs]

        def fit(start):
            h, out, prev = (80 if start == 0 else 0), [], None
            for i in range(start, len(cs)):
                h += 44 * look.density + (31 if letters[i] != prev else 0)
                prev = letters[i]
                if h > avail:
                    break
                out.append(i)
            return out
        start = 0
        if focus_idx is not None and focus_idx not in fit(0):
            # scroll positions that show the focus row; never scroll past the point where the list end is reached
            # (that would leave the bottom of the screen empty); one of them at random
            s_end = next((s for s in range(len(cs)) if fit(s) and fit(s)[-1] == len(cs) - 1), len(cs) - 1)
            cands = [s for s in range(0, min(focus_idx, s_end) + 1) if focus_idx in fit(s)] or [min(focus_idx, s_end)]
            start = rng.choice(cands)
        vis = [cs[i] for i in fit(start)]
        me = ""
        if vis and vis[0] is cs[0]:
            me = (f'<div class="row" style="gap:14px;padding:6px 16px 10px;border-bottom:.5px solid var(--sep);margin-left:0">'
                  f'{avatar(vm["user"], 60, look)}<div><div style="font-size:20px;font-weight:600">{esc(vm["user"])}</div>'
                  f'<div class="sec" style="font-size:14px">My Card</div></div></div>')
        rows, last = [], None
        for c in vis:
            L = last_key(c)[0].upper()
            if L != last:
                rows.append(f'<div style="font-size:15px;font-weight:600;color:var(--fg2);padding:8px 16px 2px;border-bottom:.5px solid var(--sep)">{esc(L if L.isalpha() else "#")}</div>')
                last = L
            parts = c["name"].split()
            nm = (f'<span>{esc(" ".join(parts[:-1]))} <b>{esc(parts[-1])}</b></span>') if person(c) else f'<b>{esc(c["name"])}</b>'
            rows.append(f'<div class="it" style="margin-left:16px;font-size:17px">{nm}</div>')
        idx = "".join(f'<div>{ch}</div>' for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ#")
        side = (f'<div style="position:absolute;right:2px;top:250px;font-size:11px;font-weight:600;color:var(--accent);'
                f'text-align:center;line-height:1.55">{idx}</div>')
        body = head + me + "".join(rows) + side
        if opts.get("phone_tabs"):
            body += ios_tabbar([("star", "Favorites"), ("schedule", "Recents"), ("account_circle", "Contacts"),
                                ("dialpad", "Keypad"), ("voicemail", "Voicemail")], 2)
        return wrap(look, vm, body), {"contacts": [c["name"] for c in vis]}
    # android
    n = int((look.height - 250) / (64 * look.density))
    vis = window(cs, n, focus_idx, rng)
    rows, last = [], None
    for c in vis:
        L = c["name"][0].upper()
        lead = f'<div style="width:20px;font-size:16px;font-weight:500;color:var(--accent)">{esc(L) if L != last else ""}</div>'
        last = L
        rows.append(f'<div class="it" style="padding-left:12px">{lead}{avatar(c["name"], 40, look)}<div style="font-size:16px">{esc(c["name"])}</div></div>')
    head = (f'<div class="top"><div class="srch"><span class="ms">menu</span>Search contacts<span style="flex:1"></span>'
            f'{avatar(vm["user"], 32, look)}</div></div>'
            f'<div class="row" style="padding:2px 20px 6px;gap:8px;font-size:14px;color:var(--fg2)"><span class="ms" style="font-size:18px">'
            f'account_circle</span>{len(vm["contacts"])} contacts</div>')
    body = head + "".join(rows)
    if opts.get("phone_tabs"):
        body += and_navbar([("star", "Favorites"), ("schedule", "Recents"), ("contacts", "Contacts")], 2)
        body += '<div class="fab" style="bottom:96px"><span class="ms">dialpad</span></div>'
    else:
        body += '<div class="fab" style="bottom:40px"><span class="ms">person_add</span></div>'
    return wrap(look, vm, body), {"contacts": [c["name"] for c in vis]}


def favorites(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    favs = [c for c in vm["contacts"] if c.get("favorite")] + [c for c in vm["contacts"] if c.get("recent") and not c.get("favorite")]
    favs = favs[:12]
    if look.os == "ios":
        head = nav_title_ios("Favorites", look, left="Edit", right='<span class="ms" style="font-size:26px">add</span>', search=False)
        rows = "".join(f'<div class="row" style="gap:12px;padding-left:16px"><div style="padding:6px 0">{avatar(c["name"], 40, look)}</div>'
                       f'<div class="it grow" style="flex-direction:column;align-items:flex-start;justify-content:center;min-height:56px">'
                       f'<div style="font-size:17px;font-weight:600">{esc(c["name"])}</div><div class="sec" style="font-size:14px">'
                       f'<span class="ms msf" style="font-size:14px">call</span> {esc(c.get("label") or "mobile")}</div></div>'
                       f'<span class="ms" style="color:var(--accent);margin-right:16px">info</span></div>' for c in favs)
        body = head + rows + ios_tabbar([("star", "Favorites"), ("schedule", "Recents"), ("account_circle", "Contacts"),
                                         ("dialpad", "Keypad"), ("voicemail", "Voicemail")], 0)
        return wrap(look, vm, body), {"contacts": [c["name"] for c in favs]}
    cells = "".join(f'<div style="width:33.3%;display:flex;flex-direction:column;align-items:center;margin-bottom:22px">'
                    f'{avatar(c["name"], 76, look)}<div class="ell" style="width:110px;text-align:center;margin-top:8px;font-size:15px">'
                    f'{esc(c["name"])}</div></div>' for c in favs)
    body = (f'<div class="top"><div class="srch"><span class="ms">search</span>Search contacts &amp; places<span style="flex:1"></span>'
            f'<span class="ms">more_vert</span></div></div><div class="hdr">Favorites</div>'
            f'<div style="display:flex;flex-wrap:wrap;padding:8px 6px">{cells}</div>'
            + and_navbar([("star", "Favorites"), ("schedule", "Recents"), ("contacts", "Contacts")], 0)
            + '<div class="fab"><span class="ms">dialpad</span></div>')
    return wrap(look, vm, body), {"contacts": [c["name"] for c in favs]}


def recents(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    now = vm["now"]
    calls = vm["calls"][: int((look.height - 260) / (60 * look.density))]
    shown = []
    if look.os == "ios":
        head = nav_title_ios("Recents", look, left="Edit", right="", search=False)
        seg = ('<div class="row" style="margin:-2px 16px 10px;height:32px;border-radius:9px;background:var(--search);padding:2px">'
               '<div style="flex:1;height:28px;border-radius:7px;background:var(--card);text-align:center;line-height:28px;font-size:13px;'
               'font-weight:600;box-shadow:0 1px 3px rgba(0,0,0,.12)">All</div><div style="flex:1;text-align:center;font-size:13px">Missed</div></div>')
        rows = []
        for k in calls:
            nm = k["name"]
            shown.append(nm)
            missed = k["direction"] == "missed"
            sub = ("FaceTime Video" if k.get("video") else (k.get("label") or ("mobile" if k.get("contact_id") else "United States")))
            ic = '<span class="ms msf" style="font-size:14px;color:var(--fg2)">call_made</span> ' if k["direction"] == "outgoing" else ""
            rows.append(f'<div class="it" style="margin-left:16px;padding-left:0;min-height:calc(58px*var(--rh))">'
                        f'<div class="grow"><div class="ell" style="font-size:17px;font-weight:600;color:{"#ff3b30" if missed else "var(--fg)"}">{esc(nm)}</div>'
                        f'<div class="sec" style="font-size:14px">{ic}{esc(sub)}</div></div>'
                        f'<div class="sec" style="font-size:15px;margin-right:8px">{esc(rel_day(pdt(k["time"]), now, look))}</div>'
                        f'<span class="ms" style="color:var(--accent);font-size:22px">info</span></div>')
        body = head + seg + "".join(rows) + ios_tabbar([("star", "Favorites"), ("schedule", "Recents"), ("account_circle", "Contacts"),
                                                         ("dialpad", "Keypad"), ("voicemail", "Voicemail")], 1)
        return wrap(look, vm, body), {"contacts": shown}
    rows, lastday = [], None
    for k in calls:
        nm = k["name"]
        shown.append(nm)
        d = pdt(k["time"]).date()
        day = "Today" if d == now.date() else "Yesterday" if (now.date() - d).days == 1 else f"{MON[d.month - 1][:3]} {d.day}"
        if day != lastday:
            rows.append(f'<div class="hdr" style="color:var(--fg2)">{day}</div>')
            lastday = day
        arrow = {"incoming": ("call_received", "#1e8e3e"), "outgoing": ("call_made", "#1a73e8"), "missed": ("call_missed", "#d93025")}[k["direction"]]
        rows.append(f'<div class="it">{avatar(nm, 40, look)}<div class="grow"><div class="ell" style="font-size:16px;color:{"#d93025" if k["direction"] == "missed" else "var(--fg)"}">{esc(nm)}</div>'
                    f'<div class="sec" style="font-size:14px"><span class="ms" style="font-size:16px;color:{arrow[1]}">{arrow[0]}</span> '
                    f'{"Video · " if k.get("video") else ""}{esc(hhmm(pdt(k["time"]), look))}</div></div>'
                    f'<span class="ms" style="color:var(--fg2)">{"videocam" if k.get("video") else "call"}</span></div>')
    body = (f'<div class="top"><div class="srch"><span class="ms">search</span>Search contacts &amp; places<span style="flex:1"></span>'
            f'<span class="ms">more_vert</span></div></div>' + "".join(rows)
            + and_navbar([("star", "Favorites"), ("schedule", "Recents"), ("contacts", "Contacts")], 1) + '<div class="fab"><span class="ms">dialpad</span></div>')
    return wrap(look, vm, body), {"contacts": shown}


def threads(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    app = opts.get("app_key", "ios_messages")
    now = vm["now"]
    ths = vm["threads"]
    n = int((look.height - 230) / (76 * look.density))
    ths = ths[:n]
    shown = [t["display"] for t in ths]
    if app == "whatsapp":
        green = "#008069" if not look.dark else "#1f2c34"
        rows = "".join(
            f'<div class="row" style="gap:14px;padding:0 16px;height:calc(74px*var(--rh))">{avatar(t["display"], 50, look, ios_grey=False)}'
            f'<div class="grow" style="border-bottom:.5px solid var(--sep);height:100%;display:flex;flex-direction:column;justify-content:center">'
            f'<div class="row"><b class="grow ell" style="font-size:17px;font-weight:600">{esc(t["display"])}</b>'
            f'<span style="font-size:13px;color:{"#25d366" if t["unread"] else "var(--fg2)"}">{esc(rel_day(pdt(t["time"]), now, look, "and"))}</span></div>'
            f'<div class="row"><div class="grow ell sec" style="font-size:15px">{"<span class=ms style=font-size:16px;color:#53bdeb>done_all</span> " if t["from_me"] else ""}{esc(t["last"])}</div>'
            f'{"<div style=min-width:20px;height:20px;border-radius:10px;background:#25d366;color:#fff;font-size:12px;text-align:center;line-height:20px>%d</div>" % t["unread"] if t["unread"] else ""}</div></div></div>'
            for t in ths)
        if look.os == "ios":
            head = nav_title_ios("Chats", look, left='<span class="ms">more_horiz</span>', right='<span class="ms">photo_camera</span>&nbsp;&nbsp;<span class="ms" style="color:#fff;background:#25d366;border-radius:50%;padding:4px;font-size:18px">add</span>')
            body = head + rows + ios_tabbar([("update", "Updates"), ("call", "Calls"), ("groups", "Communities"), ("chat", "Chats"), ("settings", "Settings")], 3)
        else:
            head = (f'<div style="padding:44px 16px 10px" class="row"><div class="grow" style="font-size:24px;font-weight:600;color:{"#25d366" if look.dark else "#008069"}">WhatsApp</div>'
                    f'<span class="ms" style="margin-right:20px">photo_camera</span><span class="ms">more_vert</span></div>'
                    f'<div class="srch" style="margin:0 16px 8px;height:46px">Ask Meta AI or Search</div>')
            body = head + rows + and_navbar([("chat", "Chats"), ("update", "Updates"), ("groups", "Communities"), ("call", "Calls")], 0) + \
                '<div class="fab" style="background:#25d366;color:#fff;border-radius:16px"><span class="ms">add_comment</span></div>'
        return wrap(look, vm, body), {"contacts": shown}
    if look.os == "ios":
        head = nav_title_ios("Messages", look, left="Edit", right='<span class="ms">edit_square</span>')
        rows = "".join(
            f'<div class="row" style="gap:10px;padding-left:{6 if t["unread"] else 22}px">'
            f'{"<div style=width:10px;height:10px;border-radius:50%;background:var(--accent)></div>" if t["unread"] else ""}'
            f'<div style="padding:8px 0">{avatar(t["display"], 46, look)}</div>'
            f'<div class="grow" style="border-bottom:.5px solid var(--sep);padding:10px 16px 10px 0;min-height:calc(76px*var(--rh))">'
            f'<div class="row"><b class="grow ell" style="font-size:17px;font-weight:600">{esc(t["display"])}</b>'
            f'<span class="sec" style="font-size:15px">{esc(rel_day(pdt(t["time"]), now, look))} <span class="ms" style="font-size:15px">chevron_right</span></span></div>'
            f'<div class="sec" style="font-size:15px;line-height:1.3;max-height:39px;overflow:hidden">{esc(t["last"])}</div></div></div>'
            for t in ths)
        return wrap(look, vm, head + rows), {"contacts": shown}
    rows = "".join(
        f'<div class="it">{avatar(t["display"], 44, look)}<div class="grow"><div class="row"><div class="grow ell" style="font-size:16px;'
        f'font-weight:{700 if t["unread"] else 400}">{esc(t["display"])}</div><span style="font-size:13px;font-weight:{700 if t["unread"] else 400}">'
        f'{esc(rel_day(pdt(t["time"]), now, look, "and"))}</span></div><div class="ell" style="font-size:14px;color:{"var(--fg)" if t["unread"] else "var(--fg2)"};'
        f'font-weight:{600 if t["unread"] else 400}">{"You: " if t["from_me"] else ""}{esc(t["last"])}</div></div></div>' for t in ths)
    head = (f'<div class="top"><div class="srch"><span class="ms">search</span>Search conversations<span style="flex:1"></span>'
            f'{avatar(vm["user"], 32, look)}</div></div>')
    body = head + rows + '<div class="fab" style="bottom:40px"><span class="ms">chat</span>Start chat</div>'
    return wrap(look, vm, body), {"contacts": shown}


def conversation(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    t = next((x for x in vm["threads"] if x["thread_id"] == vm["focus"]), vm["threads"][0] if vm["threads"] else None)
    if not t:
        return threads(vm, look, opts)
    ios = look.os == "ios"
    bubbles = []
    for m in t["messages"][-10:]:
        me = m["from"] == "me"
        bg = ("#0b84fe" if ios else "#0b57d0") if me else ("#262628" if look.dark else "#e9e9eb") if ios else ("#2a2c31" if look.dark else "#e9eef6")
        fg = "#fff" if me else "var(--fg)"
        who = "" if me or not t["group"] else f'<div class="sec" style="font-size:12px;margin:6px 0 2px 14px">{esc(vm["contact_name"].get(m["from"], ""))}</div>'
        bubbles.append(f'{who}<div style="display:flex;justify-content:{"flex-end" if me else "flex-start"};padding:2px 14px">'
                       f'<div style="max-width:72%;padding:8px 13px;border-radius:19px;background:{bg};color:{fg};font-size:17px;line-height:1.3">{esc(m["text"])}</div></div>')
    head = (f'<div style="padding-top:52px;text-align:center;border-bottom:.5px solid var(--sep);padding-bottom:8px;background:var(--grouped)">'
            f'<div style="display:inline-block">{avatar(t["display"], 52, look)}</div><div style="font-size:12px;margin-top:3px">{esc(t["display"])} ›</div></div>'
            if ios else
            f'<div class="row" style="padding:44px 16px 10px;gap:14px"><span class="ms">arrow_back</span>{avatar(t["display"], 36, look)}'
            f'<div class="grow" style="font-size:20px">{esc(t["display"])}</div><span class="ms">call</span><span class="ms">more_vert</span></div>')
    inp = (f'<div class="row" style="position:absolute;left:10px;right:10px;bottom:34px;gap:8px"><span class="ms" style="font-size:30px;color:var(--fg2)">add_circle</span>'
           f'<div class="grow" style="height:36px;border-radius:18px;border:1px solid var(--sep);padding:0 14px;line-height:36px;color:var(--fg2)">{"iMessage" if ios else "Text message"}</div></div>')
    return wrap(look, vm, head + '<div style="padding-top:14px">' + "".join(bubbles) + "</div>" + inp), {"contacts": [t["display"]]}


def incoming_call(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    cs = vm["call"]
    nm = cs["display"]
    ios = look.os == "ios"
    status = cs["status"]
    body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:blur(28px) brightness(.5)"></div>'
            f'<div style="position:absolute;top:110px;left:0;right:0;text-align:center;color:#fff">'
            f'<div style="font-size:16px;opacity:.75">{"FaceTime Video" if cs.get("video") else ("mobile" if ios else "Incoming call")}'
            f'{"" if status == "ringing" else ""}</div><div style="font-size:36px;font-weight:{500 if ios else 400};margin-top:6px">{esc(nm)}</div>'
            f'{"<div style=font-size:16px;opacity:.75;margin-top:4px>%s</div>" % ("00:%02d" % look.rng.randint(5, 59)) if status == "active" else ""}</div>')
    if status == "ringing":
        body += ('<div style="position:absolute;bottom:110px;left:50px;width:76px;height:76px;border-radius:50%;background:#ff3b30;display:flex;'
                 'align-items:center;justify-content:center;color:#fff"><span class="ms msf" style="font-size:36px;transform:rotate(135deg)">call</span></div>'
                 '<div style="position:absolute;bottom:110px;right:50px;width:76px;height:76px;border-radius:50%;background:#34c759;display:flex;'
                 'align-items:center;justify-content:center;color:#fff"><span class="ms msf" style="font-size:36px">call</span></div>'
                 '<div style="position:absolute;bottom:84px;left:50px;width:76px;text-align:center;color:#fff;font-size:14px">Decline</div>'
                 '<div style="position:absolute;bottom:84px;right:50px;width:76px;text-align:center;color:#fff;font-size:14px">Accept</div>')
    else:
        keys = [("mic_off", "mute"), ("dialpad", "keypad"), ("volume_up", "audio"), ("person_add", "add call"), ("videocam", "FaceTime"), ("account_circle", "contacts")]
        grid = "".join(f'<div style="width:33%;text-align:center;margin-bottom:24px;color:#fff;font-size:13px"><div style="width:72px;height:72px;'
                       f'border-radius:50%;background:rgba(255,255,255,.2);margin:0 auto 6px;display:flex;align-items:center;justify-content:center">'
                       f'<span class="ms" style="font-size:32px">{ic}</span></div>{t}</div>' for ic, t in keys)
        body += (f'<div style="position:absolute;bottom:200px;left:24px;right:24px;display:flex;flex-wrap:wrap">{grid}</div>'
                 '<div style="position:absolute;bottom:80px;left:50%;margin-left:-38px;width:76px;height:76px;border-radius:50%;background:#ff3b30;'
                 'display:flex;align-items:center;justify-content:center;color:#fff"><span class="ms msf" style="font-size:36px;transform:rotate(135deg)">call</span></div>')
    return wrap(look, vm, body, on_wall=True, dark_ind=True), {"contacts": [nm]}


def inbox(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    app = opts.get("app_key", "ios_mail")
    now = vm["now"]
    mails = vm["emails"][: int((look.height - 250) / (96 * look.density)) + 1]
    shown = [m["from_name"] for m in mails]
    if look.os == "ios" and app != "gmail":
        head = nav_title_ios("Inbox", look, left='<span class="ms">chevron_left</span>Mailboxes', right="Edit")
        rows = "".join(
            f'<div class="row" style="align-items:flex-start;padding-left:{6 if not m["read"] else 22}px;gap:6px">'
            f'{"<div style=width:10px;height:10px;border-radius:50%;background:var(--accent);margin-top:16px></div>" if not m["read"] else ""}'
            f'<div class="grow" style="border-bottom:.5px solid var(--sep);padding:10px 16px 10px 0">'
            f'<div class="row"><b class="grow ell" style="font-size:17px">{esc(m["from_name"])}</b><span class="sec" style="font-size:15px">'
            f'{esc(rel_day(pdt(m["time"]), now, look))} <span class="ms" style="font-size:15px">chevron_right</span></span></div>'
            f'<div class="ell" style="font-size:15px">{esc(m["subject"])}</div>'
            f'<div class="sec" style="font-size:15px;line-height:1.3;max-height:39px;overflow:hidden">{esc(m["snippet"])}</div></div></div>' for m in mails)
        foot = (f'<div style="position:absolute;bottom:0;left:0;right:0;height:84px;background:var(--tabbg);border-top:.5px solid var(--sep);'
                f'text-align:center;padding-top:12px;font-size:11px" class="sec">Updated Just Now<span class="ms" style="position:absolute;right:20px;'
                f'top:10px;color:var(--accent);font-size:26px">edit_square</span></div>')
        return wrap(look, vm, head + rows + foot), {"contacts": shown}
    # Gmail (both OSes) / Outlook-like
    rows = "".join(
        f'<div class="row" style="align-items:flex-start;gap:14px;padding:10px 18px;min-height:calc(84px*var(--rh))">{avatar(m["from_name"], 40, look, ios_grey=False)}'
        f'<div class="grow"><div class="row"><div class="grow ell" style="font-size:16px;font-weight:{700 if not m["read"] else 400}">{esc(m["from_name"])}</div>'
        f'<span style="font-size:12px;font-weight:{700 if not m["read"] else 400}">{esc(rel_day(pdt(m["time"]), now, look, "and"))}</span></div>'
        f'<div class="ell" style="font-size:14px;font-weight:{700 if not m["read"] else 400}">{esc(m["subject"])}</div>'
        f'<div class="row"><div class="grow ell sec" style="font-size:14px">{esc(m["snippet"])}</div><span class="ms sec" style="font-size:20px">star</span></div></div></div>'
        for m in mails)
    head = (f'<div class="top" style="padding-top:{52 if look.os == "ios" else 44}px"><div class="srch" style="border-radius:28px"><span class="ms">menu</span>Search in mail<span style="flex:1"></span>'
            f'{avatar(vm["user"], 32, look, ios_grey=False)}</div></div><div style="font-size:12px;padding:6px 18px" class="sec">Primary</div>')
    body = (head + rows + '<div class="fab" style="bottom:96px"><span class="ms">edit</span>Compose</div>'
            + (and_navbar([("mail", "Mail"), ("videocam", "Meet")], 0) if look.os == "android" else
               ios_tabbar([("mail", "Mail"), ("chat", "Chat"), ("videocam", "Meet")], 0)))
    if look.os == "android" or app == "gmail":
        return wrap(look, vm, body, extra_css=AND_EXTRA if look.os == "ios" else ""), {"contacts": shown}
    return wrap(look, vm, body), {"contacts": shown}


# ----------------------------------------------------------------------------------------------- time
def calendar(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Day timeline, agenda list or 3-day view; the visible range starts at the day of `now` (or of the focus event)."""
    now = vm["now"]
    rng = look.rng
    evs = sorted(vm["events"], key=lambda e: e["start"])
    fe = next((e for e in evs if e["event_id"] == vm["focus"]), None)
    mode = opts.get("cal_mode") or rng.choice(["agenda", "agenda", "day", "days3"])
    if mode != "agenda" and not fe:
        # a timeline only when every upcoming event fits in its days (else the agenda, which lists them all)
        span = {(pdt(e["start"]).date() - now.date()).days for e in evs if pdt(e["end"]) >= now}
        if span and max(span) >= (1 if mode == "day" else 3):
            mode = "agenda"
    shown = []
    COL = ["#ff3b30", "#007aff", "#34c759", "#ff9500", "#af52de", "#5ac8fa", "#ff2d55"]
    col = lambda e: COL[hash(e.get("event_id", e["title"])) % len(COL)] if False else COL[sum(map(ord, e["title"])) % len(COL)]
    ios = look.os == "ios"
    if mode == "agenda":
        upcoming = [e for e in evs if pdt(e["end"]).date() >= now.date() or e is fe]
        rows, lastday = [], None
        cap = int((look.height - 220) / 62)
        if fe in upcoming and upcoming.index(fe) >= cap:     # keep the opened event on screen
            upcoming = upcoming[upcoming.index(fe) - cap + 1 + rng.randint(0, min(2, cap - 1)):]
        for e in upcoming[:cap]:
            s, en = pdt(e["start"]), pdt(e["end"])
            if s.date() != lastday:
                lbl = ("Today" if s.date() == now.date() else "Tomorrow" if (s.date() - now.date()).days == 1 else "")
                day = f"{WD[s.weekday()]}, {MON[s.month - 1][:3]} {s.day}"
                rows.append(f'<div style="padding:12px 16px 4px;font-size:{15 if ios else 14}px;font-weight:600;color:{"var(--fg)" if ios else "var(--accent)"}">'
                            f'{(lbl + " · ") if lbl else ""}{day}</div>')
                lastday = s.date()
            shown.append(e["title"])
            where = e.get("location") or (e.get("online_app") or ("Online" if e.get("online") else ""))
            rows.append(f'<div class="row" style="gap:10px;padding:6px 16px;align-items:stretch"><div style="width:4px;border-radius:2px;background:{col(e)}"></div>'
                        f'<div class="grow"><div class="ell" style="font-size:16px;font-weight:500">{esc(e["title"])}</div>'
                        f'<div class="sec ell" style="font-size:14px">{esc(where)}</div></div>'
                        f'<div class="sec" style="font-size:14px;text-align:right">{esc(hhmm(s, look))}<br>{esc(hhmm(en, look))}</div></div>')
        if ios:
            head = nav_title_ios(MON[now.month - 1], look, left='<span class="ms">chevron_left</span>' + str(now.year),
                                 right='<span class="ms">search</span>&nbsp;&nbsp;<span class="ms">add</span>', search=False)
            body = head + "".join(rows) + ios_tabbar([("today", "Today"), ("calendar_month", "Calendars"), ("inbox", "Inbox")], 0)
        else:
            head = (f'<div class="row" style="padding:44px 16px 6px;gap:16px"><span class="ms">menu</span><div class="grow" style="font-size:22px">'
                    f'{MON[now.month - 1]}</div><span class="ms">search</span><span class="ms">today</span>{avatar(vm["user"], 30, look)}</div>')
            body = head + "".join(rows) + '<div class="fab" style="bottom:40px"><span class="ms" style="font-size:30px">add</span></div>'
        return wrap(look, vm, body), {"events": shown}
    # timeline (1 or 3 days)
    ndays = 1 if mode == "day" else 3
    d0 = (pdt(fe["start"]).date() if fe else now.date())
    if ndays == 3 and not fe:
        d0 = now.date()
    days = [d0 + dt.timedelta(days=i) for i in range(ndays)]
    devs = [e for e in evs if pdt(e["start"]).date() in days]
    hpx = 62
    nh = int((look.height - 210) / hpx)
    hours = [pdt(e["start"]).hour for e in devs] + ([now.hour] if now.date() in days else [])
    hours = hours or [now.hour]
    h0 = max(0, min(min(hours) - 1, 24 - nh))
    if fe:                                    # the opened event is always inside the visible hours
        fh = pdt(fe["start"]).hour
        if not h0 <= fh <= h0 + nh - 2:
            h0 = max(0, min(fh - 2, 24 - nh))
    left = 54
    W = look.width - left - 8
    grid = "".join(f'<div style="position:absolute;top:{(h - h0) * hpx}px;left:0;right:0;border-top:.5px solid var(--sep)">'
                   f'<span class="sec" style="position:absolute;left:8px;top:-8px;font-size:11px;background:var(--bg);padding-right:4px">'
                   f'{fmt_time(f"{h % 24}:00", look.clock24, ampm=False) + ("" if look.clock24 else (" AM" if h % 24 < 12 else " PM"))}</span></div>' for h in range(h0, h0 + nh + 1))
    blocks = []
    lanes, nl = {}, {}                        # overlapping events share their day column side by side
    for d in days:
        de = sorted([e for e in devs if pdt(e["start"]).date() == d], key=lambda e: e["start"])
        ends = []
        group = []
        for e in de:
            st_ = pdt(e["start"])
            if group and all(pdt(g["end"]) <= st_ for g in group):
                for g in group:
                    nl[g["event_id"]] = len(ends)
                group, ends = [], []
            free = next((k for k, t in enumerate(ends) if t <= st_), None)
            if free is None:
                ends.append(pdt(e["end"]))
                free = len(ends) - 1
            else:
                ends[free] = pdt(e["end"])
            lanes[e["event_id"]] = free
            group.append(e)
        for g in group:
            nl[g["event_id"]] = len(ends)
    for e in devs:
        s, en = pdt(e["start"]), pdt(e["end"])
        di = days.index(s.date())
        ln, nln = lanes.get(e["event_id"], 0), max(1, nl.get(e["event_id"], 1))
        top = (s.hour - h0 + s.minute / 60) * hpx
        hgt = max(22, (en - s).total_seconds() / 3600 * hpx - 2)
        if top < 0 or top > nh * hpx:
            continue
        shown.append(e["title"])
        c = col(e)
        blocks.append(f'<div style="position:absolute;left:{left + di * W / ndays + 2 + ln * (W / ndays) / nln:.0f}px;width:{(W / ndays) / nln - 4:.0f}px;top:{top:.0f}px;height:{hgt:.0f}px;'
                      f'border-left:3px solid {c};background:{c}26;border-radius:4px;padding:3px 6px;overflow:hidden;font-size:{13 if ndays == 1 else 11}px">'
                      f'<b style="color:{c if not look.dark else "#fff"}">{esc(e["title"])}</b>'
                      f'{"<div class=sec>%s</div>" % esc(e.get("location") or e.get("online_app") or "") if hgt > 40 else ""}</div>')
    if now.date() in days and h0 <= now.hour < h0 + nh:
        y = (now.hour - h0 + now.minute / 60) * hpx
        di = days.index(now.date())
        blocks.append(f'<div style="position:absolute;left:{left + di * W / ndays:.0f}px;width:{W / ndays:.0f}px;top:{y:.0f}px;border-top:2px solid #ff3b30"></div>'
                      f'<div style="position:absolute;left:{left + di * W / ndays - 5:.0f}px;top:{y - 4:.0f}px;width:9px;height:9px;border-radius:50%;background:#ff3b30"></div>')
    dhead = "".join(f'<div style="position:absolute;left:{left + i * W / ndays:.0f}px;width:{W / ndays:.0f}px;text-align:center">'
                    f'<div class="sec" style="font-size:11px">{WD[d.weekday()][:3].upper()}</div><div style="font-size:20px;font-weight:600;'
                    f'{"color:#fff;background:#ff3b30;border-radius:50%;width:34px;height:34px;line-height:34px;margin:0 auto" if d == now.date() else ""}">{d.day}</div></div>'
                    for i, d in enumerate(days))
    head = (f'<div style="padding-top:{52 if ios else 44}px"><div class="row" style="padding:0 16px;height:40px;color:{look.accent if ios else "var(--fg)"};font-size:17px">'
            f'<span class="ms">chevron_left</span>{MON[d0.month - 1]}<span style="flex:1"></span><span class="ms">search</span>&nbsp;&nbsp;<span class="ms">add</span></div>'
            f'<div style="position:relative;height:58px">{dhead}</div></div>')
    body = head + f'<div style="position:relative;margin-top:10px">{grid}{"".join(blocks)}</div>'
    return wrap(look, vm, body), {"events": shown}


def alarms(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    als = sorted(vm["alarms"], key=lambda a: a["time"])
    ios = look.os == "ios"
    shown = []
    rows = []
    days = {"mon": "Mon", "tue": "Tue", "wed": "Wed", "thu": "Thu", "fri": "Fri", "sat": "Sat", "sun": "Sun"}
    for a in als[:9]:
        h, m = (int(x) for x in a["time"].split(":"))
        t = fmt_time(a["time"], look.clock24)
        ap = "" if look.clock24 else ("AM" if h < 12 else "PM")
        rep = a.get("repeat") or []
        reps = ("every day" if len(rep) == 7 else "weekdays" if rep == ["mon", "tue", "wed", "thu", "fri"] else
                "weekends" if rep == ["sat", "sun"] else ", ".join(days[d] for d in rep))
        if a.get("day"):
            dd = pdt(a["day"] + " 00:00")
            reps = f"{WD[dd.weekday()][:3]}, {MON[dd.month - 1][:3]} {dd.day}"
        sub = ", ".join(x for x in [a.get("label") or ("Alarm" if ios else ""), reps] if x)
        shown.append(a["time"])
        on = a.get("enabled", True)
        if ios:
            rows.append(f'<div class="it" style="margin-left:16px;padding-left:0;min-height:96px"><div class="grow" style="color:{"var(--fg)" if on else "var(--fg2)"}">'
                        f'<div style="font-size:54px;font-weight:300;letter-spacing:-1px;line-height:1.05">{t}<span style="font-size:32px;font-weight:400"> {ap}</span></div>'
                        f'<div style="font-size:15px">{esc(sub)}</div></div><div class="toggle{" on" if on else ""}"></div></div>')
        else:
            rows.append(f'<div style="margin:0 12px 10px;padding:16px 18px;border-radius:26px;background:var(--card)"><div class="row">'
                        f'<div class="grow" style="font-size:{14}px" class="sec">{esc(a.get("label") or "")}</div></div><div class="row">'
                        f'<div class="grow" style="font-size:56px;font-weight:400;color:{"var(--fg)" if on else "var(--fg2)"}">{t}<span style="font-size:24px"> {ap}</span></div>'
                        f'<div class="atoggle{" on" if on else ""}"></div></div><div class="sec" style="font-size:14px">{esc(reps or "Not scheduled")}</div></div>')
    timers = ""
    if vm["timers"] and (opts.get("timers") or look.rng.random() < .5):
        for tm in vm["timers"][:2]:
            r = tm.get("remaining_s", tm.get("duration_s", 0))
            timers += (f'<div class="row" style="margin:0 16px 10px;padding:12px 16px;border-radius:14px;background:var(--card);gap:12px">'
                       f'<span class="ms" style="color:#ff9500">timer</span><div class="grow"><div style="font-size:30px;font-weight:300">{r // 3600:d}:{r % 3600 // 60:02d}:{r % 60:02d}</div>'
                       f'<div class="sec" style="font-size:14px">{esc(tm.get("label") or "Timer")}</div></div></div>')
    if ios:
        head = nav_title_ios("Alarms", look, left="Edit", right='<span class="ms" style="font-size:28px">add</span>', search=False)
        body = (head + timers + '<div style="font-size:20px;font-weight:600;padding:6px 16px;border-bottom:.5px solid var(--sep)"><span class="ms msf">bed</span> Sleep | Wake Up</div>'
                + "".join(rows) + ios_tabbar([("public", "World Clock"), ("alarm", "Alarms"), ("timer", "Stopwatch"), ("hourglass_top", "Timers")], 1))
    else:
        head = '<div class="row" style="padding:44px 20px 14px"><div class="grow" style="font-size:28px">Alarm</div><span class="ms">more_vert</span></div>'
        body = (head + timers + "".join(rows) + '<div class="fab" style="left:50%;right:auto;transform:translateX(-50%);width:80px;height:64px;border-radius:20px">'
                '<span class="ms" style="font-size:30px">add</span></div>'
                + and_navbar([("alarm", "Alarm"), ("schedule", "Clock"), ("hourglass_top", "Timer"), ("timer", "Stopwatch"), ("bedtime", "Bedtime")], 0))
    return wrap(look, vm, body), {"alarms": shown}


def reminders_lists(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Reminders 'My Lists' + the items of the first list(s), or the reminders of today."""
    ios = look.os == "ios"
    rng = look.rng
    lists = vm["lists"]
    cols = ["#007aff", "#ff9500", "#34c759", "#ff3b30", "#af52de", "#5856d6", "#a2845e"]
    icons = ["list", "shopping_cart", "redeem", "check_circle", "store", "home", "work"]
    shown = [l["name"] for l in lists]
    tiles = (f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:0 16px 18px">' + "".join(
        f'<div style="background:var(--card);border-radius:12px;padding:10px 12px"><div class="row"><div style="width:30px;height:30px;border-radius:50%;'
        f'background:{c};color:#fff;display:flex;align-items:center;justify-content:center"><span class="ms msf" style="font-size:18px">{ic}</span></div>'
        f'<span style="flex:1"></span><b style="font-size:24px">{n}</b></div><div class="sec" style="font-weight:600;margin-top:6px">{t}</div></div>'
        for (t, ic, c, n) in [("Today", "today", "#007aff", sum(1 for r in vm["reminders"] if r.get("time", "") and r["time"][:10] == vm["now"].strftime("%Y-%m-%d"))),
                              ("Scheduled", "calendar_month", "#ff3b30", sum(1 for r in vm["reminders"] if r.get("time"))),
                              ("All", "inbox", "#3a3a3c", len(vm["reminders"]) + sum(len(l["items"]) for l in lists)),
                              ("Flagged", "flag", "#ff9500", 0)]) + "</div>")
    rows = "".join(f'<div class="it" style="margin-left:16px;padding-left:0;gap:12px"><div style="width:30px;height:30px;border-radius:50%;background:{cols[i % 7]};color:#fff;'
                   f'display:flex;align-items:center;justify-content:center"><span class="ms msf" style="font-size:18px">{icons[i % 7]}</span></div>'
                   f'<div class="grow" style="font-size:17px">{esc(l["name"])}</div><span class="sec">{len(l["items"])}</span><span class="ms sec">chevron_right</span></div>'
                   for i, l in enumerate(lists))
    rems = "".join(f'<div class="it" style="margin-left:16px;padding-left:0;gap:12px;align-items:flex-start;padding-top:10px;padding-bottom:10px">'
                   f'<div style="width:22px;height:22px;border-radius:50%;border:1.5px solid var(--fg2);flex-shrink:0"></div><div class="grow">'
                   f'<div style="font-size:17px">{esc(r["text"])}</div><div class="sec" style="font-size:14px">'
                   f'{esc(rel_day(pdt(r["time"]), vm["now"], look) + ", " + hhmm(pdt(r["time"]), look) if r.get("time") else "")}</div></div></div>' for r in vm["reminders"][:6])
    if ios:
        body = (f'<div class="gwrap"></div><div style="position:relative">' + nav_title_ios("", look, right="Edit", large=False) + tiles
                + f'<div style="font-size:22px;font-weight:700;padding:0 16px 8px">My Lists</div><div class="grp" style="padding-left:0">{rows}</div>'
                + (f'<div style="font-size:22px;font-weight:700;padding:0 16px 8px">Reminders</div><div class="grp">{rems}</div>' if rems else "")
                + "</div>")
        return wrap(look, vm, body), {"lists": shown, "reminders": [r["text"] for r in vm["reminders"][:6]]}
    cards = "".join(f'<div style="margin:0 12px 12px;padding:14px 16px;border-radius:16px;background:var(--card);border:1px solid var(--sep)">'
                    f'<div style="font-size:17px;font-weight:500;margin-bottom:6px">{esc(l["name"])}</div>'
                    + "".join(f'<div class="row" style="gap:10px;font-size:15px;margin:4px 0"><span class="ms sec" style="font-size:20px">check_box_outline_blank</span>{esc(it)}</div>'
                              for it in l["items"][:5]) + "</div>" for l in lists)
    body = (f'<div class="top"><div class="srch"><span class="ms">menu</span>Search your notes<span style="flex:1"></span>{avatar(vm["user"], 32, look)}</div></div>'
            + cards + '<div class="fab" style="bottom:40px"><span class="ms" style="font-size:30px">add</span></div>')
    return wrap(look, vm, body), {"lists": shown}


# ----------------------------------------------------------------------------------------------- media
def media_library(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    app = opts.get("app_key")
    a = vm["app_by_id"].get(opts.get("app_id")) or {}
    items = vm["library"].get(opts.get("app_id"), [])
    if not items:
        for k, v in vm["library"].items():
            if v:
                items, a = v, vm["app_by_id"].get(k, a)
                app = a.get("logo_key")
                break
    rng = look.rng
    kinds = {i["kind"] for i in items}
    shown = [i["title"] for i in items]
    video_apps = {"netflix", "hulu", "max", "peacock", "disney_plus", "prime_video", "ios_tv", "paramount_plus", "twitch", "youtube", "tubi", "pluto_tv"}
    if app in video_apps or kinds <= {"movie", "show", "video", "channel"}:
        return video_grid(vm, look, items, a, app)
    if app in ("audible", "ios_books", "kindle") or kinds <= {"audiobook"}:
        return book_grid(vm, look, items, a, app)
    spotify = app == "spotify"
    pod = kinds <= {"podcast_episode", "podcast_show"}
    dark = spotify or look.dark
    css = ("body{--bg:#121212;--fg:#fff;--fg2:#b3b3b3;--sep:#282828;--card:#181818}" if spotify else "")
    accent = "#1db954" if spotify else ("#fc3c44" if app == "ios_music" else "#9933ff" if pod else look.accent)
    rows = []
    for i in items[: int((look.height - 300) / 64)]:
        sub = i.get("artist") or i.get("show") or ""
        if i["kind"] == "podcast_episode" and i.get("released"):
            r = pdt(i["released"] + " 00:00")
            sub = f'{sub} · {MON[r.month - 1][:3]} {r.day}' if not pod else f'{MON[r.month - 1][:3].upper()} {r.day} · {sub}'
        kind_lbl = {"playlist": "Playlist", "album": "Album", "song": "Song", "radio": "Station", "podcast_show": "Podcast",
                    "channel": "Channel"}.get(i["kind"], "")
        if spotify and kind_lbl and i["kind"] != "song":
            sub = f"{kind_lbl}{' · ' + sub if sub else ''}"
        art_key = i.get("show") or i.get("artist") or i["title"] if i["kind"] in ("podcast_episode",) else i["title"]
        rows.append(f'<div class="row" style="gap:12px;padding:6px 16px;height:calc(64px*var(--rh))">{art(art_key, 52, 52, 4 if not spotify else 2, text=False)}'
                    f'<div class="grow"><div class="ell" style="font-size:16px;font-weight:{500 if spotify else 400}">{esc(i["title"])}</div>'
                    f'<div class="ell sec" style="font-size:14px">{esc(sub)}</div></div><span class="ms sec">more_{"vert" if look.os == "android" or spotify else "horiz"}</span></div>')
    title = "Your Library" if spotify else ("Library" if not pod else "Library")
    chips = "".join(f'<div style="padding:6px 14px;border-radius:16px;background:{"#2a2a2a" if dark else "#eee"};font-size:14px">{c}</div>'
                    for c in (["Playlists", "Podcasts", "Albums", "Artists"] if spotify else ["Shows", "Episodes", "Saved", "Downloaded"] if pod else
                              ["Playlists", "Artists", "Albums", "Songs"]))
    head = (f'<div style="padding:{58 if look.os == "ios" else 48}px 16px 10px" class="row">{avatar(vm["user"], 34, look, ios_grey=False) if spotify else ""}'
            f'<div class="grow" style="font-size:{24 if spotify else 32}px;font-weight:700;margin-left:{10 if spotify else 0}px">{title}</div>'
            f'<span class="ms" style="margin-right:16px">search</span><span class="ms">add</span></div>'
            f'<div class="row" style="gap:8px;padding:0 16px 12px">{chips}</div>')
    np = vm.get("now_playing")
    mini = ""
    if np and np.get("item"):
        it = np["item"]
        mini = (f'<div class="row" style="position:absolute;left:8px;right:8px;bottom:{92 if look.os == "ios" else 88}px;height:58px;border-radius:{8 if spotify else 14}px;'
                f'background:{"#4a2b2b" if spotify else "var(--card)"};padding:0 10px;gap:10px;box-shadow:0 2px 10px rgba(0,0,0,.2)">'
                f'{art(it["title"], 40, 40, 4, text=False)}<div class="grow"><div class="ell" style="font-size:14px;font-weight:600">{esc(it["title"])}</div>'
                f'<div class="ell sec" style="font-size:13px">{esc(it.get("artist") or it.get("show") or "")}</div></div>'
                f'<span class="ms msf" style="font-size:30px">{"pause" if np.get("state") == "playing" else "play_arrow"}</span></div>')
    tabs = ([("home", "Home"), ("search", "Search"), ("library_music", "Your Library")] if spotify else
            [("play_circle", "Home"), ("grid_view", "Browse"), ("library_books", "Library"), ("search", "Search")])
    nav = (ios_tabbar(tabs, len(tabs) - 1 if spotify else 2) if look.os == "ios" else and_navbar(tabs, len(tabs) - 1 if spotify else 2))
    body = head + "".join(rows) + mini + nav
    css += f"body{{--accent:{accent}}}"
    lk = look
    if spotify and not look.dark:
        lk = Look(**{**look.__dict__, "dark": True})
    return wrap(lk, vm, body, extra_css=css), {"media": shown}


def video_grid(vm, look, items, a, app):
    brand = {"netflix": ("#000", "#e50914", "N"), "hulu": ("#0b0c0f", "#1ce783", "hulu"), "max": ("#000", "#002be7", "max"),
             "peacock": ("#000", "#fff", "peacock"), "disney_plus": ("#0e1730", "#fff", "Disney+"), "prime_video": ("#0f171e", "#00a8e1", "prime video"),
             "ios_tv": ("#000", "#fff", "TV"), "youtube": ("#0f0f0f", "#ff0000", "YouTube"), "twitch": ("#0e0e10", "#9146ff", "twitch")}
    bg, acc, word = brand.get(app, ("#101010", "#fff", a.get("name", "")))
    css = f"body{{--bg:{bg};--fg:#fff;--fg2:#aaa;--sep:#333;--card:#1c1c1c}}"
    lk = Look(**{**look.__dict__, "dark": True})
    if app == "youtube":
        rows = "".join(f'<div style="margin-bottom:14px">{art(i["title"], look.width, int(look.width * 0.5625) - 40, 0, text=True, kind="poster")}'
                       f'<div class="row" style="gap:10px;padding:10px 12px;align-items:flex-start">{avatar(i.get("artist") or i.get("show") or i["title"], 36, look, ios_grey=False)}'
                       f'<div class="grow"><div style="font-size:15px;line-height:1.3">{esc(i["title"])}</div><div class="sec" style="font-size:12px">'
                       f'{esc(i.get("artist") or i.get("show") or "")} · {look.rng.randint(2, 900)}K views</div></div></div></div>' for i in items[:3])
        head = (f'<div class="row" style="padding:{56 if look.os == "ios" else 44}px 14px 8px;gap:18px"><b style="font-size:22px;letter-spacing:-1px">'
                f'<span style="background:#f00;border-radius:6px;padding:0 6px;font-size:14px;vertical-align:3px">▶</span> YouTube</b><span style="flex:1"></span>'
                f'<span class="ms">cast</span><span class="ms">notifications</span><span class="ms">search</span></div>')
        return wrap(lk, vm, head + rows, extra_css=css), {"media": [i["title"] for i in items[:3]]}
    pw, ph = 112, 162
    shelves = []
    names = ["Continue Watching", "My List", "Trending Now", "New Releases"]
    shown = []
    per = max(1, int((look.width - 16) / (pw + 8)))         # full posters only (a cut-off poster hides its title)
    for si in range(0, min(len(items), per * 3), per):
        chunk = items[si:si + per]
        shown += [i["title"] for i in chunk]
        shelves.append(f'<div style="font-size:18px;font-weight:700;padding:14px 12px 8px">{names[si // per % 4]}</div>'
                       f'<div class="row" style="gap:8px;padding-left:12px;overflow:hidden">'
                       + "".join(art(i["title"], pw, ph, 6, text=True, kind="poster") for i in chunk) + "</div>")
    head = (f'<div class="row" style="padding:{58 if look.os == "ios" else 46}px 14px 4px;gap:18px"><b style="font-size:26px;color:{acc};'
            f'font-family:sans-serif;letter-spacing:-.5px">{esc(word)}</b><span style="flex:1"></span><span class="ms">cast</span><span class="ms">search</span></div>'
            f'<div class="row" style="gap:10px;padding:6px 12px">' + "".join(
                f'<div style="padding:6px 14px;border:1px solid #666;border-radius:16px;font-size:14px">{c}</div>' for c in ["Shows", "Movies", "Categories"]) + "</div>")
    nav = (ios_tabbar([("home", "Home"), ("smart_display", "New & Hot"), ("account_circle", "My Netflix" if app == "netflix" else "Profile")], 0)
           if look.os == "ios" else and_navbar([("home", "Home"), ("smart_display", "New & Hot"), ("account_circle", "My Space")], 0))
    return wrap(lk, vm, head + "".join(shelves) + nav, extra_css=css + "body{--tabbg:rgba(10,10,10,.95);--navbg:#111;--pillbg:#333}"), {"media": shown}


def book_grid(vm, look, items, a, app):
    acc = {"audible": "#f7991c", "kindle": "#00a8e1"}.get(app, "#ff9500")
    cells = "".join(f'<div style="width:{(look.width - 48) / 2:.0f}px;margin-bottom:16px">{art(i["title"], int((look.width - 48) / 2), int((look.width - 48) / 2), 6, text=True, kind="book")}'
                    f'<div style="font-size:15px;font-weight:600;margin-top:6px;line-height:1.2">{esc(i["title"])}</div><div class="sec ell" style="font-size:13px">'
                    f'{esc(i.get("artist") or "")}</div><div style="height:3px;background:var(--sep);border-radius:2px;margin-top:6px">'
                    f'<div style="width:{look.rng.randint(0, 95)}%;height:3px;background:{acc};border-radius:2px"></div></div></div>' for i in items[:6])
    head = (f'<div style="padding:{58 if look.os == "ios" else 46}px 16px 8px" class="row"><div class="grow" style="font-size:30px;font-weight:700">Library</div>'
            f'<span class="ms" style="margin-right:14px">search</span><span class="ms">tune</span></div>'
            f'<div class="row" style="gap:8px;padding:0 16px 14px">' + "".join(
                f'<div style="padding:6px 14px;border-radius:16px;background:var(--grouped);border:1px solid var(--sep);font-size:14px">{c}</div>' for c in ["All titles", "Authors", "Collections"]) + "</div>")
    nav = (ios_tabbar([("home", "Home"), ("library_books", "Library"), ("search", "Discover"), ("person", "Profile")], 1) if look.os == "ios"
           else and_navbar([("home", "Home"), ("library_books", "Library"), ("search", "Discover"), ("person", "Profile")], 1))
    body = head + f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;padding:0 16px">{cells}</div>' + nav
    return wrap(look, vm, body, extra_css=f"body{{--accent:{acc}}}"), {"media": [i["title"] for i in items[:6]]}


def now_playing(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    np = vm.get("now_playing")
    if not np or not np.get("item"):
        return media_library(vm, look, opts)
    it = np["item"]
    W = look.width
    a = vm["app_by_id"].get(np.get("app_id")) or {}
    sz = W - 64
    pos = np.get("position_s") or 0
    dur = max(pos + 30, look.rng.randint(150, 330))
    vol = vm["settings"].get("volume", 5)
    dev = np.get("device")
    body = (f'<div style="position:absolute;inset:0;background:linear-gradient(180deg,#5b4a6b,#1c1724)"></div>'
            f'<div style="position:absolute;top:58px;left:0;right:0;text-align:center;color:#fff;font-size:13px;opacity:.8">'
            f'{esc(("PLAYING FROM " + a.get("name", "").upper()) if a else "")}</div>'
            f'<div style="position:absolute;top:96px;left:32px">{art(it.get("show") or it["title"], sz, sz, 12, text=False)}</div>'
            f'<div style="position:absolute;top:{120 + sz}px;left:32px;right:32px;color:#fff"><div class="row"><div class="grow"><div class="ell" style="font-size:22px;font-weight:700">{esc(it["title"])}</div>'
            f'<div class="ell" style="font-size:17px;opacity:.7">{esc(it.get("artist") or it.get("show") or "")}</div></div>'
            f'<span class="ms{" msf" if np.get("liked") else ""}" style="font-size:28px;color:{"#1db954" if np.get("liked") else "#fff"}">favorite</span></div>'
            f'<div style="height:4px;border-radius:2px;background:rgba(255,255,255,.3);margin-top:22px"><div style="width:{100 * pos / dur:.0f}%;height:4px;border-radius:2px;background:#fff"></div></div>'
            f'<div class="row" style="font-size:12px;opacity:.7;margin-top:6px"><div class="grow">{pos // 60}:{pos % 60:02d}</div>-{(dur - pos) // 60}:{(dur - pos) % 60:02d}</div>'
            f'<div class="row" style="justify-content:space-between;margin:12px 6px 0"><span class="ms" style="font-size:28px;opacity:.8">shuffle</span>'
            f'<span class="ms msf" style="font-size:46px">skip_previous</span><span class="ms msf" style="font-size:72px">{"pause_circle" if np.get("state") == "playing" else "play_circle"}</span>'
            f'<span class="ms msf" style="font-size:46px">skip_next</span><span class="ms" style="font-size:28px;opacity:.8">repeat</span></div>'
            f'<div class="row" style="gap:10px;margin-top:22px"><span class="ms" style="opacity:.7">volume_mute</span><div class="grow" style="height:5px;border-radius:3px;background:rgba(255,255,255,.3)">'
            f'<div style="width:{vol * 10}%;height:5px;border-radius:3px;background:#fff"></div></div><span class="ms" style="opacity:.7">volume_up</span></div>'
            f'<div style="text-align:center;margin-top:18px;font-size:13px;opacity:.8"><span class="ms" style="font-size:16px">{"speaker" if dev else "airplay"}</span> {esc(dev or "")}</div></div>')
    return wrap(look, vm, body, on_wall=True, dark_ind=True, extra_css=""), {"media": [it["title"]]}


# ----------------------------------------------------------------------------------------------- settings
SET_LABEL = {"wifi": ("Wi-Fi", "wifi"), "bluetooth": ("Bluetooth", "bluetooth"), "flashlight": ("Flashlight", "flashlight_on"),
             "do_not_disturb": ("Do Not Disturb", "do_not_disturb_on"), "airplane_mode": ("Airplane Mode", "flight"),
             "dark_mode": ("Dark Mode", "dark_mode"), "location": ("Location", "location_on"), "hotspot": ("Personal Hotspot", "wifi_tethering"),
             "night_shift": ("Night Shift", "nightlight"), "auto_rotate": ("Auto-rotate", "screen_rotation"), "captions": ("Live Captions", "closed_caption"),
             "large_text": ("Larger Text", "format_size")}


def control_centre(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    s = vm["settings"]
    ios = look.os == "ios"
    W = look.width
    if ios:
        g = 16
        cs = (W - 36 - 3 * g) / 4                       # one cell of the 4-column grid

        def cell(c, r, w_, h_, inner, bg="rgba(40,40,40,.55)", rad=None, extra=""):
            return (f'<div style="grid-column:{c}/span {w_};grid-row:{r}/span {h_};background:{bg};border-radius:{rad if rad is not None else (cs / 2 if w_ == h_ == 1 else 26)}px;'
                    f'position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;color:#fff;{extra}">{inner}</div>')

        def circ(on, ic, col):
            return (f'<div style="width:{cs * .78:.0f}px;height:{cs * .78:.0f}px;border-radius:50%;background:{col if on else "rgba(255,255,255,.25)"};display:flex;'
                    f'align-items:center;justify-content:center;color:#fff"><span class="ms msf" style="font-size:30px">{ic}</span></div>')
        conn = cell(1, 1, 2, 2, f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:{g}px;place-items:center">{circ(s.get("airplane_mode"), "flight", "#ff9500")}'
                    f'{circ(not s.get("airplane_mode"), "cell_tower", "#34c759")}{circ(s.get("wifi"), "wifi", "#007aff")}{circ(s.get("bluetooth"), "bluetooth", "#007aff")}</div>')
        np = vm.get("now_playing")
        nptxt = (f'<div class="ell" style="font-weight:600">{esc(np["item"]["title"])}</div><div class="ell" style="opacity:.7">{esc(np["item"].get("artist") or np["item"].get("show") or "")}</div>'
                 if np and np.get("item") else '<div style="opacity:.7">Not Playing</div>')
        media = cell(3, 1, 2, 2, f'<div style="position:absolute;inset:16px;display:flex;flex-direction:column;justify-content:space-between;font-size:14px">{nptxt}'
                     f'<div class="row" style="justify-content:space-around"><span class="ms msf" style="font-size:32px">fast_rewind</span><span class="ms msf" style="font-size:36px">'
                     f'{"pause" if np and np.get("state") == "playing" else "play_arrow"}</span><span class="ms msf" style="font-size:32px">fast_forward</span></div></div>')
        sq = lambda c, r, on, ic: cell(c, r, 1, 1, f'<span class="ms msf" style="font-size:30px;color:{"#000" if on else "#fff"}">{ic}</span>', "#fff" if on else "rgba(40,40,40,.55)")
        slider = lambda c, v, ic: cell(c, 3, 1, 2, f'<div style="position:absolute;left:0;right:0;bottom:0;height:{v * 10}%;background:#fff"></div>'
                                       f'<span class="ms msf" style="position:absolute;bottom:14px;left:50%;transform:translateX(-50%);color:#888;font-size:28px">{ic}</span>', rad=26)
        dnd = s.get("do_not_disturb")
        focus = cell(1, 4, 2, 1, f'<span class="ms msf" style="font-size:30px">bedtime</span>&nbsp;&nbsp;{"Do Not Disturb" if dnd else "Focus"}',
                     "#fff" if dnd else "rgba(40,40,40,.55)", rad=cs / 2, extra=f'justify-content:flex-start;padding-left:16px;font-weight:600;font-size:15px;color:{"#5856d6" if dnd else "#fff"}')
        grid = (f'<div style="position:absolute;top:96px;left:18px;right:18px;display:grid;grid-template-columns:repeat(4,{cs:.1f}px);grid-auto-rows:{cs:.1f}px;gap:{g}px">'
                f'{conn}{media}{sq(1, 3, s.get("auto_rotate") is False, "screen_lock_rotation")}{sq(2, 3, False, "screen_share")}'
                f'{slider(3, s.get("brightness", 5), "light_mode")}{slider(4, s.get("volume", 5), "volume_up")}{focus}'
                f'{sq(1, 5, s.get("flashlight"), "flashlight_on")}{sq(2, 5, False, "timer")}{sq(3, 5, False, "calculate")}{sq(4, 5, False, "photo_camera")}'
                f'{sq(1, 6, s.get("dark_mode"), "contrast")}{sq(2, 6, s.get("hotspot"), "wifi_tethering")}{sq(3, 6, s.get("captions"), "closed_caption")}{sq(4, 6, s.get("location"), "near_me")}</div>')
        body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:blur(26px) brightness(.45)"></div>{grid}')
        return wrap(look, vm, body, on_wall=True, dark_ind=True), {"settings": list(SET_LABEL)}
    # Android quick settings
    tiles = [("wifi", "Internet", "Wi-Fi" if s.get("wifi") else "Off"), ("bluetooth", "Bluetooth", "On" if s.get("bluetooth") else "Off"),
             ("flashlight", "Flashlight", ""), ("do_not_disturb", "Do Not Disturb", ""), ("airplane_mode", "Airplane mode", ""),
             ("auto_rotate", "Auto-rotate", ""), ("dark_mode", "Dark theme", ""), ("hotspot", "Hotspot", ""), ("location", "Location", ""),
             ("night_shift", "Night Light", ""), ("captions", "Live Caption", ""), ("large_text", "Font size", "")]
    look.rng.shuffle(tiles[2:])
    cells = "".join(f'<div class="row" style="width:{(W - 44) / 2:.0f}px;height:68px;border-radius:34px;background:{"#d3e3fd" if s.get(k) else "#2d3036" if look.dark else "#e3e3ea"};'
                    f'color:{"#041e49" if s.get(k) else "var(--fg)"};gap:12px;padding:0 16px"><span class="ms msf">{SET_LABEL[k][1]}</span>'
                    f'<div class="grow"><div class="ell" style="font-size:15px;font-weight:500">{lab}</div>{"<div style=font-size:13px;opacity:.75>%s</div>" % sub if sub else ""}</div></div>'
                    for k, lab, sub in tiles)
    b = s.get("brightness", 5)
    body = (f'<div style="position:absolute;inset:0;background:var(--grouped)"></div><div style="position:relative;padding:46px 14px 0">'
            f'<div class="row" style="font-size:44px;font-weight:300;padding:0 6px">{fmt_time(vm["now_hhmm"], look.clock24)}<span style="flex:1"></span>'
            f'<span class="ms" style="font-size:24px">edit</span>&nbsp;&nbsp;<span class="ms" style="font-size:24px">settings</span></div>'
            f'<div class="sec" style="padding:0 6px 14px">{WD[vm["now"].weekday()][:3]}, {MON[vm["now"].month - 1][:3]} {vm["now"].day}</div>'
            f'<div style="height:52px;border-radius:26px;background:{"#2d3036" if look.dark else "#e3e3ea"};margin-bottom:14px;position:relative;overflow:hidden">'
            f'<div style="position:absolute;left:0;top:0;bottom:0;width:{max(14, b * 10)}%;background:#a8c7fa;border-radius:26px"></div>'
            f'<span class="ms msf" style="position:absolute;left:16px;top:14px;color:#041e49">light_mode</span></div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:12px">{cells}</div></div>')
    return wrap(look, vm, body), {"settings": list(SET_LABEL)}


def settings_list(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    s = vm["settings"]
    ios = look.os == "ios"
    if ios:
        def r(ic, col, lab, right="", tog=None):
            rt = (f'<div class="toggle{" on" if tog else ""}"></div>' if tog is not None else
                  f'<span class="sec" style="font-size:17px">{esc(right)}</span><span class="ms sec" style="font-size:20px">chevron_right</span>')
            return (f'<div class="row" style="gap:14px;padding-left:16px"><div style="width:30px;height:30px;border-radius:7px;background:{col};color:#fff;display:flex;'
                    f'align-items:center;justify-content:center"><span class="ms msf" style="font-size:20px">{ic}</span></div>'
                    f'<div class="it grow" style="padding-left:0;gap:6px"><div class="grow" style="font-size:17px">{lab}</div>{rt}</div></div>')
        g1 = (r("flight", "#ff9500", "Airplane Mode", tog=s.get("airplane_mode")) + r("wifi", "#007aff", "Wi-Fi", right=("Home-5G" if s.get("wifi") else "Off"))
              + r("bluetooth", "#007aff", "Bluetooth", right=("On" if s.get("bluetooth") else "Off")) + r("cell_tower", "#34c759", "Cellular")
              + r("wifi_tethering", "#34c759", "Personal Hotspot", right=("On" if s.get("hotspot") else "Off")))
        g2 = (r("notifications", "#ff3b30", "Notifications") + r("volume_up", "#ff2d55", "Sounds &amp; Haptics")
              + r("bedtime", "#5856d6", "Focus", right=("Do Not Disturb" if s.get("do_not_disturb") else "")) + r("hourglass_bottom", "#5856d6", "Screen Time"))
        g3 = (r("settings", "#8e8e93", "General") + r("toggle_on", "#8e8e93", "Control Center") + r("light_mode", "#007aff", "Display &amp; Brightness")
              + r("accessibility_new", "#007aff", "Accessibility") + r("location_on", "#007aff", "Privacy &amp; Security"))
        prof = (f'<div class="grp"><div class="row" style="gap:14px;padding:12px 16px">{avatar(vm["user"], 58, look)}<div class="grow"><div style="font-size:20px">'
                f'{esc(vm["user"])}</div><div class="sec" style="font-size:13px">Apple Account, iCloud, and more</div></div><span class="ms sec">chevron_right</span></div></div>')
        body = (f'<div class="gwrap"></div><div style="position:relative">' + nav_title_ios("Settings", look, search=True)
                + prof + f'<div class="grp" style="padding-left:0">{g1}</div><div class="grp">{g2}</div><div class="grp">{g3}</div></div>')
        return wrap(look, vm, body, extra_css=".grp .it{min-height:44px}"), {"settings": ["airplane_mode", "wifi", "bluetooth", "hotspot", "do_not_disturb"]}
    def r(ic, lab, sub, tog=None):
        rt = f'<div class="atoggle{" on" if tog else ""}"></div>' if tog is not None else ""
        return (f'<div class="it" style="gap:20px"><span class="ms" style="color:var(--fg2)">{ic}</span><div class="grow"><div style="font-size:17px">{lab}</div>'
                f'<div class="sec" style="font-size:14px">{esc(sub)}</div></div>{rt}</div>')
    rows = (r("wifi", "Network &amp; internet", ("Wi-Fi" if s.get("wifi") else "Off") + (", Airplane mode on" if s.get("airplane_mode") else ", Hotspot on" if s.get("hotspot") else ""))
            + r("devices_other", "Connected devices", "Bluetooth, pairing" + (" (on)" if s.get("bluetooth") else " (off)"))
            + r("apps", "Apps", "Assistant, recent apps, default apps") + r("notifications", "Notifications", "Notification history, conversations")
            + r("battery_full", "Battery", f"{look.battery}%") + r("volume_up", "Sound &amp; vibration", "Volume, haptics, Do Not Disturb" + (" (on)" if s.get("do_not_disturb") else ""))
            + r("brightness_medium", "Display", "Dark theme, font size, brightness") + r("accessibility", "Accessibility", "Display, interaction, audio")
            + r("location_on", "Location", "On" if s.get("location") else "Off"))
    body = (f'<div style="padding:46px 20px 6px;font-size:32px">Settings</div><div class="srch" style="margin:6px 16px 16px"><span class="ms">search</span>Search settings</div>' + rows)
    return wrap(look, vm, body), {"settings": ["wifi", "airplane_mode", "hotspot", "bluetooth", "do_not_disturb", "location"]}


# ----------------------------------------------------------------------------------------------- home / maps / health / files
DEV_ICON = {"light": "lightbulb", "thermostat": "thermostat", "lock": "lock", "tv": "tv", "speaker": "speaker", "plug": "power",
            "kettle": "coffee_maker", "oven": "oven_gen", "fan": "mode_fan", "blinds": "blinds", "camera": "videocam", "doorbell": "doorbell",
            "vacuum": "vacuum"}


def dev_status(d) -> tuple[str, bool]:
    st = d.get("state", {})
    t = d["type"]
    if t == "light":
        return (f'{st.get("level", 100)}%' if st.get("on") else "Off"), bool(st.get("on"))
    if t == "thermostat":
        m = st.get("mode", "off")
        return (f'{m.title()} to {st.get("setpoint")}°' if m != "off" else f'Off · {st.get("current", "")}°'), m != "off"
    if t == "lock":
        return ("Locked" if st.get("locked") else "Unlocked"), bool(st.get("locked"))
    if t == "blinds":
        return ("Open" if st.get("open") else "Closed"), bool(st.get("open"))
    if t == "oven":
        return (f'On · {st.get("temperature")}°' if st.get("on") else "Off"), bool(st.get("on"))
    if t == "tv":
        return (f'On · Ch {st.get("channel")}' if st.get("on") and st.get("channel") else "On" if st.get("on") else "Off"), bool(st.get("on"))
    return ("On" if st.get("on") else "Off"), bool(st.get("on"))


def smart_home(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    devs = vm["devices"]
    ios = look.os == "ios"
    rooms: dict[str, list] = {}
    for d in devs:
        rooms.setdefault(d.get("room", "Home").title(), []).append(d)
    secs = []
    shown = []
    for room, ds in rooms.items():
        tiles = []
        for d in ds:
            stt, on = dev_status(d)
            shown.append(d["name"])
            ic = DEV_ICON.get(d["type"], "devices")
            col = {"light": "#ffcc00", "thermostat": "#ff9500", "lock": "#30b0c7", "tv": "#5856d6"}.get(d["type"], "#34c759")
            if ios:
                tiles.append(f'<div class="row" style="width:{(look.width - 42) / 2:.0f}px;min-height:64px;padding-top:6px;padding-bottom:6px;border-radius:16px;background:{"rgba(255,255,255,.92)" if on else "rgba(60,60,60,.5)"};'
                             f'color:{"#000" if on else "#fff"};padding:0 12px;gap:10px"><div style="width:36px;height:36px;border-radius:50%;background:{col if on else "rgba(255,255,255,.18)"};'
                             f'display:flex;align-items:center;justify-content:center;color:#fff"><span class="ms msf" style="font-size:22px">{ic}</span></div>'
                             f'<div class="grow"><div style="font-size:14px;font-weight:600;line-height:1.15">{esc(d["name"])}</div><div style="font-size:13px;opacity:.7">{esc(stt)}</div></div></div>')
            else:
                tiles.append(f'<div class="row" style="width:{(look.width - 44) / 2:.0f}px;height:72px;border-radius:20px;background:{"#ffdcbe" if on and not look.dark else "#5a3f2a" if on else "var(--card)"};'
                             f'padding:0 14px;gap:12px"><span class="ms msf" style="font-size:26px">{ic}</span><div class="grow"><div style="font-size:15px;font-weight:500;line-height:1.15">{esc(d["name"])}</div>'
                             f'<div class="sec" style="font-size:13px">{esc(stt)}</div></div></div>')
        secs.append(f'<div style="font-size:{19 if ios else 16}px;font-weight:{700 if ios else 500};padding:14px 16px 8px;color:{"#fff" if ios else "var(--fg)"}">{esc(room)}</div>'
                    f'<div style="display:flex;flex-wrap:wrap;gap:10px;padding:0 16px">{"".join(tiles)}</div>')
    if ios:
        body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:brightness(.6)"></div><div style="position:relative;padding-top:52px">'
                f'<div class="row" style="padding:0 16px;color:#fff;height:40px"><span class="ms">home</span><span style="flex:1"></span><span class="ms">add</span>&nbsp;&nbsp;<span class="ms">more_horiz</span></div>'
                f'<div style="font-size:34px;font-weight:700;color:#fff;padding:0 16px 4px">My Home</div>'
                f'<div class="row" style="gap:8px;padding:6px 16px">' + "".join(
                    f'<div style="padding:6px 12px;border-radius:14px;background:rgba(60,60,60,.5);color:#fff;font-size:13px"><span class="ms msf" style="font-size:15px">{ic}</span> {t}</div>'
                    for ic, t in [("thermostat", "Climate"), ("lightbulb", "Lights"), ("lock", "Security")]) + "</div>" + "".join(secs) + "</div>")
        return wrap(look, vm, body, on_wall=True, dark_ind=True), {"devices": shown}
    body = (f'<div class="row" style="padding:46px 16px 10px;gap:12px"><div class="grow" style="font-size:24px">Home</div><span class="ms">add</span>{avatar(vm["user"], 32, look)}</div>'
            f'<div class="row" style="gap:8px;padding:0 16px 6px">' + "".join(
                f'<div style="padding:8px 14px;border-radius:10px;border:1px solid var(--sep);font-size:14px">{t}</div>' for t in ["Favorites", "Devices", "Automations"]) + "</div>"
            + "".join(secs) + and_navbar([("star", "Favorites"), ("devices", "Devices"), ("auto_awesome", "Automations"), ("settings", "Settings")], 1))
    return wrap(look, vm, body), {"devices": shown}


def map_bg(seed: str, w: int, h: int, dark: bool) -> str:
    r = random.Random(seed)
    land, road, park, water = (("#2c2f33", "#4a4d52", "#2f3d33", "#1f2b3a") if dark else ("#f1efe9", "#ffffff", "#cfe8c4", "#aad3f0"))
    parts = [f'<rect width="{w}" height="{h}" fill="{land}"/>']
    for _ in range(3):
        parts.append(f'<rect x="{r.randint(0, w)}" y="{r.randint(0, h)}" width="{r.randint(60, 160)}" height="{r.randint(50, 140)}" rx="12" fill="{park}"/>')
    parts.append(f'<path d="M{r.randint(-50, 0)},{r.randint(0, h)} C{w / 3},{r.randint(0, h)} {2 * w / 3},{r.randint(0, h)} {w + 50},{r.randint(0, h)}" '
                 f'stroke="{water}" stroke-width="{r.randint(20, 50)}" fill="none"/>')
    for i in range(14):
        if i % 2:
            x = r.randint(0, w)
            parts.append(f'<line x1="{x}" y1="0" x2="{x + r.randint(-80, 80)}" y2="{h}" stroke="{road}" stroke-width="{r.choice([4, 6, 10])}"/>')
        else:
            y = r.randint(0, h)
            parts.append(f'<line x1="0" y1="{y}" x2="{w}" y2="{y + r.randint(-80, 80)}" stroke="{road}" stroke-width="{r.choice([4, 6, 10])}"/>')
    parts.append(f'<line x1="0" y1="{r.randint(0, h)}" x2="{w}" y2="{r.randint(0, h)}" stroke="{"#c9a93b" if not dark else "#7a6a2e"}" stroke-width="9"/>')
    return f'<svg width="{w}" height="{h}" style="position:absolute;inset:0">{"".join(parts)}</svg>'


def maps(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    places = vm["places"]
    ios = look.os == "ios"
    W, H = look.width, look.height
    shown = [p["name"] for p in places]
    pins = "".join(f'<div style="position:absolute;left:{look.rng.randint(30, W - 50)}px;top:{look.rng.randint(120, int(H * 0.45))}px;color:#ea4335">'
                   f'<span class="ms msf" style="font-size:34px">location_on</span></div>' for _ in places[:4])
    me = f'<div style="position:absolute;left:{W // 2 - 9}px;top:{int(H * 0.36)}px;width:18px;height:18px;border-radius:50%;background:#1a73e8;border:3px solid #fff;box-shadow:0 0 0 12px rgba(26,115,232,.18)"></div>'
    rows = "".join(f'<div class="row" style="gap:12px;padding:10px 16px"><div style="width:38px;height:38px;border-radius:50%;background:{"#e8f0fe" if not look.dark else "#29384d"};'
                   f'color:#1a73e8;display:flex;align-items:center;justify-content:center"><span class="ms msf">{"home" if p["name"].lower() == "home" else "work" if p["name"].lower() == "work" else "star" if i < 4 else "schedule"}</span></div>'
                   f'<div class="grow" style="border-bottom:.5px solid var(--sep);padding-bottom:8px"><div class="ell" style="font-size:16px;font-weight:500">{esc(p["name"])}</div>'
                   f'<div class="ell sec" style="font-size:14px">{esc(p.get("address", ""))}</div></div></div>' for i, p in enumerate(places[:8]))
    sheet_top = int(H * (0.5 if len(places) <= 5 else 0.36))
    if ios:
        sheet = (f'<div style="position:absolute;left:0;right:0;top:{sheet_top}px;bottom:0;background:var(--grouped);border-radius:14px 14px 0 0;box-shadow:0 -2px 12px rgba(0,0,0,.15)">'
                 f'<div style="width:36px;height:5px;border-radius:3px;background:var(--sep);margin:6px auto"></div>'
                 f'<div class="row" style="margin:4px 16px 12px;height:38px;border-radius:10px;background:var(--search);padding:0 10px;gap:6px;color:var(--fg2)">'
                 f'<span class="ms" style="font-size:20px">search</span>Search Maps<span style="flex:1"></span>{avatar(vm["user"], 28, look)}</div>'
                 f'<div style="font-size:20px;font-weight:700;padding:0 16px 4px">Places</div>{rows}</div>')
    else:
        sheet = (f'<div style="position:absolute;left:12px;right:12px;top:48px;height:52px;border-radius:26px;background:var(--card);box-shadow:0 1px 4px rgba(0,0,0,.25);'
                 f'display:flex;align-items:center;padding:0 16px;gap:12px;color:var(--fg2)"><span class="ms msf" style="color:#ea4335">location_on</span>Search here<span style="flex:1"></span>'
                 f'<span class="ms">mic</span>{avatar(vm["user"], 30, look)}</div>'
                 f'<div style="position:absolute;left:0;right:0;top:{sheet_top}px;bottom:0;background:var(--card);border-radius:24px 24px 0 0;box-shadow:0 -2px 12px rgba(0,0,0,.15)">'
                 f'<div style="width:32px;height:4px;border-radius:2px;background:var(--sep);margin:10px auto"></div><div style="font-size:18px;font-weight:500;padding:4px 16px">Saved</div>{rows}</div>'
                 + and_navbar([("explore", "Explore"), ("near_me", "Go"), ("bookmark", "Saved"), ("add_circle", "Contribute")], 2))
    body = map_bg(vm["city"] + str(vm["state_id"]), W, sheet_top + 30, look.dark) + pins + me + sheet
    return wrap(look, vm, body, on_wall=False), {"places": shown}


def medications(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    app = opts.get("app_key", "ios_health")
    meds = vm["meds"]
    ios = look.os == "ios"
    shown = [m["drug"] for m in meds]
    pharmacy = app in ("cvs", "walgreens")
    COLS = ["#5ac8fa", "#ff9500", "#34c759", "#ff2d55", "#af52de", "#ffcc00"]

    def when(m):
        ts = m.get("times") or []
        return ", ".join(fmt_time(t, look.clock24, ampm=True) for t in ts) if ts else "As needed"
    if pharmacy:
        brand = {"cvs": ("#cc0000", "CVS Pharmacy"), "walgreens": ("#e31837", "Walgreens")}[app]
        rows = "".join(f'<div style="margin:0 14px 12px;padding:14px 16px;border-radius:12px;background:var(--card);border:1px solid var(--sep)">'
                       f'<div class="row"><b class="grow" style="font-size:17px"><span>{esc(m["drug"])}</span> {esc(m.get("dose", ""))}</b>'
                       f'<span style="font-size:13px;padding:3px 8px;border-radius:10px;background:{"#e6f4ea" if m.get("refills_left", 0) else "#fce8e6"};color:{"#137333" if m.get("refills_left", 0) else "#c5221f"}">'
                       f'{m.get("refills_left", 0)} refill{"s" if m.get("refills_left", 0) != 1 else ""} left</span></div>'
                       f'<div class="sec" style="font-size:14px;margin-top:4px">Rx #{look.rng.randint(1000000, 9999999)} · Last filled {MON[look.rng.randint(0, 11)][:3]} {look.rng.randint(1, 28)}</div></div>' for m in meds)
        body = (f'<div style="background:{brand[0]};color:#fff;padding:{56 if ios else 44}px 16px 14px"><div class="row"><b style="font-size:20px" class="grow">{brand[1]}</b>'
                f'<span class="ms">shopping_cart</span></div><div style="font-size:24px;font-weight:600;margin-top:10px">Prescriptions</div></div>'
                f'<div class="row" style="gap:8px;padding:12px 14px">' + "".join(
                    f'<div style="padding:6px 14px;border-radius:16px;border:1px solid var(--sep);font-size:14px">{t}</div>' for t in ["Active", "Ready", "History"]) + "</div>" + rows)
        return wrap(look, vm, body, on_wall=True, extra_css="body .sb{color:#fff !important}"), {"meds": shown}
    rows = "".join(f'<div class="row" style="gap:14px;padding:12px 16px;border-bottom:.5px solid var(--sep)"><div style="width:44px;height:44px;border-radius:50%;'
                   f'background:{COLS[i % 6]}33;display:flex;align-items:center;justify-content:center"><span class="ms msf" style="color:{COLS[i % 6]};font-size:26px">pill</span></div>'
                   f'<div class="grow"><div style="font-size:17px;font-weight:600">{esc(m["drug"])}</div><div class="sec" style="font-size:14px">{esc(m.get("dose", ""))} · {esc(when(m))}</div></div>'
                   f'<span class="ms sec">chevron_right</span></div>' for i, m in enumerate(meds))
    title = "Medications" if app != "medisafe" else "Medications"
    if ios and app == "ios_health":
        body = (f'<div class="gwrap"></div><div style="position:relative">' + nav_title_ios(title, look, left='<span class="ms">chevron_left</span>Browse', right="Edit", search=False)
                + f'<div style="font-size:22px;font-weight:700;padding:4px 16px 8px">Your Medications</div><div class="grp">{rows}</div>'
                + '<div class="grp" style="padding:12px 16px;color:var(--accent);font-size:17px">Add Medication</div></div>')
        return wrap(look, vm, body), {"meds": shown}
    head = (f'<div style="background:{"#3d5afe" if app == "medisafe" else look.accent};color:#fff;padding:{56 if ios else 44}px 16px 18px">'
            f'<div class="row"><span class="ms">menu</span><b class="grow" style="font-size:20px;margin-left:14px">{"Medisafe" if app == "medisafe" else "Meds"}</b><span class="ms">notifications</span></div>'
            f'<div style="font-size:15px;margin-top:12px;opacity:.85">{WD[vm["now"].weekday()]}, {MON[vm["now"].month - 1]} {vm["now"].day}</div></div>')
    body = head + f'<div style="font-size:15px;font-weight:600;padding:14px 16px 4px" class="sec">MEDS CABINET</div>' + rows + \
        '<div class="fab" style="bottom:40px;border-radius:28px"><span class="ms">add</span>Add a med</div>'
    return wrap(look, vm, body, on_wall=True, extra_css="body .sb{color:#fff !important}"), {"meds": shown}


def files_app(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    files = vm["files"]
    folder = vm["focus_folder"]
    ios = look.os == "ios"
    rng = look.rng
    if folder:
        fs = [f for f in files if f["folder"] == folder]
        title = folder.split("/")[-1]
    else:
        fs = sorted(files, key=lambda f: f.get("modified", ""), reverse=True)
        title = "Recents"
    subfolders = sorted({p for p in vm["folders"] if folder and p.startswith(folder + "/") and p.count("/") == folder.count("/") + 1})
    grid = rng.random() < 0.5
    shown = [f["name"] for f in fs]
    n_items = 12 if grid else int((look.height - 240) / 62)
    fs = fs[:n_items]
    shown = [f["name"] for f in fs]

    def meta(f):
        m = pdt(f["modified"])
        sz = f.get("size_kb", 0)
        return f'{m.month}/{m.day}/{m.strftime("%y")} · {sz / 1024:.1f} MB' if sz >= 1024 else f'{m.month}/{m.day}/{m.strftime("%y")} · {sz} KB'
    if grid:
        cells = "".join(f'<div style="width:33.3%;text-align:center;margin-bottom:18px;padding:0 6px">{file_icon(sf, 78, folder=True)}'
                        f'<div style="font-size:13px;line-height:1.2">{esc(sf.split("/")[-1])}</div></div>' for sf in subfolders)
        cells += "".join(f'<div style="width:33.3%;text-align:center;margin-bottom:18px;padding:0 6px">{file_icon(f["name"], 78)}'
                         f'<div style="font-size:13px;line-height:1.2;max-height:32px;overflow:hidden">{esc(f["name"])}</div>'
                         f'<div class="sec" style="font-size:11px">{esc(meta(f).split(" · ")[0])}</div></div>' for f in fs)
        content = f'<div style="display:flex;flex-wrap:wrap;padding:6px 8px">{cells}</div>'
    else:
        rows = "".join(f'<div class="row" style="gap:12px;padding:0 16px;height:calc(62px*var(--rh))">{file_icon(sf, 40, folder=True)}<div class="grow" style="border-bottom:.5px solid var(--sep);padding:10px 0">'
                       f'<div style="font-size:16px">{esc(sf.split("/")[-1])}</div><div class="sec" style="font-size:13px">Folder</div></div></div>' for sf in subfolders)
        rows += "".join(f'<div class="row" style="gap:12px;padding:0 16px;height:calc(62px*var(--rh))">{file_icon(f["name"], 40)}<div class="grow" style="border-bottom:.5px solid var(--sep);padding:10px 0">'
                        f'<div class="ell" style="font-size:16px">{esc(f["name"])}</div><div class="sec" style="font-size:13px">{esc(meta(f))}</div></div></div>' for f in fs)
        content = rows
    if ios:
        head = nav_title_ios(title, look, left='<span class="ms">chevron_left</span>Browse' if folder else "", right='<span class="ms">more_horiz</span>')
        body = head + content + ios_tabbar([("schedule", "Recents"), ("folder_shared", "Shared"), ("folder", "Browse")], 0 if not folder else 2)
    else:
        head = (f'<div class="top"><div class="srch"><span class="ms">search</span>Search in Files<span style="flex:1"></span>{avatar(vm["user"], 30, look)}</div></div>'
                f'<div style="font-size:22px;padding:4px 20px 10px">{esc(title)}</div>')
        body = head + content + and_navbar([("delete_sweep", "Clean"), ("folder", "Browse"), ("swap_horiz", "Share")], 1)
    return wrap(look, vm, body), {"files": shown}


def meetings(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Zoom / Teams / Meet phone app: upcoming meetings list from the calendar (online and not)."""
    app = opts.get("app_key", "zoom")
    now = vm["now"]
    evs = [e for e in sorted(vm["events"], key=lambda e: e["start"]) if pdt(e["end"]) >= now][:8]
    shown = [e["title"] for e in evs]
    brand = {"zoom": "#0b5cff", "ms_teams": "#5b5fc7", "google_meet": "#00897b", "skype": "#0078d4", "ios_facetime": "#34c759"}.get(app, look.accent)
    rows, lastday = [], None
    for e in evs:
        s, en = pdt(e["start"]), pdt(e["end"])
        if s.date() != lastday:
            lbl = "Today" if s.date() == now.date() else "Tomorrow" if (s.date() - now.date()).days == 1 else f"{WD[s.weekday()]}, {MON[s.month - 1][:3]} {s.day}"
            rows.append(f'<div class="sec" style="font-size:14px;font-weight:600;padding:14px 16px 6px">{lbl}</div>')
            lastday = s.date()
        rows.append(f'<div class="row" style="gap:12px;padding:10px 16px;border-bottom:.5px solid var(--sep)"><div style="width:70px" class="sec">'
                    f'<div style="font-size:15px;color:var(--fg)">{esc(hhmm(s, look))}</div><div style="font-size:13px">{esc(hhmm(en, look))}</div></div>'
                    f'<div class="grow"><div class="ell" style="font-size:16px;font-weight:500">{esc(e["title"])}</div><div class="sec ell" style="font-size:13px">'
                    f'{esc(", ".join(e.get("attendees", [])[:3]) or e.get("location") or "")}</div></div>'
                    f'{"<div style=padding:6px_14px;border-radius:8px;background:var(--grouped);border:1px_solid_var(--sep);font-size:14px>Join</div>".replace("_", " ") if e.get("online") else ""}</div>')
    name = {"zoom": "Meetings", "ms_teams": "Calendar", "google_meet": "Meet", "skype": "Calendar"}.get(app, "Meetings")
    head = (f'<div style="padding:{56 if look.os == "ios" else 44}px 16px 8px" class="row"><div class="grow" style="font-size:26px;font-weight:700">{name}</div>'
            f'<span class="ms" style="color:{brand}">calendar_add_on</span></div>'
            f'<div class="row" style="gap:18px;padding:8px 16px 14px">' + "".join(
                f'<div style="text-align:center;font-size:12px"><div style="width:56px;height:56px;border-radius:16px;background:{c};color:#fff;display:flex;'
                f'align-items:center;justify-content:center;margin-bottom:4px"><span class="ms msf" style="font-size:28px">{ic}</span></div>{t}</div>'
                for ic, t, c in [("videocam", "New meeting", "#ff742e"), ("add_box", "Join", brand), ("calendar_month", "Schedule", brand), ("present_to_all", "Share", brand)]) + "</div>")
    tabs = [("home", "Home"), ("chat", "Team Chat"), ("calendar_month", "Meetings"), ("more_horiz", "More")]
    nav = ios_tabbar(tabs, 2) if look.os == "ios" else and_navbar(tabs, 2)
    return wrap(look, vm, head + "".join(rows) + nav, extra_css=f"body{{--accent:{brand}}}"), {"events": shown}


def browser(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Browser start page (favourites + frequently visited); never a search for the user's request."""
    sites = ["Google", "YouTube", "Wikipedia", "Weather", "Amazon", "ESPN", "CNN", "Yelp"]
    look.rng.shuffle(sites)
    tiles = "".join(f'<div style="width:25%;text-align:center;margin-bottom:18px;font-size:12px"><div style="width:58px;height:58px;border-radius:14px;'
                    f'background:var(--card);border:1px solid var(--sep);margin:0 auto 6px;display:flex;align-items:center;justify-content:center;font-size:24px;'
                    f'font-weight:700;color:{["#4285f4", "#ea4335", "#222", "#ff9500", "#ff9900", "#d00", "#c00", "#d32323"][i]}">{s[0]}</div>{s}</div>'
                    for i, s in enumerate(sites))
    ios = look.os == "ios"
    body = (f'<div class="gwrap"></div><div style="position:relative;padding-top:70px"><div style="font-size:22px;font-weight:700;padding:0 20px 14px">Favorites</div>'
            f'<div style="display:flex;flex-wrap:wrap;padding:0 8px">{tiles}</div></div>'
            f'<div class="row" style="position:absolute;left:12px;right:12px;bottom:{70 if ios else 30}px;height:48px;border-radius:14px;background:var(--card);'
            f'box-shadow:0 2px 10px rgba(0,0,0,.15);padding:0 14px;gap:10px;color:var(--fg2)"><span class="ms">search</span>Search or enter website name<span style="flex:1"></span><span class="ms">mic</span></div>')
    return wrap(look, vm, body), {}


def compose(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """New message / new email sheet (the focused window "New message to X"), keyboard up; text typed so far."""
    w = next((w for w in vm["windows"] if w.get("focused")), None) or (vm["windows"][-1] if vm["windows"] else {})
    title = w.get("title") or "New Message"
    to = title.split(" to ", 1)[1] if " to " in title else ""
    text = w.get("content") or ""
    ios = look.os == "ios"
    mail = opts.get("app_key") in ("ios_mail", "gmail", "ms_outlook", "windows_mail")
    acc = look.accent
    head = (f'<div style="padding-top:{58 if ios else 46}px"><div class="row" style="padding:0 16px 10px;font-size:17px">'
            f'<span style="color:{acc}">Cancel</span><b class="grow" style="text-align:center">{"New Message" if not mail else "New Email"}</b>'
            f'<span class="ms" style="color:{acc}">{"send" if mail else ""}</span></div>'
            f'<div class="row" style="padding:10px 16px;border-top:.5px solid var(--sep);border-bottom:.5px solid var(--sep);font-size:16px;gap:8px">'
            f'<span class="sec">To:</span>{"<span style=color:%s;background:%s22;padding:2px_8px;border-radius:12px>%s</span>".replace("_", " ") % (acc, acc, esc(to)) if to else ""}</div>'
            + (f'<div style="padding:10px 16px;border-bottom:.5px solid var(--sep);font-size:16px" class="sec">Subject:</div>' if mail else "") + "</div>")
    body_txt = f'<div style="padding:14px 16px;font-size:17px;min-height:120px">{esc(text)}<span style="border-left:2px solid {acc};margin-left:1px"></span></div>'
    keys = "".join(f'<div class="row" style="justify-content:center;gap:6px;margin:8px 0">' + "".join(
        f'<div style="width:{(look.width - 70) / 10:.0f}px;height:42px;border-radius:6px;background:{"#6b6b6b" if look.dark else "#fff"};box-shadow:0 1px 0 rgba(0,0,0,.3);'
        f'display:flex;align-items:center;justify-content:center;font-size:22px">{k}</div>' for k in row) + "</div>" for row in ["qwertyuiop", "asdfghjkl", "zxcvbnm"])
    kb = (f'<div style="position:absolute;left:0;right:0;bottom:0;height:300px;background:{"#2b2b2d" if look.dark else "#d1d3d9"};padding-top:8px">{keys}'
          f'<div class="row" style="justify-content:center;gap:6px;margin:8px 0"><div style="width:90px;height:42px;border-radius:6px;background:{"#4a4a4c" if look.dark else "#abb0ba"}"></div>'
          f'<div style="width:{look.width - 220:.0f}px;height:42px;border-radius:6px;background:{"#6b6b6b" if look.dark else "#fff"};display:flex;align-items:center;justify-content:center;font-size:16px">space</div>'
          f'<div style="width:90px;height:42px;border-radius:6px;background:{acc};color:#fff;display:flex;align-items:center;justify-content:center;font-size:15px">return</div></div></div>')
    return wrap(look, vm, head + body_txt + kb), {"contacts": [to] if to else []}


def generic_app(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Any app without its own template (PayPal, Uber, Camera, ...): the app open, its logo + name in the top bar,
    generic content cards. The entity it shows is the app itself."""
    a = vm["app_by_id"].get(opts.get("app_id")) or {}
    rng = look.rng
    ios = look.os == "ios"
    logo = logo_src(a.get("logo_key"), a.get("name", ""), look.os, "ios" if ios else "android", 120 if ios else 96)
    cards = "".join(f'<div style="margin:0 16px 14px;padding:14px;border-radius:16px;background:var(--card);border:1px solid var(--sep)">'
                    f'{art(a.get("name", "") + str(i), look.width - 62, rng.choice([90, 120, 150]), 10, text=False) if i % 2 == 0 else ""}'
                    f'<div style="font-weight:600;font-size:16px;margin:10px 0 6px">{rng.choice(["For you", "Recent", "Activity", "Get started", "Nearby", "Your account", "Updates"])}</div>'
                    f'<div style="height:9px;border-radius:5px;background:var(--sep);width:{rng.randint(50, 90)}%;margin:6px 0"></div>'
                    f'<div style="height:9px;border-radius:5px;background:var(--sep);width:{rng.randint(30, 70)}%"></div></div>' for i in range(4))
    head = (f'<div class="row" style="padding:{58 if ios else 46}px 16px 12px;gap:12px"><img src="{logo}" style="width:34px;height:34px">'
            f'<div class="grow" style="font-size:24px;font-weight:700">{esc(a.get("name", ""))}</div><span class="ms">search</span>{avatar(vm["user"], 30, look)}</div>')
    tabs = [("home", "Home"), ("search", "Search"), ("notifications", "Activity"), ("person", "Account")]
    nav = ios_tabbar(tabs, 0) if ios else and_navbar(tabs, 0)
    return wrap(look, vm, head + cards + nav), {"apps": [a.get("name", "")]}


def keypad(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Phone app dial pad (focus `keypad`), empty number field."""
    ios = look.os == "ios"
    keys = [("1", ""), ("2", "ABC"), ("3", "DEF"), ("4", "GHI"), ("5", "JKL"), ("6", "MNO"), ("7", "PQRS"), ("8", "TUV"), ("9", "WXYZ"),
            ("*", ""), ("0", "+"), ("#", "")]
    sz = 78 if ios else 72
    cells = "".join(f'<div style="width:33.3%;display:flex;justify-content:center;margin-bottom:16px"><div style="width:{sz}px;height:{sz}px;border-radius:50%;'
                    f'background:{("#333" if look.dark else "#e5e5e5") if ios else "var(--grouped)"};display:flex;flex-direction:column;align-items:center;justify-content:center">'
                    f'<div style="font-size:34px;line-height:1">{d}</div><div style="font-size:10px;font-weight:600;letter-spacing:2px">{l}</div></div></div>' for d, l in keys)
    body = (f'<div style="position:absolute;left:0;right:0;top:{int(look.height * .3)}px;padding:0 {40 if ios else 30}px"><div style="display:flex;flex-wrap:wrap">{cells}</div>'
            f'<div style="display:flex;justify-content:center"><div style="width:{sz}px;height:{sz}px;border-radius:50%;background:#34c759;display:flex;align-items:center;'
            f'justify-content:center;color:#fff"><span class="ms msf" style="font-size:36px">call</span></div></div></div>')
    if ios:
        body += ios_tabbar([("star", "Favorites"), ("schedule", "Recents"), ("account_circle", "Contacts"), ("dialpad", "Keypad"), ("voicemail", "Voicemail")], 3)
    else:
        body += and_navbar([("star", "Favorites"), ("schedule", "Recents"), ("contacts", "Contacts"), ("dialpad", "Keypad")], 3)
    return wrap(look, vm, body), {}


def display_settings(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Settings > Display & Brightness / Display (focus `display`): appearance, brightness, Night Shift, text size."""
    s = vm["settings"]
    ios = look.os == "ios"
    b = s.get("brightness", 5)
    if ios:
        tog = lambda on: f'<div class="toggle{" on" if on else ""}"></div>'
        ap = "".join(f'<div style="text-align:center;font-size:15px"><div style="width:80px;height:150px;border-radius:12px;margin:0 auto 8px;background:{bg};border:1px solid var(--sep)"></div>{t}'
                     f'<div style="width:22px;height:22px;border-radius:50%;margin:6px auto 0;border:2px solid {"var(--accent)" if on else "var(--sep)"};background:{"var(--accent)" if on else "transparent"}"></div></div>'
                     for t, bg, on in [("Light", "#f2f2f7", not s.get("dark_mode")), ("Dark", "#1c1c1e", s.get("dark_mode"))])
        body = (f'<div class="gwrap"></div><div style="position:relative">' + nav_title_ios("Display &amp; Brightness", look, left='<span class="ms">chevron_left</span>Settings', search=False, large=False)
                + f'<div style="font-size:13px;padding:8px 32px" class="sec">APPEARANCE</div><div class="grp" style="padding:18px 0"><div class="row" style="justify-content:space-around">{ap}</div></div>'
                + f'<div style="font-size:13px;padding:0 32px 6px" class="sec">BRIGHTNESS</div><div class="grp"><div class="row" style="gap:12px;padding:14px 16px"><span class="ms msf sec">light_mode</span>'
                f'<div class="grow" style="height:4px;border-radius:2px;background:var(--sep)"><div style="width:{b * 10}%;height:4px;background:var(--accent);border-radius:2px"></div></div><span class="ms msf">light_mode</span></div>'
                f'<div class="it" style="padding-left:16px"><div class="grow">True Tone</div>{tog(True)}</div></div>'
                f'<div class="grp"><div class="it" style="padding-left:16px"><div class="grow">Night Shift</div><span class="sec">{"On" if s.get("night_shift") else "Off"}</span><span class="ms sec">chevron_right</span></div>'
                f'<div class="it" style="padding-left:16px"><div class="grow">Auto-Lock</div><span class="sec">30 seconds</span><span class="ms sec">chevron_right</span></div></div>'
                f'<div class="grp"><div class="it" style="padding-left:16px"><div class="grow">Text Size</div><span class="ms sec">chevron_right</span></div>'
                f'<div class="it" style="padding-left:16px"><div class="grow">Bold Text</div>{tog(s.get("large_text"))}</div></div></div>')
        return wrap(look, vm, body, extra_css=".grp .it{min-height:46px;font-size:17px}"), {"settings": ["dark_mode", "night_shift", "large_text"]}
    r = lambda lab, sub, tog=None: (f'<div class="it" style="gap:16px"><div class="grow"><div style="font-size:17px">{lab}</div><div class="sec" style="font-size:14px">{sub}</div></div>'
                                    + (f'<div class="atoggle{" on" if tog else ""}"></div>' if tog is not None else "") + "</div>")
    body = (f'<div class="row" style="padding:46px 20px 6px;gap:20px"><span class="ms">arrow_back</span><div style="font-size:26px">Display</div></div>'
            f'<div class="hdr">Brightness</div>' + r("Brightness level", f"{b * 10}%") + r("Adaptive brightness", "Optimise brightness for the light", True)
            + '<div class="hdr">Appearance</div>' + r("Dark theme", "Will never turn on automatically" if not s.get("dark_mode") else "On", s.get("dark_mode"))
            + r("Font size and text", "Default" if not s.get("large_text") else "Large") + r("Night Light", "On" if s.get("night_shift") else "Off", s.get("night_shift"))
            + '<div class="hdr">Other display controls</div>' + r("Auto-rotate screen", "", s.get("auto_rotate")) + r("Screen timeout", "After 30 seconds of inactivity"))
    return wrap(look, vm, body), {"settings": ["dark_mode", "night_shift", "large_text", "auto_rotate"]}
