"""Desktop screen templates (Windows-11-like and macOS-like) for the VoiceCmd screenshots.

Same contract as voicecmd_phone: builder(vm, look, opts) -> (html, shown). The desktop is drawn as wallpaper +
desktop icons + open windows (z-order: focused on top, minimised ones only in the taskbar / Dock) + taskbar or menu
bar and Dock. `view == app` draws that app's window large in front; `view == home` opens the Start menu / Launchpad.
"""
from __future__ import annotations

import datetime as dt
import random

from hbf.render.voicecmd_phone import DEV_ICON, MON, WD, dev_status, hhmm, pdt, rel_day
from hbf.render.voicecmd_ui import Look, art, avatar, esc, file_icon, fmt_time, logo_src, page

WIN_CSS = """
.win{position:absolute;background:var(--card);border-radius:8px;box-shadow:0 12px 40px rgba(0,0,0,.35),0 0 0 1px rgba(0,0,0,.12);overflow:hidden;display:flex;flex-direction:column}
.tb{height:34px;display:flex;align-items:center;flex-shrink:0;font-size:12px}
.mac .tb{height:30px;justify-content:center;position:relative;background:var(--grouped);border-bottom:1px solid var(--sep);font-weight:600;font-size:13px}
.lights{position:absolute;left:12px;top:9px;display:flex;gap:8px}
.lights i{width:12px;height:12px;border-radius:50%;display:block}
.wctl{margin-left:auto;display:flex}
.wctl span{width:46px;text-align:center;font-size:16px;color:var(--fg)}
.cnt{flex:1;position:relative;overflow:hidden}
.inact .tb{opacity:.75}
.lines div{height:9px;border-radius:4px;background:var(--sep);margin:10px 0}
"""


def win_logo(a, look, size=16):
    if not a:
        return ""
    return f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "desktop", 32 if size <= 24 else 64)}" style="width:{size}px;height:{size}px">'


def frame(look: Look, x, y, w, h, title, a, content, active=True, z=1) -> str:
    if look.os == "macos":
        tb = (f'<div class="tb"><div class="lights"><i style="background:{"#ff5f57" if active else "#ccc"}"></i><i style="background:{"#febc2e" if active else "#ccc"}"></i>'
              f'<i style="background:{"#28c840" if active else "#ccc"}"></i></div>{esc(title)}</div>')
    else:
        tb = (f'<div class="tb" style="padding-left:12px;gap:8px">{win_logo(a, look)}<span class="ell">{esc(title)}</span>'
              f'<div class="wctl"><span class="ms">remove</span><span class="ms" style="font-size:13px">crop_square</span><span class="ms">close</span></div></div>')
    return (f'<div class="win{"" if active else " inact"}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;z-index:{z}">{tb}'
            f'<div class="cnt">{content}</div></div>')


# ----------------------------------------------------------------------------------------------- app contents
def c_lines(rng, n=10, pad=24):
    return f'<div class="lines" style="padding:{pad}px">' + "".join(f'<div style="width:{rng.randint(35, 96)}%"></div>' for _ in range(n)) + "</div>"


def c_word(vm, look, w, title, content_text, app_key="ms_word"):
    rng = look.rng
    col = {"ms_word": "#185abd", "windows_wordpad": "#2b579a", "macos_pages": "#f59e0b", "google_docs": "#1a73e8"}.get(app_key, "#185abd")
    tabs = "".join(f'<span style="margin-right:18px;{"border-bottom:2px solid " + col + ";padding-bottom:4px;font-weight:600" if t == "Home" else ""}">{t}</span>'
                   for t in ["File", "Home", "Insert", "Draw", "Design", "Layout", "References", "Review", "View"])
    ribbon = (f'<div style="padding:8px 14px 0;font-size:12px;border-bottom:1px solid var(--sep)">{tabs}</div>'
              f'<div class="row" style="gap:14px;padding:8px 14px;border-bottom:1px solid var(--sep);font-size:12px">'
              + "".join(f'<span class="ms" style="font-size:18px">{ic}</span>' for ic in ["content_paste", "undo", "format_bold", "format_italic", "format_underlined",
                                                                                        "format_color_text", "format_list_bulleted", "format_list_numbered", "format_align_left",
                                                                                        "format_align_center", "title"])
              + '<span style="border:1px solid var(--sep);padding:2px 30px 2px 6px">Aptos (Body)</span><span style="border:1px solid var(--sep);padding:2px 8px">12</span></div>')
    para = esc(content_text) if content_text else ""
    body = (f'<div style="background:{"#1f1f1f" if look.dark else "#e8e8e8"};position:absolute;inset:{70}px 0 0 0;overflow:hidden">'
            f'<div style="width:{min(680, w - 80)}px;margin:22px auto;background:{"#2b2b2b" if look.dark else "#fff"};min-height:900px;padding:60px 70px;font-family:serif;font-size:15px;line-height:1.6;'
            f'box-shadow:0 1px 4px rgba(0,0,0,.2)"><div>{para}<span style="border-left:1.5px solid var(--fg);margin-left:1px"></span></div>'
            + (c_lines(rng, rng.randint(4, 9), 0) if not para and rng.random() < .3 else "") + "</div></div>")
    return ribbon + body


def c_excel(vm, look, w, title):
    rng = look.rng
    cols = "ABCDEFGHIJKL"
    head = "".join(f'<td style="background:var(--grouped);text-align:center;color:var(--fg2)">{c}</td>' for c in cols)
    labels = ["Rent", "Utilities", "Groceries", "Insurance", "Phone", "Internet", "Transport", "Savings", "Dining", "Medical", "Gifts", "Other"]
    rows = []
    for r in range(1, 26):
        cells = []
        for ci, c in enumerate(cols):
            v = ""
            if r == 1 and ci < 5:
                v = ["Category", "Jan", "Feb", "Mar", "Total"][ci]
            elif 1 < r < 14 and ci == 0:
                v = labels[r - 2]
            elif 1 < r < 14 and 0 < ci < 5:
                v = f"{rng.randint(20, 1500):,}"
            cells.append(f'<td style="{"font-weight:600" if r == 1 else ""}">{v}</td>')
        rows.append(f'<tr><td style="background:var(--grouped);text-align:center;color:var(--fg2)">{r}</td>{"".join(cells)}</tr>')
    ribbon = (f'<div style="padding:8px 14px;font-size:12px;border-bottom:1px solid var(--sep)">' + "".join(
        f'<span style="margin-right:18px;{"border-bottom:2px solid #107c41;font-weight:600" if t == "Home" else ""}">{t}</span>' for t in ["File", "Home", "Insert", "Page Layout", "Formulas", "Data", "Review", "View"])
        + '</div><div class="row" style="gap:8px;padding:4px 10px;font-size:12px;border-bottom:1px solid var(--sep)"><span style="width:60px;border:1px solid var(--sep);padding:1px 4px">A1</span><i>fx</i></div>')
    return ribbon + (f'<table style="border-collapse:collapse;font-size:12px;width:100%" cellpadding="0"><style>.cnt td{{border:1px solid var(--sep);height:21px;padding:0 5px;min-width:70px}}</style>'
                     f'<tr><td style="background:var(--grouped);width:36px"></td>{head}</tr>{"".join(rows)}</table>')


def c_pdf(vm, look, w, title, f):
    """PDF viewer: toolbar, page thumbnails, one page with a heading (the file name) and body lines / a table."""
    rng = look.rng
    name = (f or {}).get("name", title).rsplit(".", 1)[0]
    tb = (f'<div class="row" style="gap:16px;padding:6px 14px;border-bottom:1px solid var(--sep);font-size:12px">'
          + "".join(f'<span class="ms" style="font-size:18px">{ic}</span>' for ic in ["menu", "print", "search", "zoom_out", "zoom_in", "draw", "comment", "share"])
          + f'<span class="sec">1 / {rng.randint(2, 9)}</span><span class="sec">{rng.choice([75, 100, 125])}%</span></div>')
    thumbs = "".join(f'<div style="width:70px;height:92px;background:#fff;border:{2 if i == 0 else 1}px solid {"#0f6cbd" if i == 0 else "#ccc"};margin:10px auto"></div>' for i in range(4))
    rows = "".join(f'<tr><td style="border-bottom:1px solid #ddd;padding:4px 8px">{rng.choice(["Item", "Fee", "Line", "Amount", "Total due", "Tax", "Service"])} {i + 1}</td>'
                   f'<td style="border-bottom:1px solid #ddd;padding:4px 8px;text-align:right">${rng.randint(10, 2000):,}.{rng.randint(0, 99):02d}</td></tr>' for i in range(5))
    pagec = (f'<div style="font-family:serif;color:#111"><div style="font-size:22px;font-weight:700;margin-bottom:6px">{esc(name)}</div>'
             f'<div style="font-size:12px;color:#555;margin-bottom:18px">{MON[rng.randint(0, 11)]} {rng.randint(1, 28)}, {vm["now"].year}</div>'
             f'<div class="lines">' + "".join(f'<div style="width:{rng.randint(60, 98)}%;background:#ccc"></div>' for _ in range(6)) + "</div>"
             f'<table style="width:100%;border-collapse:collapse;font-size:12px;margin:16px 0">{rows}</table>'
             f'<div class="lines">' + "".join(f'<div style="width:{rng.randint(50, 98)}%;background:#ccc"></div>' for _ in range(5)) + "</div></div>")
    return (tb + f'<div class="row" style="align-items:stretch;height:100%"><div style="width:110px;background:var(--grouped);border-right:1px solid var(--sep)">{thumbs}</div>'
            f'<div class="grow" style="background:{"#3b3b3b" if look.dark else "#e6e6e6"};overflow:hidden"><div style="width:{min(620, w - 200)}px;margin:20px auto;'
            f'background:#fff;min-height:800px;padding:50px 56px;box-shadow:0 1px 4px rgba(0,0,0,.25)">{pagec}</div></div></div>')


def c_text(vm, look, w, title, text):
    return f'<div style="padding:12px 16px;font-family:\'Source Code Pro\',monospace;font-size:14px;line-height:1.5;white-space:pre-wrap">{esc(text)}<span style="border-left:1.5px solid var(--fg)"></span></div>'


def c_explorer(vm, look, w, h, folder):
    files = [f for f in vm["files"] if f["folder"] == folder] if folder else sorted(vm["files"], key=lambda f: f["modified"], reverse=True)[:14]
    subs = sorted({p for p in vm["folders"] if folder and p.startswith(folder + "/") and p.count("/") == folder.count("/") + 1}) if folder else []
    mac = look.os == "macos"
    side_items = (["Recents", "Applications", "Desktop", "Documents", "Downloads", "Pictures"] if mac else
                  ["Home", "Gallery", "Desktop", "Downloads", "Documents", "Pictures", "Music", "Videos"])
    top = (folder or "").split("/")[0]
    side = "".join(f'<div class="row" style="gap:8px;padding:5px 12px;border-radius:5px;margin:1px 6px;{"background:var(--sep)" if s == top else ""}">'
                   f'<span class="ms" style="font-size:17px;color:{"#1a73e8" if mac else "#e8b33a" if s in ("Desktop", "Documents", "Downloads") else "var(--fg2)"}">'
                   f'{ {"Recents": "schedule", "Applications": "apps", "Desktop": "desktop_windows", "Documents": "description", "Downloads": "download", "Pictures": "image", "Home": "home", "Gallery": "photo_library", "Music": "music_note", "Videos": "movie"}[s]}</span>{s}</div>'
                   for s in side_items)

    def kind(f):
        return {"pdf": "PDF Document" if not mac else "PDF document", "docx": "Microsoft Word Document", "xlsx": "Microsoft Excel Worksheet",
                "pptx": "Microsoft PowerPoint Presentation", "txt": "Text Document", "jpg": "JPEG image", "png": "PNG image", "mp4": "MP4 Video",
                "mp3": "MP3 audio", "zip": "Compressed (zipped) Folder", "csv": "CSV file", "pages": "Pages document", "key": "Keynote presentation",
                "numbers": "Numbers spreadsheet"}.get(f.get("kind"), "File")

    def mod(f):
        m = pdt(f["modified"])
        return (f'{m.month}/{m.day}/{m.year} {hhmm(m, look)}' if not mac else f'{MON[m.month - 1][:3]} {m.day}, {m.year} at {hhmm(m, look)}')

    def size(f):
        kb = f.get("size_kb", 0)
        return f"{kb:,} KB" if not mac else (f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb} KB")
    hdr = (f'<div class="row" style="font-size:12px;color:var(--fg2);padding:6px 12px;border-bottom:1px solid var(--sep)"><div style="flex:3">Name</div>'
           f'<div style="flex:2.6">{"Date modified" if not mac else "Date Modified"}</div><div style="flex:1.6">{"Type" if not mac else "Kind"}</div><div style="flex:1;text-align:right">Size</div></div>')
    rows = "".join(f'<div class="row" style="font-size:13px;padding:4px 12px;gap:8px">{file_icon(s, 20, folder=True)}<div style="flex:3" class="ell">{esc(s.split("/")[-1])}</div>'
                   f'<div style="flex:2.6" class="sec"></div><div style="flex:1.6" class="sec">File folder</div><div style="flex:1"></div></div>' for s in subs)
    rows += "".join(f'<div class="row" style="font-size:13px;padding:4px 12px;gap:8px;{"background:var(--grouped)" if mac and i % 2 else ""}">{file_icon(f["name"], 20)}'
                    f'<div style="flex:3" class="ell">{esc(f["name"])}</div><div style="flex:2" class="sec ell">{esc(mod(f))}</div><div style="flex:2" class="sec ell">{esc(kind(f))}</div>'
                    f'<div style="flex:1;text-align:right" class="sec">{esc(size(f))}</div></div>' for i, f in enumerate(files))
    path = (folder or ("Recents" if mac else "Home")).replace("/", " › " if not mac else " ▸ ")
    bar = ("" if mac else
           f'<div class="row" style="gap:10px;padding:6px 12px;border-bottom:1px solid var(--sep);font-size:13px"><span class="ms">arrow_back</span><span class="ms">arrow_forward</span>'
           f'<span class="ms">arrow_upward</span><div class="grow" style="border:1px solid var(--sep);border-radius:4px;padding:3px 8px">{esc("This PC › " + path)}</div>'
           f'<div style="border:1px solid var(--sep);border-radius:4px;padding:3px 8px;width:200px" class="sec">Search {esc(path.split(" › ")[-1])}</div></div>'
           f'<div class="row" style="gap:16px;padding:6px 14px;border-bottom:1px solid var(--sep);font-size:12px"><span><span class="ms" style="font-size:16px">add_circle</span> New</span>'
           + "".join(f'<span class="ms" style="font-size:17px">{ic}</span>' for ic in ["content_cut", "content_copy", "content_paste", "drive_file_rename_outline", "share", "delete"])
           + '<span>Sort</span><span>View</span></div>')
    return (bar + f'<div class="row" style="align-items:stretch;height:100%"><div style="width:{160 if mac else 180}px;padding-top:8px;font-size:13px;'
            f'{"background:var(--grouped);" if mac else ""}border-right:1px solid var(--sep)">{"<div class=sec style=font-size:11px;padding:4px_14px>Favorites</div>".replace("_", " ") if mac else ""}{side}</div>'
            f'<div class="grow">{hdr}{rows}</div></div>'), [f["name"] for f in files], path.split(" › ")[-1].split(" ▸ ")[-1]


def c_mail(vm, look, w, h, app_key):
    mails = vm["emails"][:12]
    mac = look.os == "macos"
    acc = "#0f6cbd" if app_key in ("ms_outlook", "windows_mail") else look.accent
    folders = "".join(f'<div class="row" style="padding:5px 14px;gap:8px;font-size:13px;{"background:var(--sep);border-radius:4px;font-weight:600" if f == "Inbox" else ""}">'
                      f'<span class="ms" style="font-size:17px">{ic}</span>{f}<span style="flex:1"></span>{sum(1 for m in mails if not m["read"]) if f == "Inbox" else ""}</div>'
                      for f, ic in [("Inbox", "inbox"), ("Drafts", "draft"), ("Sent Items", "send"), ("Deleted Items", "delete"), ("Archive", "archive"), ("Junk Email", "report")])
    lst = "".join(f'<div style="padding:8px 12px;border-bottom:1px solid var(--sep);{"border-left:3px solid " + acc if not m["read"] else "border-left:3px solid transparent"}">'
                  f'<div class="row"><div class="grow ell" style="font-size:14px;font-weight:{700 if not m["read"] else 400}">{esc(m["from_name"])}</div>'
                  f'<span class="sec" style="font-size:12px">{esc(rel_day(pdt(m["time"]), vm["now"], look, "and"))}</span></div>'
                  f'<div class="ell" style="font-size:13px;color:{acc if not m["read"] else "var(--fg)"};font-weight:{600 if not m["read"] else 400}">{esc(m["subject"])}</div>'
                  f'<div class="ell sec" style="font-size:12px">{esc(m["snippet"])}</div></div>' for m in mails)
    read = (f'<div style="padding:40px;text-align:center" class="sec"><span class="ms" style="font-size:64px;opacity:.4">mail</span>'
            f'<div style="margin-top:10px">Select an item to read</div></div>')
    top = (f'<div class="row" style="gap:10px;padding:8px 12px;border-bottom:1px solid var(--sep);font-size:13px">'
           f'<div style="background:{acc};color:#fff;padding:5px 12px;border-radius:4px"><span class="ms" style="font-size:16px">edit</span> New mail</div>'
           + "".join(f'<span class="ms" style="font-size:18px">{ic}</span>' for ic in ["delete", "archive", "report", "reply", "reply_all", "forward", "flag"]) + "</div>")
    return (top + f'<div class="row" style="align-items:stretch;height:100%"><div style="width:190px;padding-top:6px;border-right:1px solid var(--sep)">{folders}</div>'
            f'<div style="width:{int(w * 0.36)}px;border-right:1px solid var(--sep)"><div style="padding:8px 12px;font-weight:600;font-size:15px">Inbox</div>{lst}</div>'
            f'<div class="grow">{read}</div></div>'), [m["from_name"] for m in mails]


def c_people(vm, look, w, h, app_key):
    """Mail app People / Contacts view (two-step second screenshots, 2026-11-28): the address book in alphabetical
    order, scrolled so the focus contact's row is on screen (a slice of 12 rows around it, never sorted first or
    marked), with each contact's email address."""
    cs = sorted(vm["contacts"], key=lambda c: c["name"].lower())
    i = next((k for k, c in enumerate(cs) if c["contact_id"] == vm["focus"]), 0)
    off = sum(map(ord, vm["state_id"])) % 6 + 2      # the focus row's position in the slice varies by item
    lo = max(0, min(i - off, max(0, len(cs) - 12)))
    sl = cs[lo:lo + 12]
    acc = "#0f6cbd" if app_key in ("ms_outlook", "windows_mail") else look.accent
    rows = "".join(f'<div class="row" style="gap:12px;padding:8px 16px;border-bottom:1px solid var(--sep)">{avatar(c["name"], 32, look, ios_grey=False)}'
                   f'<div class="grow"><div style="font-size:14px">{esc(c["name"])}</div><div class="sec" style="font-size:12px">{esc(c.get("email") or c.get("phone") or "")}</div></div></div>'
                   for c in sl)
    side = "".join(f'<div class="row" style="padding:5px 14px;gap:8px;font-size:13px;{"background:var(--sep);border-radius:4px;font-weight:600" if f == "Contacts" else ""}">'
                   f'<span class="ms" style="font-size:17px">{ic}</span>{f}</div>'
                   for f, ic in [("Contacts", "person"), ("Favorites", "star"), ("Groups", "group"), ("Deleted", "delete")])
    top = (f'<div class="row" style="gap:10px;padding:8px 12px;border-bottom:1px solid var(--sep);font-size:13px">'
           f'<div style="background:{acc};color:#fff;padding:5px 12px;border-radius:4px"><span class="ms" style="font-size:16px">person_add</span> New contact</div>'
           f'<span class="ms" style="font-size:18px">search</span><span class="sec">Search people</span></div>')
    return (top + f'<div class="row" style="align-items:stretch;height:100%"><div style="width:190px;padding-top:6px;border-right:1px solid var(--sep)">{side}</div>'
            f'<div style="width:{int(w * 0.42)}px;border-right:1px solid var(--sep)"><div style="padding:8px 16px;font-weight:600;font-size:15px">People</div>{rows}</div>'
            f'<div class="grow sec" style="display:flex;align-items:center;justify-content:center">Select a contact</div></div>'), [c["name"] for c in sl]


def c_calendar(vm, look, w, h):
    now = vm["now"]
    evs = sorted(vm["events"], key=lambda e: e["start"])
    d0 = now.date() - dt.timedelta(days=now.weekday())
    days = [d0 + dt.timedelta(days=i) for i in range(7)]
    devs = [e for e in evs if pdt(e["start"]).date() in days]
    if not devs and evs:
        first = pdt(evs[0]["start"]).date()
        d0 = first - dt.timedelta(days=first.weekday())
        days = [d0 + dt.timedelta(days=i) for i in range(7)]
        devs = [e for e in evs if pdt(e["start"]).date() in days]
    h0, hpx = 8, 44
    nh = int((h - 120) / hpx)
    left = 56
    pane = 250
    cw = (w - left - 10 - pane) / 7
    COL = ["#0f6cbd", "#c239b3", "#107c10", "#ca5010", "#5c2e91", "#038387"]
    grid = "".join(f'<div style="position:absolute;top:{(hh - h0) * hpx}px;left:0;right:0;border-top:1px solid var(--sep)"><span class="sec" style="position:absolute;left:6px;top:2px;font-size:11px">'
                   f'{fmt_time(f"{hh}:00", look.clock24, ampm=True)}</span></div>' for hh in range(h0, h0 + nh))
    vlines = "".join(f'<div style="position:absolute;top:0;bottom:0;left:{left + i * cw:.0f}px;border-left:1px solid var(--sep)"></div>' for i in range(7))
    blocks = []
    shown = []
    for e in devs:
        s, en = pdt(e["start"]), pdt(e["end"])
        top = (s.hour - h0 + s.minute / 60) * hpx
        if top < 0 or top > nh * hpx:
            continue
        shown.append(e["title"])
        c = COL[sum(map(ord, e["title"])) % len(COL)]
        hg = max(20, (en - s).total_seconds() / 3600 * hpx - 2)
        blocks.append(f'<div style="position:absolute;left:{left + days.index(s.date()) * cw + 2:.0f}px;width:{cw - 5:.0f}px;top:{top:.0f}px;height:{hg:.0f}px;background:{c}22;'
                      f'border-left:3px solid {c};border-radius:3px;padding:2px 5px;font-size:12px;overflow:hidden"><b>{esc(e["title"])}</b>'
                      f'{"<div class=sec style=font-size:11px>%s</div>" % esc(e.get("location") or (e.get("online_app") or "")) if hg > 34 else ""}</div>')
    dh = "".join(f'<div style="position:absolute;left:{left + i * cw:.0f}px;width:{cw:.0f}px;padding:4px 8px;font-size:12px"><span class="sec">{WD[d.weekday()][:3]}</span> '
                 f'<b style="font-size:18px;{"color:#0f6cbd" if d == now.date() else ""}">{d.day}</b></div>' for i, d in enumerate(days))
    top = (f'<div class="row" style="gap:12px;padding:8px 12px;border-bottom:1px solid var(--sep);font-size:13px"><div style="background:#0f6cbd;color:#fff;padding:5px 12px;border-radius:4px">'
           f'<span class="ms" style="font-size:16px">add</span> New event</div><span>Today</span><span class="ms">chevron_left</span><span class="ms">chevron_right</span>'
           f'<b>{MON[d0.month - 1]} {d0.year}</b><span style="flex:1"></span><span style="border:1px solid var(--sep);padding:3px 10px;border-radius:4px">Week</span></div>')
    # "My Day" / upcoming pane: the next events in order (also those outside the visible week or hours)
    upc = [e for e in evs if pdt(e["end"]) >= now][:10]
    for e in upc:
        if e["title"] not in shown:
            shown.append(e["title"])
    pane_html = (f'<div style="position:absolute;top:0;right:0;bottom:0;width:{pane}px;border-left:1px solid var(--sep);padding:10px 12px;overflow:hidden;background:var(--grouped)">'
                 f'<div style="font-weight:600;margin-bottom:8px">Upcoming</div>' + "".join(
                     f'<div style="padding:6px 0;border-bottom:1px solid var(--sep);font-size:12px"><div class="sec">{esc(day_label(pdt(e["start"]), now))}, '
                     f'{esc(hhmm(pdt(e["start"]), look))}</div><div style="font-weight:600;font-size:13px">{esc(e["title"])}</div>'
                     f'<div class="sec">{esc(e.get("location") or e.get("online_app") or "")}</div></div>' for e in upc) + "</div>")
    return (top + f'<div style="position:relative;height:100%">{pane_html}<div style="position:relative;height:40px;border-bottom:1px solid var(--sep);margin-right:{pane}px">{dh}</div>'
            f'<div style="position:relative;margin-top:4px;margin-right:{pane}px">{grid}{vlines}{"".join(blocks)}</div></div>'), shown


def c_browser(vm, look, w, h, title, app_key):
    t0 = title.replace(" - Microsoft Edge", "").replace(" - Google Chrome", "").replace(" — Mozilla Firefox", "")
    if t0 in ("Chrome", "Google Chrome", "Microsoft Edge", "Edge", "Firefox", "Safari", ""):
        t0 = "New Tab"
    tabs_titles = [t0] + look.rng.sample(["Inbox (3)", "Weather", "YouTube", "Wikipedia", "Amazon.com", "News", "Maps"], 2)
    if t0 == "New Tab":
        sites = look.rng.sample(["YouTube", "Gmail", "Amazon", "Weather", "Wikipedia", "Netflix", "ESPN", "News", "Maps", "Reddit"], 8)
        tiles = "".join(f'<div style="width:96px;text-align:center;font-size:12px"><div style="width:48px;height:48px;border-radius:50%;background:var(--grouped);'
                        f'margin:0 auto 8px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:18px">{s[0]}</div>{s}</div>' for s in sites)
        bar = (f'<div class="row" style="gap:12px;padding:5px 12px;font-size:13px;border-bottom:1px solid var(--sep)"><span class="ms">arrow_back</span><span class="ms">arrow_forward</span>'
               f'<span class="ms">refresh</span><div class="grow sec" style="background:var(--grouped);border-radius:16px;padding:5px 14px">Search or type a web address</div>'
               f'<span class="ms">more_horiz</span></div>')
        tabs = "".join(f'<div class="row" style="gap:6px;padding:0 10px;height:30px;width:180px;border-radius:8px 8px 0 0;font-size:12px;'
                       f'{"background:var(--card)" if i == 0 else ""}"><span class="ms" style="font-size:14px">public</span><span class="ell grow">{esc(t)}</span>'
                       f'<span class="ms" style="font-size:13px">close</span></div>' for i, t in enumerate(tabs_titles))
        pg = (f'<div style="padding-top:{int(h * .18)}px;text-align:center"><div style="width:560px;margin:0 auto;height:46px;border-radius:23px;border:1px solid var(--sep);'
              f'box-shadow:0 1px 6px rgba(0,0,0,.12);display:flex;align-items:center;gap:10px;padding:0 18px;font-size:15px" class="sec"><span class="ms">search</span>Search the web</div>'
              f'<div class="row" style="justify-content:center;flex-wrap:wrap;width:440px;margin:36px auto;gap:12px 6px">{tiles}</div></div>')
        return f'<div class="row" style="padding:6px 8px 0;background:var(--grouped);gap:2px">{tabs}</div>{bar}{pg}', tabs_titles
    tabs = "".join(f'<div class="row" style="gap:6px;padding:0 10px;height:30px;width:180px;border-radius:8px 8px 0 0;font-size:12px;'
                   f'{"background:var(--card)" if i == 0 else ""}"><span class="ms" style="font-size:14px">public</span><span class="ell grow">{esc(t)}</span>'
                   f'<span class="ms" style="font-size:13px">close</span></div>' for i, t in enumerate(tabs_titles))
    bar = (f'<div class="row" style="gap:12px;padding:5px 12px;font-size:13px;border-bottom:1px solid var(--sep)"><span class="ms">arrow_back</span><span class="ms">arrow_forward</span>'
           f'<span class="ms">refresh</span><div class="grow" style="background:var(--grouped);border-radius:16px;padding:5px 14px" class="sec">'
           f'{esc("www." + tabs_titles[0].split()[0].lower().strip(",") + ".com")}</div><span class="ms">star</span><span class="ms">more_horiz</span></div>')
    rng = look.rng
    site = tabs_titles[0].split(" - ")[0]
    cards = "".join(f'<div style="width:30%">{art(site + str(i), int((w - 160) * .3), 150, 8, text=False)}<div style="font-weight:600;font-size:15px;margin:8px 0 4px">'
                    f'{esc(rng.choice(["Today", "Hourly forecast", "Top stories", "Recommended", "Trending", "This week", "Popular now"]))}</div>{c_lines(rng, 3, 0)}</div>' for i in range(3))
    pg = (f'<div class="row" style="padding:12px 60px;border-bottom:1px solid var(--sep);gap:22px;font-size:14px"><b style="font-size:20px">{esc(site)}</b><span style="flex:1"></span>'
          + "".join(f"<span>{x}</span>" for x in rng.sample(["Home", "News", "Sports", "Video", "Local", "Account", "Help"], 4))
          + f'</div><div style="padding:26px 60px"><div style="font-size:26px;font-weight:700;margin-bottom:14px">{esc(tabs_titles[0])}</div>'
          f'<div class="row" style="gap:5%;align-items:flex-start">{cards}</div></div>')
    return f'<div class="row" style="padding:6px 8px 0;background:var(--grouped);gap:2px">{tabs}</div>{bar}{pg}', tabs_titles


def side_entries(items):
    """Library sidebar: playlists / albums / shows, else the shows and artists of the items (once each)."""
    out, seen = [], set()
    for it in items:
        if it["kind"] in ("playlist", "album", "podcast_show"):
            t, k = it["title"], {"playlist": "Playlist", "album": "Album", "podcast_show": "Podcast"}[it["kind"]]
        elif it.get("show"):
            t, k = it["show"], "Podcast"
        elif it.get("artist"):
            t, k = it["artist"], "Artist"
        else:
            continue
        if t not in seen:
            seen.add(t)
            out.append((t, k))
    return out[:9]


def c_media(vm, look, w, h, app_id, app_key):
    items = vm["library"].get(app_id, [])
    rows = "".join(f'<div class="row" style="gap:12px;padding:6px 14px;font-size:13px"><span class="sec" style="width:20px">{i + 1}</span>{art(it["title"], 40, 40, 4, text=False)}'
                   f'<div style="flex:3"><div class="ell">{esc(it["title"])}</div><div class="sec ell" style="font-size:12px">{esc(it.get("artist") or it.get("show") or "")}</div></div>'
                   f'<div class="sec" style="flex:2">{esc({"playlist": "Playlist", "album": "Album", "song": "Song", "podcast_episode": "Episode", "audiobook": "Audiobook"}.get(it["kind"], it["kind"].title()))}</div>'
                   f'<div class="sec">{look.rng.randint(2, 5)}:{look.rng.randint(0, 59):02d}</div></div>' for i, it in enumerate(items[:14]))
    sp = app_key == "spotify"
    side = (f'<div style="width:230px;padding:14px;{"background:#000" if sp else "background:var(--grouped)"}"><div style="font-weight:700;margin-bottom:12px">Your Library</div>'
            + "".join(f'<div class="row" style="gap:8px;margin-bottom:10px;font-size:13px">{art(t, 36, 36, 4, text=False)}<div><div class="ell">{esc(t)}</div>'
                      f'<div class="sec" style="font-size:11px">{k}</div></div></div>' for t, k in side_entries(items))
            + "</div>")
    np = vm.get("now_playing")
    bar = ""
    sp = app_key == "spotify"
    if np and np.get("item"):
        bar = (f'<div class="row" style="position:absolute;left:0;right:0;bottom:0;height:64px;padding:0 16px;gap:12px;border-top:1px solid var(--sep);background:{"#181818;color:#fff" if sp else "var(--card)"}">'
               f'{art(np["item"]["title"], 44, 44, 4, text=False)}<div style="width:200px"><div class="ell" style="font-size:13px">{esc(np["item"]["title"])}</div>'
               f'<div class="sec ell" style="font-size:12px">{esc(np["item"].get("artist") or np["item"].get("show") or "")}</div></div><span style="flex:1"></span><span class="ms">skip_previous</span>'
               f'<span class="ms msf" style="font-size:34px">{"pause_circle" if np.get("state") == "playing" else "play_circle"}</span><span class="ms">skip_next</span><span style="flex:1"></span>'
               f'<span class="ms">volume_up</span><div style="width:90px;height:4px;background:var(--sep);border-radius:2px"><div style="width:{vm["settings"].get("volume", 5) * 10}%;height:4px;background:var(--fg);border-radius:2px"></div></div></div>')
    css = "background:#121212;color:#fff;" if sp else ""
    return (f'<div class="row" style="align-items:stretch;height:100%;{css}">{side}<div class="grow"><div style="padding:18px 14px;font-size:24px;font-weight:700">'
            f'{("Your Episodes" if all(it["kind"] == "podcast_episode" for it in items) else "Liked Songs") if sp else "Library"}</div>{rows}</div></div>{bar}'), [it["title"] for it in items[:14]]


def c_meetings(vm, look, w, h, app_key):
    evs = [e for e in sorted(vm["events"], key=lambda e: e["start"]) if pdt(e["end"]) >= vm["now"]][:9]
    brand = {"zoom": "#0b5cff", "ms_teams": "#5b5fc7", "skype": "#0078d4"}.get(app_key, "#0b5cff")
    btns = "".join(f'<div style="text-align:center;font-size:13px;width:110px"><div style="width:72px;height:72px;border-radius:20px;background:{c};margin:0 auto 8px;color:#fff;'
                   f'display:flex;align-items:center;justify-content:center"><span class="ms msf" style="font-size:34px">{ic}</span></div>{t}</div>'
                   for ic, t, c in [("videocam", "New meeting", "#ff742e"), ("add_box", "Join", brand), ("calendar_month", "Schedule", brand), ("present_to_all", "Share screen", brand)])
    rows = "".join(f'<div style="padding:10px 14px;border-bottom:1px solid var(--sep)"><div class="row"><div class="grow"><div class="sec" style="font-size:12px">'
                   f'{esc(day_label(pdt(e["start"]), vm["now"]))}, {esc(hhmm(pdt(e["start"]), look))} - {esc(hhmm(pdt(e["end"]), look))}</div>'
                   f'<div style="font-size:14px;font-weight:600">{esc(e["title"])}</div><div class="sec" style="font-size:12px">{esc(", ".join(e.get("attendees", [])[:3]))}</div></div>'
                   f'{"<div style=background:%s;color:#fff;padding:4px_12px;border-radius:6px;font-size:13px>Join</div>".replace("_", " ") % brand if e.get("online") else ""}</div></div>' for e in evs)
    return (f'<div class="row" style="align-items:stretch;height:100%"><div class="grow" style="display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:30px;padding:40px">'
            f'<div style="width:100%;text-align:center;font-size:56px;font-weight:300">{fmt_time(vm["now_hhmm"], look.clock24, ampm=True)}<div class="sec" style="font-size:15px">'
            f'{WD[vm["now"].weekday()]}, {MON[vm["now"].month - 1]} {vm["now"].day}</div></div>{btns}</div>'
            f'<div style="width:{int(w * 0.38)}px;border-left:1px solid var(--sep)"><div style="padding:12px 14px;font-weight:600">Upcoming meetings</div>{rows}</div></div>'), [e["title"] for e in evs]


def c_chat(vm, look, w, h, app_key):
    ths = vm["threads"][:10]
    rows = "".join(f'<div class="row" style="gap:10px;padding:8px 12px">{avatar(t["display"], 34, look, ios_grey=False)}<div class="grow"><div class="row"><b class="grow ell" style="font-size:13px">'
                   f'{esc(t["display"])}</b><span class="sec" style="font-size:11px">{esc(rel_day(pdt(t["time"]), vm["now"], look, "and"))}</span></div>'
                   f'<div class="ell sec" style="font-size:12px">{esc(t["last"])}</div></div></div>' for t in ths)
    names = [t["display"] for t in ths]
    if not ths:
        cs = sorted(vm["contacts"], key=lambda c: c["name"])[:14]
        rows = "".join(f'<div class="row" style="gap:10px;padding:8px 12px">{avatar(c["name"], 34, look, ios_grey=False)}<div style="font-size:13px">{esc(c["name"])}</div></div>' for c in cs)
        names = [c["name"] for c in cs]
    return (f'<div class="row" style="align-items:stretch;height:100%"><div style="width:300px;border-right:1px solid var(--sep)"><div style="padding:10px 12px;font-weight:700;font-size:16px">Chat</div>{rows}</div>'
            f'<div class="grow sec" style="display:flex;align-items:center;justify-content:center">Select a conversation</div></div>'), names


def day_label(t, now):
    d = (t.date() - now.date()).days
    return "Today" if d == 0 else "Tomorrow" if d == 1 else f"{WD[t.weekday()][:3]}, {MON[t.month - 1][:3]} {t.day}"


def c_lists(vm, look, w, h, a):
    """To-do / reminders app: lists in the sidebar, the first list's items open."""
    lists = vm["lists"]
    col = {"todoist": "#e44332", "ms_todo": "#2564cf"}.get((a or {}).get("logo_key"), look.accent)
    side = "".join(f'<div class="row" style="gap:10px;padding:7px 14px;font-size:13px;border-radius:5px;margin:1px 6px;{"background:var(--sep)" if i == 0 else ""}">'
                   f'<span class="ms" style="font-size:18px;color:{col}">{"list" if i else "checklist"}</span><span class="grow">{esc(l["name"])}</span>'
                   f'<span class="sec">{len(l["items"])}</span></div>' for i, l in enumerate(lists))
    first = lists[0] if lists else {"name": "Inbox", "items": []}
    items = "".join(f'<div class="row" style="gap:12px;padding:9px 4px;border-bottom:1px solid var(--sep);font-size:14px"><span class="ms" style="color:var(--fg2)">radio_button_unchecked</span>{esc(it)}</div>'
                    for it in first["items"])
    rem = "".join(f'<div class="row" style="gap:12px;padding:9px 4px;border-bottom:1px solid var(--sep);font-size:14px"><span class="ms" style="color:var(--fg2)">radio_button_unchecked</span>'
                  f'<span class="grow">{esc(r["text"])}</span><span class="sec" style="font-size:12px">{esc(rel_day(pdt(r["time"]), vm["now"], look, "and") if r.get("time") else "")}</span></div>'
                  for r in vm["reminders"][:5])
    return (f'<div class="row" style="align-items:stretch;height:100%"><div style="width:220px;padding-top:10px;background:var(--grouped);border-right:1px solid var(--sep)">'
            f'<div class="sec" style="font-size:11px;padding:4px 16px">My Lists</div>{side}</div><div class="grow" style="padding:18px 26px">'
            f'<div style="font-size:24px;font-weight:700;color:{col};margin-bottom:10px">{esc(first["name"])}</div>{items}'
            f'<div class="row sec" style="gap:10px;padding:10px 4px;font-size:14px"><span class="ms" style="color:{col}">add</span>Add a task</div>'
            + (f'<div style="font-size:16px;font-weight:600;margin:18px 0 6px">Reminders</div>{rem}' if rem else "") + "</div></div>"), [l["name"] for l in lists]


def c_settings_quick(vm, look, w, h):
    s = vm["settings"]
    items = [("wifi", "Wi-Fi", "wifi"), ("bluetooth", "Bluetooth", "bluetooth"), ("airplane_mode", "Airplane mode", "flight"),
             ("do_not_disturb", "Do not disturb", "do_not_disturb_on"), ("night_shift", "Night light", "nightlight"), ("hotspot", "Mobile hotspot", "wifi_tethering"),
             ("location", "Location", "location_on"), ("dark_mode", "Dark mode", "dark_mode"), ("captions", "Live captions", "closed_caption")]
    rows = "".join(f'<div class="row" style="padding:14px 18px;margin:0 0 4px;background:var(--grouped);border-radius:6px;gap:14px"><span class="ms">{ic}</span>'
                   f'<div class="grow" style="font-size:14px">{lab}</div><span class="sec" style="font-size:13px;margin-right:8px">{"On" if s.get(k) else "Off"}</span>'
                   f'<div style="width:40px;height:20px;border-radius:10px;background:{"#0f6cbd" if s.get(k) else "transparent"};border:1px solid {"#0f6cbd" if s.get(k) else "var(--fg2)"};position:relative">'
                   f'<div style="position:absolute;top:3px;left:{23 if s.get(k) else 4}px;width:12px;height:12px;border-radius:50%;background:{"#fff" if s.get(k) else "var(--fg2)"}"></div></div></div>' for k, lab, ic in items)
    slid = lambda lab, v, ic: (f'<div class="row" style="padding:14px 18px;background:var(--grouped);border-radius:6px;gap:14px;margin-bottom:4px"><span class="ms">{ic}</span><div style="width:120px;font-size:14px">{lab}</div>'
                               f'<div class="grow" style="height:4px;background:var(--sep);border-radius:2px"><div style="width:{v * 10}%;height:4px;background:#0f6cbd;border-radius:2px"></div></div>'
                               f'<span style="width:30px;text-align:right">{v * 10}</span></div>')
    return (f'<div class="row" style="align-items:stretch;height:100%"><div style="width:240px;padding:16px;font-size:14px">{avatar(vm["user"], 60, look, ios_grey=False)}<b style="display:block;margin:8px 0 18px">{esc(vm["user"])}</b>'
            + "".join(f'<div style="padding:7px 10px;border-radius:5px;{"background:var(--sep)" if t == "Network & internet" else ""}">{esc(t)}</div>' for t in
                      ["System", "Bluetooth & devices", "Network & internet", "Personalization", "Apps", "Accounts", "Time & language", "Accessibility", "Privacy & security"])
            + f'</div><div class="grow" style="padding:20px 28px"><div style="font-size:26px;font-weight:600;margin-bottom:16px">Network &amp; internet</div>{rows}'
            f'<div style="font-size:16px;font-weight:600;margin:18px 0 8px">Display &amp; sound</div>{slid("Brightness", s.get("brightness", 5), "light_mode")}{slid("Volume", s.get("volume", 5), "volume_up")}</div></div>'), list(k for k, _, _ in items)


def c_home_devices(vm, look, w, h):
    tiles = []
    for d in vm["devices"]:
        stt, on = dev_status(d)
        tiles.append(f'<div class="row" style="width:220px;height:70px;border-radius:14px;background:{"#fff3d6" if on and not look.dark else "#4d3d1f" if on else "var(--grouped)"};gap:12px;padding:0 14px">'
                     f'<span class="ms msf" style="font-size:26px">{DEV_ICON.get(d["type"], "devices")}</span><div class="grow"><div class="ell" style="font-size:14px;font-weight:600">{esc(d["name"])}</div>'
                     f'<div class="sec" style="font-size:12px">{esc(d.get("room", "").title())} · {esc(stt)}</div></div></div>')
    return f'<div style="padding:22px"><div style="font-size:24px;font-weight:700;margin-bottom:14px">Home</div><div style="display:flex;flex-wrap:wrap;gap:12px">{"".join(tiles)}</div></div>', [d["name"] for d in vm["devices"]]


def c_doc_start(vm, look, w, h, app_key):
    """Word / Excel / PowerPoint start screen: New + Recent documents of that kind."""
    ext = {"ms_word": ("docx", "Word", "#185abd"), "ms_excel": ("xlsx", "Excel", "#107c41"), "ms_powerpoint": ("pptx", "PowerPoint", "#c43e1c"),
           "macos_pages": ("pages", "Pages", "#f59e0b"), "macos_numbers": ("numbers", "Numbers", "#16a34a"), "macos_keynote": ("key", "Keynote", "#2563eb")}.get(app_key, ("docx", "Word", "#185abd"))
    files = sorted([f for f in vm["files"] if f.get("kind") == ext[0]], key=lambda f: f["modified"], reverse=True)[:12]
    if len(files) < 3:
        files = sorted(vm["files"], key=lambda f: f["modified"], reverse=True)[:12]
    tmpl = "".join(f'<div style="text-align:center;font-size:12px;width:120px"><div style="width:110px;height:140px;background:#fff;border:1px solid var(--sep);margin:0 auto 6px;'
                   f'box-shadow:0 1px 3px rgba(0,0,0,.12)">{"" if i == 0 else c_lines(look.rng, 6, 12)}</div>{t}</div>'
                   for i, t in enumerate(["Blank document" if ext[1] == "Word" else "Blank workbook" if ext[1] == "Excel" else "Blank presentation", "Resume", "Letter", "Report"]))
    rows = "".join(f'<div class="row" style="gap:12px;padding:8px 10px;font-size:13px;border-bottom:1px solid var(--sep)">{file_icon(f["name"], 26)}<div style="flex:3" class="ell">{esc(f["name"])}</div>'
                   f'<div style="flex:2" class="sec ell">{esc(f["folder"].replace("/", " » "))}</div><div style="flex:1" class="sec">{esc(rel_day(pdt(f["modified"]), vm["now"], look, "and"))}</div></div>' for f in files)
    side = "".join(f'<div class="row" style="gap:10px;padding:10px 16px;color:#fff;font-size:13px"><span class="ms">{ic}</span>{t}</div>'
                   for ic, t in [("home", "Home"), ("note_add", "New"), ("folder_open", "Open"), ("info", "Info"), ("save", "Save")])
    return (f'<div class="row" style="align-items:stretch;height:100%"><div style="width:170px;background:{ext[2]};padding-top:10px">{side}</div>'
            f'<div class="grow" style="padding:18px 26px;overflow:hidden"><div style="font-size:22px;margin-bottom:12px">Good {"morning" if vm["now"].hour < 12 else "afternoon" if vm["now"].hour < 18 else "evening"}</div>'
            f'<div class="row" style="gap:16px;margin-bottom:18px">{tmpl}</div><div class="row" style="gap:20px;font-size:13px;border-bottom:1px solid var(--sep);padding-bottom:6px">'
            f'<b>Recent</b><span class="sec">Pinned</span><span class="sec">Shared with me</span></div>{rows}</div></div>'), [f["name"] for f in files]


def app_content(vm, look, a, w, h, win=None):
    """Window content for an app; returns (html, shown-by-kind)."""
    key = (a or {}).get("logo_key", "")
    title = (win or {}).get("title") or (a or {}).get("name", "")
    text = (win or {}).get("content") or ""
    if win and (title.lower().startswith("new message") or (vm["focus"] == "compose" and win.get("focused"))):
        to = title.split(" to ", 1)[1] if " to " in title else ""
        html = (f'<div style="padding:14px 20px"><div class="row" style="gap:10px;padding:8px 0;border-bottom:1px solid var(--sep);font-size:14px"><span class="sec" style="width:60px">To</span>'
                f'{"<span style=background:var(--grouped);border:1px_solid_var(--sep);border-radius:12px;padding:2px_10px>%s</span>".replace("_", " ") % esc(to) if to else ""}</div>'
                f'<div class="row" style="gap:10px;padding:8px 0;border-bottom:1px solid var(--sep);font-size:14px"><span class="sec" style="width:60px">Subject</span></div>'
                f'<div style="padding:16px 0;font-size:15px;line-height:1.5">{esc(text)}<span style="border-left:1.5px solid var(--fg)"></span></div></div>')
        return html, {"contacts": [to] if to else []}
    if key in ("windows_explorer", "macos_finder"):
        folder = vm["focus_folder"]
        if not folder and win:          # "Documents - File Explorer" / "Documents" -> that folder
            head = title.split(" - ")[0].strip()
            folder = next((f for f in vm["folders"] if f.split("/")[-1] == head), None)
        html, names, _ = c_explorer(vm, look, w, h, folder)
        return html, {"files": names}
    if key in ("ms_word", "windows_wordpad", "macos_pages", "google_docs", "ms_excel", "ms_powerpoint", "macos_numbers", "macos_keynote"):
        if win and win.get("file_id"):
            if key in ("ms_excel", "macos_numbers", "google_sheets"):
                return c_excel(vm, look, w, title), {}
            return c_word(vm, look, w, title, text, key), {}
        if win and text:
            return c_word(vm, look, w, title, text, key), {}
        html, names = c_doc_start(vm, look, w, h, key)
        return html, {"files": names}
    if key in ("acrobat", "macos_preview") and win and win.get("file_id"):
        return c_pdf(vm, look, w, title, vm["file_by_id"].get(win["file_id"])), {}
    if key in ("windows_notepad", "macos_textedit"):
        return c_text(vm, look, w, title, text), {}
    if key in ("ms_outlook", "windows_mail", "ios_mail", "gmail"):
        if vm["focus_kind"] == "contact":   # People view (two-step second screenshots, voicecmd_second)
            html, names = c_people(vm, look, w, h, key)
            return html, {"contacts": names}
        if vm["focus_kind"] == "event":
            html, names = c_calendar(vm, look, w, h)
            return html, {"events": names}
        html, names = c_mail(vm, look, w, h, key)
        return html, {"contacts": names}
    if key in ("ios_calendar", "google_calendar"):
        html, names = c_calendar(vm, look, w, h)
        return html, {"events": names}
    if key in ("edge", "chrome", "firefox", "ios_safari"):
        html, names = c_browser(vm, look, w, h, title, key)
        return html, {}
    if key in ("spotify", "ios_music", "ios_podcasts", "vlc", "youtube_music", "windows_mediaplayer", "macos_quicktime", "ios_books",
               "audible", "kindle", "ios_tv", "netflix", "prime_video", "disney_plus", "hulu", "max", "peacock", "pandora", "amazon_music",
               "pocket_casts", "iheartradio", "youtube", "twitch", "plex"):
        html, names = c_media(vm, look, w, h, a["app_id"], key)
        return html, {"media": names}
    if key in ("zoom", "ms_teams", "skype", "google_meet"):
        if key == "ms_teams" and vm["threads"] and look.rng.random() < .3:
            html, names = c_chat(vm, look, w, h, key)
            return html, {"contacts": names}
        html, names = c_meetings(vm, look, w, h, key)
        return html, {"events": names}
    if key in ("slack", "ios_messages", "whatsapp", "discord", "telegram", "signal", "messenger"):
        html, names = c_chat(vm, look, w, h, key)
        return html, {"contacts": names}
    if key in ("todoist", "ios_reminders", "ms_todo", "google_keep", "ios_notes", "evernote", "notion", "ms_onenote"):
        html, names = c_lists(vm, look, w, h, a)
        return html, {"lists": names}
    if key in ("windows_settings", "macos_settings"):
        html, names = c_settings_quick(vm, look, w, h)
        return html, {"settings": names}
    if key in ("ios_home", "google_home", "alexa"):
        html, names = c_home_devices(vm, look, w, h)
        return html, {"devices": names}
    if text:
        return c_text(vm, look, w, title, text), {}
    return (f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;gap:14px">'
            f'{win_logo(a, look, 72)}<div style="font-size:20px;font-weight:600">{esc((a or {}).get("name", ""))}</div>'
            f'<div style="width:50%">{c_lines(look.rng, 5, 0)}</div></div>'), {}


# ----------------------------------------------------------------------------------------------- chrome
def win_start_logo(size=22):
    s = size / 2 - 1
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}"><rect width="{s}" height="{s}" fill="#0078d4"/><rect x="{s + 2}" width="{s}" height="{s}" fill="#0078d4"/>'
            f'<rect y="{s + 2}" width="{s}" height="{s}" fill="#0078d4"/><rect x="{s + 2}" y="{s + 2}" width="{s}" height="{s}" fill="#0078d4"/></svg>')


def taskbar(vm, look, running: set, active: str | None) -> tuple[str, list]:
    dock = [vm["app_by_id"][a] for a in vm["dock"] if a in vm["app_by_id"]]
    extra = [vm["app_by_id"][r] for r in running if r in vm["app_by_id"] and r not in vm["dock"]]
    icons = []
    names = []
    allapps = dock + extra
    room = look.width - 2 * 250 - 44 - 200 - 40                         # keep the centred group clear of the tray
    left_align = len(allapps) * 40 > room                               # many pinned apps: left-aligned taskbar (a
    if left_align:                                                      # Windows 11 option), search as an icon
        room = look.width - 250 - 44 - 50 - 40
    slot = max(28, min(48, int(room / max(1, len(allapps)))))           # narrower slots instead of dropping apps
    for a in allapps:
        names.append(a["name"])
        run = a["app_id"] in running
        icons.append(f'<div style="position:relative;width:{slot - 4}px;height:44px;display:flex;align-items:center;justify-content:center;border-radius:5px;'
                     f'{"background:rgba(255,255,255,.08)" if a["app_id"] == active else ""}">{win_logo(a, look, 26 if slot >= 40 else 22)}'
                     f'{"<div style=position:absolute;bottom:1px;left:50%%;transform:translateX(-50%%);width:%dpx;height:3px;border-radius:2px;background:%s></div>" % (16 if a["app_id"] == active else 6, "#4cc2ff" if a["app_id"] == active else "#999") if run else ""}</div>')
    dark = look.dark
    bg = "rgba(32,32,32,.86)" if dark else "rgba(243,243,243,.86)"
    fg = "#fff" if dark else "#000"
    t = fmt_time(vm["now_hhmm"], look.clock24, ampm=True)
    d = f'{vm["now"].month}/{vm["now"].day}/{vm["now"].year}'
    s = vm["settings"]
    search = (f'<div class="row" style="gap:6px;height:34px;padding:0 14px;border-radius:17px;background:{"rgba(255,255,255,.08)" if dark else "rgba(255,255,255,.7)"};'
              f'border:1px solid {"#444" if dark else "#ddd"};font-size:13px;color:{"#ccc" if dark else "#555"};width:200px"><span class="ms" style="font-size:18px">search</span>Search</div>')
    tray = (f'<div class="row" style="position:absolute;right:10px;top:0;height:48px;gap:12px;font-size:12px;color:{fg}"><span class="ms" style="font-size:18px">expand_less</span>'
            f'<span class="ms" style="font-size:18px">{"wifi" if s.get("wifi") and not s.get("airplane_mode") else "flight" if s.get("airplane_mode") else "wifi_off"}</span>'
            f'<span class="ms" style="font-size:18px">{"volume_up" if s.get("volume", 5) > 3 else "volume_down" if s.get("volume", 5) else "volume_off"}</span>'
            f'<span class="ms" style="font-size:18px">battery_{min(6, look.battery // 15)}_bar</span>'
            f'<div style="text-align:right;line-height:1.35">{t}<br>{d}</div><span class="ms" style="font-size:18px">{"notifications_paused" if s.get("do_not_disturb") else "notifications"}</span></div>')
    weather = (f'<div class="row" style="position:absolute;left:12px;top:0;height:48px;gap:8px;font-size:12px;color:{fg}"><span class="ms msf" style="color:#f6b10a">partly_cloudy_day</span>'
               f'<div style="line-height:1.3">{look.rng.randint(30, 85)}°F<br><span style="opacity:.7">{look.rng.choice(["Partly sunny", "Cloudy", "Sunny", "Light rain"])}</span></div></div>')
    bar = (f'<div style="position:absolute;left:0;right:0;bottom:0;height:48px;background:{bg};backdrop-filter:blur(30px);border-top:1px solid {"#333" if dark else "#ddd"};z-index:90">'
           f'{"" if left_align else weather}<div class="row" style="position:absolute;{"left:6px" if left_align else "left:50%;transform:translateX(-50%)"};height:48px;gap:{0 if left_align else 4}px">'
           f'<div style="width:44px;height:44px;display:flex;align-items:center;justify-content:center">{win_start_logo()}</div>{search if not left_align else "<span class=ms style=font-size:22px;margin:0_8px>search</span>".replace("_", " ")}'
           f'<span class="ms" style="color:{fg};font-size:22px;margin:0 8px">view_carousel</span>{"".join(icons)}</div>{tray}</div>')
    return bar, names


APPLE = ('<svg width="14" height="16" viewBox="0 0 14 16"><path fill="currentColor" d="M11.4 8.5c0-1.9 1.6-2.8 1.6-2.9-.9-1.3-2.2-1.5-2.7-1.5-1.2-.1-2.2.7-2.8.7-.6 0-1.5-.7-2.4-.7C3.9 4.1 2.7 4.8 2 6c-1.4 2.4-.4 6 1 8 .7 1 1.4 2 2.4 2 1 0 1.3-.6 2.5-.6s1.5.6 2.5.6 1.7-1 2.3-1.9c.7-1.1 1-2.1 1-2.2 0 0-2.3-.9-2.3-3.4zM9.6 2.8C10.1 2.2 10.5 1.3 10.4.4c-.8 0-1.7.5-2.3 1.2-.5.6-.9 1.5-.8 2.3.9.1 1.8-.4 2.3-1.1z"/></svg>')


def menubar(vm, look, active_app) -> str:
    name = (active_app or {}).get("name", "Finder")
    menus = {"Finder": ["File", "Edit", "View", "Go", "Window", "Help"]}.get(name, ["File", "Edit", "View", "Window", "Help"])
    s = vm["settings"]
    now = vm["now"]
    col = "#fff" if look.wall_dark else "#000"
    right = (f'<span class="ms" style="font-size:16px">battery_{min(6, look.battery // 15)}_bar</span>'
             f'<span class="ms" style="font-size:16px">{"wifi" if s.get("wifi") else "wifi_off"}</span><span class="ms" style="font-size:16px">search</span>'
             f'<span class="ms" style="font-size:16px">toggle_on</span><span>{WD[now.weekday()][:3]} {MON[now.month - 1][:3]} {now.day}&nbsp;&nbsp;{fmt_time(vm["now_hhmm"], look.clock24, ampm=True)}</span>')
    return (f'<div class="row" style="position:absolute;top:0;left:0;right:0;height:26px;padding:0 14px;gap:20px;font-size:13px;color:{col};z-index:90;'
            f'background:{"rgba(0,0,0,.25)" if look.wall_dark else "rgba(255,255,255,.35)"};backdrop-filter:blur(30px)">{APPLE}<b>{esc(name)}</b>'
            + "".join(f"<span>{m}</span>" for m in menus) + f'<span style="flex:1"></span><div class="row" style="gap:14px">{right}</div></div>')


def dock_mac(vm, look, running: set) -> tuple[str, list]:
    dock = [vm["app_by_id"][a] for a in vm["dock"] if a in vm["app_by_id"]]
    extra = [vm["app_by_id"][r] for r in running if r in vm["app_by_id"] and r not in vm["dock"]]
    items = []
    n = len(dock + extra) + 1
    sz = int(max(26, min(52, (look.width - 60) / n - 6)))           # the Dock shrinks its icons to fit, as macOS does
    for a in dock + extra:
        items.append(f'<div style="position:relative;width:{sz}px;height:{sz}px"><img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "desktop", 64)}" style="width:{sz}px;height:{sz}px">'
                     f'{"<div style=position:absolute;bottom:-6px;left:50%%;margin-left:-2px;width:4px;height:4px;border-radius:50%%;background:%s></div>" % ("#fff" if look.wall_dark else "#000") if a["app_id"] in running else ""}</div>')
    trash = (f'<div style="width:1px;height:{sz - 6}px;background:rgba(255,255,255,.35);margin:0 4px"></div><div style="width:{sz}px;height:{sz}px;display:flex;align-items:center;justify-content:center">'
             f'<svg width="{int(sz * .77)}" height="{int(sz * .88)}" viewBox="0 0 40 46"><path d="M5 9h30l-3 34a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3z" fill="rgba(240,240,245,.85)" stroke="#999"/>'
             '<rect x="3" y="5" width="34" height="5" rx="2" fill="#ddd" stroke="#999"/></svg></div>')
    return (f'<div class="row" style="position:absolute;bottom:6px;left:50%;transform:translateX(-50%);height:{sz + 14}px;padding:0 8px;gap:6px;border-radius:18px;z-index:90;'
            f'background:rgba(255,255,255,{.22 if look.wall_dark else .35});border:1px solid rgba(255,255,255,.3);backdrop-filter:blur(30px)">{"".join(items)}{trash}</div>'), [a["name"] for a in dock + extra]


def desktop_icons(vm, look) -> tuple[str, list]:
    ids = vm["desktop_icons"]
    files = [vm["file_by_id"][i] for i in ids if i in vm["file_by_id"]]
    mac = look.os == "macos"
    col = "#fff"
    out = []
    names = []
    items = ([("Recycle Bin", None)] if not mac else []) + [(f["name"], f) for f in files]
    for i, (nm, f) in enumerate(items):
        x = (look.width - 104) if mac else 8
        y = (36 if mac else 8) + i * 96
        if y > look.height - 160:
            x = x - 100 if mac else x + 96
            y = (36 if mac else 8) + (i - int((look.height - 160) / 96) - 1) * 96
        ic = (file_icon(nm, 46) if f else '<span class="ms" style="font-size:44px;color:#ddd">delete</span>')
        if f:
            names.append(nm)
        out.append(f'<div style="position:absolute;left:{x}px;top:{y}px;width:92px;text-align:center;color:{col};font-size:12px;text-shadow:0 1px 3px rgba(0,0,0,.8)">'
                   f'{ic}<div style="line-height:1.2;max-height:30px;overflow:hidden;margin-top:3px;{"background:rgba(0,0,0,.0)" if mac else ""}">{esc(nm)}</div></div>')
    return "".join(out), names


# ----------------------------------------------------------------------------------------------- screens
def desktop(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Desktop with its icons and open windows (view = desktop), or one app in front (view = app)."""
    rng = look.rng
    mac = look.os == "macos"
    W, H = look.width, look.height
    top_off = 26 if mac else 0
    bottom_off = 80 if mac else 48
    wins = [w for w in vm["windows"] if not w.get("minimized")]
    running = {w["app_id"] for w in vm["windows"]}
    target_app = vm["app_by_id"].get(vm["screen_app"]) if vm["view"] == "app" else None
    if not target_app and vm["focus_folder"] and vm["focus_folder"] != "Desktop":
        # "open the file in Downloads": the file manager is open on that folder, in front
        target_app = next((a for a in vm["apps"] if a["logo_key"] in ("windows_explorer", "macos_finder")), None)
    if target_app:
        tw = next((w for w in vm["windows"] if w["app_id"] == target_app["app_id"]), None)
        wins = [w for w in wins if w is not tw] + [dict(tw or {"window_id": "_app", "app_id": target_app["app_id"], "title": target_app["name"]}, focused=True, minimized=False)]
        running.add(target_app["app_id"])
    focused = next((w for w in wins if w.get("focused")), wins[-1] if wins else None)
    order = [w for w in wins if w is not focused] + ([focused] if focused else [])
    shown: dict = {}
    frames = []
    n = len(order)
    for i, w in enumerate(order):
        a = vm["app_by_id"].get(w["app_id"])
        is_front = w is focused
        # the front window is maximised only when it is the only one on screen or an app was asked for; with several
        # windows (switch / close a window) they cascade so that every title bar stays visible
        if is_front and (target_app or (n == 1 and rng.random() < .5)):
            ww, wh = W - (40 if mac else 0) - rng.randint(0, 120), H - top_off - bottom_off - rng.randint(10, 60)
            x, y = (W - ww) // 2, top_off + 8
        else:
            ww, wh = int(W * rng.uniform(.52, .7)), int((H - top_off - bottom_off) * rng.uniform(.6, .82))
            wh = min(wh, H - top_off - bottom_off - 26 - (n - 1) * 30)       # room for every cascaded title bar
            x = int(rng.uniform(.04, .3) * W) + i * 36
            y = top_off + 20 + i * 30
            x, y = min(x, W - ww - 10), min(y, H - bottom_off - wh - 6)
        content, sh = app_content(vm, look, a, ww, wh, w)
        if is_front:
            for k, v in sh.items():
                shown.setdefault(k, []).extend(v)
        title = w.get("title") or (a or {}).get("name", "")
        shown.setdefault("windows", []).append(title)
        frames.append(frame(look, x, y, ww, wh, title, a, content, active=is_front, z=10 + i))
    icons, icon_names = desktop_icons(vm, look)
    if icon_names:
        shown.setdefault("files", []).extend(icon_names)
    chrome = ""
    if mac:
        chrome += menubar(vm, look, vm["app_by_id"].get(focused["app_id"]) if focused else None)
        d, names = dock_mac(vm, look, running)
        chrome += d
    else:
        d, names = taskbar(vm, look, running, focused["app_id"] if focused else None)
        chrome += d
    shown["apps"] = names
    panel = ""
    if opts.get("panel") == "control":
        panel = control_panel(vm, look)
        shown["settings"] = ["wifi", "bluetooth", "airplane_mode", "do_not_disturb", "night_shift", "dark_mode", "captions"]
    body = f'<div style="position:absolute;inset:0;background:{look.wallpaper}"></div>{icons}{"".join(frames)}{panel}{chrome}'
    return page(look, body, WIN_CSS, "mac" if mac else "winos"), shown


def control_panel(vm, look) -> str:
    """Windows 11 quick settings flyout (above the tray) / macOS Control Center (under the menu bar)."""
    s = vm["settings"]
    mac = look.os == "macos"
    tiles = [("wifi", "Wi-Fi" if not mac else "Wi-Fi", "wifi"), ("bluetooth", "Bluetooth", "bluetooth"), ("airplane_mode", "Airplane mode", "flight"),
             ("do_not_disturb", "Do not disturb" if not mac else "Focus", "do_not_disturb_on"), ("night_shift", "Night light" if not mac else "Night Shift", "nightlight"),
             ("dark_mode", "Dark mode", "dark_mode"), ("captions", "Live captions", "closed_caption"), ("hotspot", "Mobile hotspot", "wifi_tethering"),
             ("location", "Location", "location_on")]
    acc = "#0067c0" if not mac else "#007aff"
    t = "".join(f'<div style="width:{"30%" if not mac else "47%"};text-align:center;font-size:12px;margin-bottom:12px"><div style="height:{46 if not mac else 40}px;border-radius:{6 if not mac else 20}px;'
                f'background:{acc if s.get(k) else ("#3a3a3a" if look.dark else "#fbfbfb")};color:{"#fff" if s.get(k) else "var(--fg)"};border:1px solid var(--sep);display:flex;align-items:center;'
                f'justify-content:center;gap:8px;margin-bottom:5px"><span class="ms msf" style="font-size:20px">{ic}</span>{lab if mac else ""}</div>{"" if mac else lab}</div>'
                for k, lab, ic in tiles)
    sl = lambda ic, v: (f'<div class="row" style="gap:12px;margin:10px 4px"><span class="ms" style="font-size:20px">{ic}</span><div class="grow" style="height:{4 if not mac else 22}px;'
                        f'border-radius:11px;background:var(--sep);position:relative"><div style="width:{v * 10}%;height:100%;border-radius:11px;background:{acc if not mac else "#fff"};'
                        f'{"border:1px solid var(--sep)" if mac else ""}"></div></div></div>')
    w, h = (360, 400) if not mac else (320, 420)
    pos = f"right:12px;bottom:60px" if not mac else "right:10px;top:32px"
    return (f'<div style="position:absolute;{pos};width:{w}px;padding:16px;border-radius:{8 if not mac else 16}px;z-index:95;background:{"rgba(40,40,40,.96)" if look.dark else "rgba(243,243,243,.97)"};'
            f'box-shadow:0 12px 40px rgba(0,0,0,.35);border:1px solid var(--sep)"><div style="display:flex;flex-wrap:wrap;justify-content:space-between">{t}</div>'
            f'{sl("light_mode", s.get("brightness", 5))}{sl("volume_up", s.get("volume", 5))}'
            f'<div class="row" style="font-size:12px;margin-top:8px" class="sec"><span class="ms" style="font-size:16px">battery_full</span>&nbsp;{look.battery}%<span style="flex:1"></span>'
            f'<span class="ms" style="font-size:16px">settings</span></div></div>')


def start_menu(vm: dict, look: Look, opts: dict) -> tuple[str, dict]:
    """Windows Start menu (pinned apps + recommended files) / macOS Launchpad (all apps)."""
    rng = look.rng
    W, H = look.width, look.height
    apps = list(vm["apps"])
    if look.os == "macos":
        apps = sorted(apps, key=lambda a: a["name"].lower()) if rng.random() < .5 else (
            [a for aid in vm["dock"] for a in apps if a["app_id"] == aid] + [a for a in apps if a["app_id"] not in vm["dock"]])
        cols = 7
        per = cols * 5
        vis = apps[:per]
        cw = (W - 240) / cols
        cells = "".join(f'<div style="width:{cw:.0f}px;height:{(H - 200) / 5:.0f}px;text-align:center;color:#fff;font-size:13px;text-shadow:0 1px 2px rgba(0,0,0,.6)">'
                        f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "desktop", 256)}" style="width:{min(96, int(cw * .62))}px;height:{min(96, int(cw * .62))}px"><div class="ell" style="margin-top:4px">{esc(a["name"])}</div></div>'
                        for a in vis)
        body = (f'<div style="position:absolute;inset:0;background:{look.wallpaper};filter:blur(30px) brightness(.7)"></div>'
                f'<div style="position:absolute;top:30px;left:50%;transform:translateX(-50%);width:240px;height:28px;border-radius:8px;background:rgba(255,255,255,.2);'
                f'color:rgba(255,255,255,.8);font-size:13px;display:flex;align-items:center;justify-content:center;gap:4px"><span class="ms" style="font-size:16px">search</span>Search</div>'
                f'<div style="position:absolute;top:100px;left:120px;right:120px;display:flex;flex-wrap:wrap">{cells}</div>'
                f'<div style="position:absolute;bottom:30px;left:50%;transform:translateX(-50%);display:flex;gap:8px"><i style="width:8px;height:8px;border-radius:50%;background:#fff;display:block"></i>'
                f'<i style="width:8px;height:8px;border-radius:50%;background:rgba(255,255,255,.4);display:block"></i></div>')
        return page(look, body, WIN_CSS, "mac"), {"apps": [a["name"] for a in vis]}
    dock_ids = list(vm["dock"])
    pinned = ([a for aid in dock_ids for a in apps if a["app_id"] == aid] + [a for a in apps if a["app_id"] not in dock_ids])[:24]
    mw, mh = 640, min(H - 70, 720)
    x, y = (W - mw) // 2, H - 48 - mh - 12
    cells = "".join(f'<div style="width:{(mw - 48) / 6:.0f}px;height:88px;text-align:center;font-size:12px">'
                    f'<img alt="{esc(a["name"])}" src="{logo_src(a["logo_key"], a["name"], look.os, "desktop", 64)}" style="width:32px;height:32px;margin-top:8px"><div style="margin-top:6px;padding:0 2px;line-height:1.2;max-height:2.4em;overflow:hidden">{esc(a["name"])}</div></div>'
                    for a in pinned)
    rows_pinned = (len(pinned) + 5) // 6
    room = mh - 24 - 34 - 18 - 26 - rows_pinned * 84 - 34 - 62 - 10
    recs = sorted(vm["files"], key=lambda f: f["modified"], reverse=True)[:max(0, 2 * (room // 50))][:6]
    rec = "".join(f'<div class="row" style="width:50%;gap:10px;padding:8px 10px;font-size:12px">{file_icon(f["name"], 30)}<div class="grow"><div class="ell">{esc(f["name"])}</div>'
                  f'<div class="sec">{esc(rel_day(pdt(f["modified"]), vm["now"], look, "and"))}</div></div></div>' for f in recs)
    menu = (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{mw}px;height:{mh}px;border-radius:8px;background:{"rgba(36,36,36,.94)" if look.dark else "rgba(243,243,243,.95)"};'
            f'backdrop-filter:blur(40px);box-shadow:0 12px 40px rgba(0,0,0,.35);border:1px solid {"#3b3b3b" if look.dark else "#ddd"};z-index:80;overflow:hidden">'
            f'<div style="margin:24px 32px 18px;height:34px;border-radius:17px;background:var(--card);border:1px solid var(--sep);display:flex;align-items:center;gap:8px;padding:0 14px;'
            f'font-size:13px" class="sec"><span class="ms" style="font-size:18px">search</span>Search for apps, settings, and documents</div>'
            f'<div class="row" style="padding:0 36px 6px;font-size:14px"><b class="grow">Pinned</b><span style="font-size:12px;padding:3px 10px;background:var(--card);border-radius:4px">All &gt;</span></div>'
            f'<div style="display:flex;flex-wrap:wrap;padding:0 24px">{cells}</div>'
            f'<div class="row" style="padding:10px 36px 4px;font-size:14px"><b class="grow">Recommended</b></div><div style="display:flex;flex-wrap:wrap;padding:0 26px">{rec}</div>'
            f'<div class="row" style="position:absolute;left:0;right:0;bottom:0;height:62px;padding:0 50px;background:{"rgba(28,28,28,.9)" if look.dark else "rgba(234,234,234,.9)"};'
            f'border-top:1px solid var(--sep);gap:12px;font-size:13px">{avatar(vm["user"], 32, look, ios_grey=False)}{esc(vm["user"])}<span style="flex:1"></span><span class="ms">power_settings_new</span></div></div>')
    icons, _ = desktop_icons(vm, look)
    bar, names = taskbar(vm, look, {w["app_id"] for w in vm["windows"]}, None)
    body = f'<div style="position:absolute;inset:0;background:{look.wallpaper}"></div>{icons}{menu}{bar}'
    return page(look, body, WIN_CSS, "winos"), {"apps": [a["name"] for a in pinned] + names, "files": [f["name"] for f in recs]}
