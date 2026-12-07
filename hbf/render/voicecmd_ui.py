"""Shared UI pieces for the VoiceCmd screenshot templates: theme, fonts, logos, avatars, wallpapers, status bars.

Every template (hbf/render/voicecmd_phone.py, voicecmd_desktop.py) builds an HTML string from a `Look` (OS, light or
dark mode, font, accent, wallpaper, density, battery / signal) and the view model of the device state
(hbf/render/voicecmd_render.py: view_model). Nothing here knows which entity the user asked for.
"""
from __future__ import annotations

import colorsys
import hashlib
import html
import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
from hbf.common.io_utils import DATA_DIR

VC_DIR = DATA_DIR / "images/voicecmd"  # logos, fonts, wallpapers (not shipped)
LOGOS = VC_DIR / "logos"
FONTS = VC_DIR / "fonts"
WALLS = VC_DIR / "wallpapers"
CATALOGUE = REPO / "configs/images/voicecmd_apps.yaml"


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def stable_int(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


# ----------------------------------------------------------------------------------------------- apps / logos
def norm_name(s: str) -> str:
    s = (s or "").lower().replace("+", " plus").replace("&", " and ")
    s = re.sub(r"['’`.]", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@lru_cache(maxsize=1)
def catalogue() -> dict:
    apps = yaml.safe_load(open(CATALOGUE))
    by_id = {}
    for a in apps:
        a.setdefault("desk", a["label"])
        a.setdefault("aka", [])
        a.setdefault("near", [])
        by_id[a["id"]] = a
    return by_id


PLAT_LETTER = {"ios": "i", "android": "a", "windows": "w", "macos": "m"}


@lru_cache(maxsize=None)
def _alias_index(os_name: str) -> dict:
    """name -> app id, preferring apps that exist on this OS (the iOS 'Maps' is Apple Maps, Android's is Google)."""
    letter = PLAT_LETTER[os_name]
    idx: dict[str, str] = {}
    later: dict[str, str] = {}
    for a in catalogue().values():
        names = [a["id"].replace("_", " "), a["label"], a["desk"], *a["aka"]]
        target = idx if letter in a["plat"] else later
        for n in names:
            target.setdefault(norm_name(n), a["id"])
    for k, v in later.items():
        idx.setdefault(k, v)
    return idx


def app_id(name: str, os_name: str) -> str | None:
    return _alias_index(os_name).get(norm_name(name))


def app_label(name: str, os_name: str, desktop: bool = False) -> str:
    """Label as the OS shows it: the state's own name wins unless it is a long alias of a catalogue app."""
    aid = app_id(name, os_name)
    if not aid:
        return name
    a = catalogue()[aid]
    return a["desk"] if desktop else a["label"]


@lru_cache(maxsize=1)
def logo_index() -> dict:
    p = LOGOS / "index.json"
    return json.load(open(p)) if p.exists() else {}


# the data pipeline's catalogue (hbf/voicecmd/catalog.py) gives some cross-platform keys one logo; on these platforms
# the platform's own app is drawn instead (same name, same function)
# Render-time realism fix (lead, 2026-11-28): a generic system app with an iOS logo_key on another OS is drawn with
# that platform's own system icon; the state's name (a generic label: Clock, Calendar, Mail, ...) is kept, so the
# tools still resolve it. Mapping recorded in the paper.
OS_LOGO_OVERRIDE = {
    ("android", "ios_phone"): "google_phone", ("android", "ios_messages"): "google_messages", ("android", "ios_contacts"): "google_contacts",
    ("android", "ios_mail"): "android_email", ("android", "ios_calendar"): "google_calendar", ("android", "ios_clock"): "android_clock",
    ("android", "ios_reminders"): "android_reminders", ("android", "ios_camera"): "android_camera", ("android", "ios_photos"): "google_photos",
    ("android", "ios_settings"): "android_settings", ("android", "ios_calculator"): "android_calculator", ("android", "ios_weather"): "google_weather",
    ("android", "ios_maps"): "google_maps", ("android", "ios_files"): "google_files", ("android", "ios_notes"): "google_keep",
    ("android", "ios_translate"): "google_translate", ("android", "ios_voicememos"): "android_recorder", ("android", "ios_appstore"): "google_play",
    ("windows", "ios_calendar"): "windows_calendar", ("windows", "ios_clock"): "windows_clock", ("windows", "ios_mail"): "windows_mail",
    ("windows", "ios_reminders"): "ms_todo", ("windows", "ios_calculator"): "windows_calculator", ("windows", "ios_settings"): "windows_settings",
    ("windows", "ios_camera"): "windows_camera", ("windows", "ios_photos"): "windows_photos", ("windows", "ios_files"): "windows_explorer",
    ("windows", "ios_appstore"): "windows_store",
    ("macos", "ios_calculator"): "macos_calculator", ("macos", "ios_settings"): "macos_settings", ("macos", "ios_files"): "macos_finder",
    ("macos", "ios_camera"): "macos_photobooth",
}


def logo_id(logo_key: str | None, name: str, os_name: str) -> str | None:
    """state apps[].logo_key -> logo file id (the ids of configs/images/voicecmd_apps.yaml are those logo_keys);
    falls back to matching the display name / aliases."""
    if logo_key:
        k = OS_LOGO_OVERRIDE.get((os_name, logo_key), logo_key)
        if k in logo_index():
            return k
    aid = app_id(name, os_name)
    return aid if aid in logo_index() else None


def logo_src(logo_key: str | None, name: str, os_name: str, style: str, size: int) -> str:
    """file:// URL of the normalised logo, or a data-URI letter tile for an app without a logo (counted by the
    renderer in meta.logo_fallbacks)."""
    aid = logo_id(logo_key, name, os_name)
    if aid:
        p = LOGOS / style / str(size) / f"{aid}.png"
        if p.exists():
            return p.as_uri()
    return letter_tile(name, style)


def letter_tile(name: str, style: str) -> str:
    h = stable_int("tile", name) % 360
    r, g, b = (int(255 * c) for c in colorsys.hls_to_rgb(h / 360, 0.45, 0.55))
    letter = esc((name.strip() or "?")[0].upper())
    shape = ('<rect width="100" height="100" rx="22.5"/>' if style == "ios" else
             '<circle cx="50" cy="50" r="50"/>' if style == "android" else '<rect width="100" height="100" rx="18"/>')
    shape = shape.replace("/>", f' fill="rgb({r},{g},{b})"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{shape}<text x="50" y="66" '
           f'font-family="sans-serif" font-size="46" font-weight="600" fill="#fff" text-anchor="middle">{letter}'
           f'</text></svg>')
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def is_fallback(logo_key: str | None, name: str, os_name: str) -> bool:
    return logo_id(logo_key, name, os_name) is None


# ----------------------------------------------------------------------------------------------- look
PHONE_FONTS = {"ios": ["inter", "inter", "nunito-sans", "source-sans-3"],
               "android": ["roboto", "roboto", "noto-sans", "open-sans"]}
DESK_FONTS = {"windows": ["open-sans", "noto-sans", "source-sans-3", "ibm-plex-sans"],
              "macos": ["inter", "inter", "nunito-sans", "lato"]}
ACCENTS = {"ios": ["#007AFF", "#0A84FF"], "android": ["#0B57D0", "#386A20", "#8C4A00", "#6750A4", "#006A6A"],
           "windows": ["#005FB8", "#0078D4", "#8E44AD", "#107C10", "#C239B3"], "macos": ["#007AFF", "#8E5CF7", "#FF6B6B", "#34C759"]}


@dataclass
class Look:
    os: str                      # ios | android | windows | macos
    dark: bool
    font: str
    accent: str
    wallpaper: str               # CSS background value
    wall_dark: bool              # wallpaper is dark (white text on it)
    density: float               # row-height multiplier
    battery: int
    signal: int
    clock24: bool
    width: int
    height: int
    scale: float
    rng: random.Random = field(repr=False, default_factory=random.Random)

    @property
    def phone(self) -> bool:
        return self.os in ("ios", "android")


def make_look(os_name: str, seed: int, dark: bool | None = None) -> Look:
    rng = random.Random(seed)
    phone = os_name in ("ios", "android")
    dark = (rng.random() < 0.3) if dark is None else dark
    font = rng.choice(PHONE_FONTS[os_name] if phone else DESK_FONTS[os_name])
    wall, wall_dark = wallpaper(rng, dark)
    if phone:
        w, h = rng.choice([(390, 844), (393, 852), (375, 812), (428, 926)] if os_name == "ios"
                          else [(412, 915), (393, 873), (384, 854), (412, 892)])
        scale = 2.0
    else:
        w, h = rng.choice([(1440, 900), (1366, 768), (1536, 864), (1280, 800), (1600, 900)])
        scale = 1.0
    return Look(os=os_name, dark=dark, font=font, accent=rng.choice(ACCENTS[os_name]), wallpaper=wall,
                wall_dark=wall_dark, density=rng.choice([0.92, 1.0, 1.0, 1.08]), battery=rng.randint(14, 100),
                signal=rng.randint(2, 4), clock24=(rng.random() < 0.15), width=w, height=h, scale=scale, rng=rng)


PALETTES = [
    ["#0f2027", "#203a43", "#2c5364", "#8fd3f4"], ["#ff9a8b", "#ff6a88", "#ff99ac", "#fad0c4"],
    ["#1e3c72", "#2a5298", "#6dd5ed", "#c471ed"], ["#134e5e", "#71b280", "#d4fc79", "#96e6a1"],
    ["#41295a", "#2f0743", "#c33764", "#1d2671"], ["#f7971e", "#ffd200", "#ff512f", "#dd2476"],
    ["#0b486b", "#f56217", "#3a6073", "#16222a"], ["#355c7d", "#6c5b7b", "#c06c84", "#f67280"],
    ["#e0eafc", "#cfdef3", "#a1c4fd", "#c2e9fb"], ["#232526", "#414345", "#5f2c82", "#49a09d"],
    ["#00467f", "#a5cc82", "#2193b0", "#6dd5ed"], ["#fceabb", "#f8b500", "#f3904f", "#3b4371"],
    ["#1a2a6c", "#b21f1f", "#fdbb2d", "#22c1c3"], ["#3e5151", "#decba4", "#76b852", "#8dc26f"],
    ["#000428", "#004e92", "#4286f4", "#373b44"], ["#ee9ca7", "#ffdde1", "#c9d6ff", "#e2e2e2"],
]


@lru_cache(maxsize=1)
def photo_walls() -> list[Path]:
    """Generated landscape / abstract wallpapers ($DATA_DIR/images/voicecmd/wallpapers, FLUX; no people)."""
    if not WALLS.exists():
        return []
    return sorted(p for p in WALLS.glob("*.jpg"))


def wallpaper(rng: random.Random, dark: bool) -> tuple[str, bool]:
    walls = photo_walls()
    if walls and rng.random() < 0.55:
        p = rng.choice(walls)
        is_dark = "_dark" in p.stem or dark
        return f"url('{p.as_uri()}') center/cover no-repeat, #222", True
    pal = rng.choice(PALETTES)
    style = rng.choice(["mesh", "mesh", "waves", "bloom"])
    lum0 = sum(int(pal[0][i:i + 2], 16) for i in (1, 3, 5)) / 765
    if style in ("waves", "bloom"):
        return svg_wall(rng, pal, style), lum0 < 0.62 or dark
    stops = []
    for c in rng.sample(pal, k=3):
        x, y = rng.randint(0, 100), rng.randint(0, 100)
        stops.append(f"radial-gradient(at {x}% {y}%, {c} 0, transparent {rng.randint(45, 75)}%)")
    base = f"linear-gradient({rng.randint(0, 360)}deg, {pal[0]}, {pal[-1]})"
    lum = sum(int(pal[0][i:i + 2], 16) for i in (1, 3, 5)) / 765
    return ", ".join(stops + [base]), lum < 0.62 or dark


def svg_wall(rng: random.Random, pal: list[str], style: str) -> str:
    """Procedural wallpapers in the style of stock OS wallpapers: layered waves, or a Windows-11-like bloom of
    translucent petals. Returned as a CSS background (SVG data URI)."""
    import base64
    W, H = 1000, 1000
    parts = [f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{pal[0]}"/>'
             f'<stop offset="1" stop-color="{pal[-1]}"/></linearGradient><filter id="b"><feGaussianBlur stdDeviation="{rng.randint(6, 18)}"/></filter></defs>'
             f'<rect width="{W}" height="{H}" fill="url(#g)"/>']
    if style == "waves":
        for i in range(5):
            y = 300 + i * 140 + rng.randint(-40, 40)
            a1, a2 = rng.randint(60, 200), rng.randint(60, 200)
            col = pal[(i + 1) % len(pal)]
            parts.append(f'<path d="M0,{y} C{W * .3},{y - a1} {W * .6},{y + a2} {W},{y - 40} L{W},{H} L0,{H}z" fill="{col}" '
                         f'opacity="{rng.uniform(.35, .7):.2f}"/>')
    else:
        cx, cy = rng.randint(350, 650), rng.randint(450, 700)
        n = rng.randint(5, 8)
        for i in range(n):
            ang = -90 + (i - n / 2) * rng.uniform(16, 26)
            col = pal[i % len(pal)]
            parts.append(f'<ellipse cx="{cx}" cy="{cy - 230}" rx="{rng.randint(90, 140)}" ry="{rng.randint(240, 320)}" fill="{col}" '
                         f'opacity="{rng.uniform(.45, .8):.2f}" transform="rotate({ang + 90:.0f} {cx} {cy})" filter="url(#b)"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice">{"".join(parts)}</svg>'
    return f"url('data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}') center/cover no-repeat, {pal[0]}"


# ----------------------------------------------------------------------------------------------- avatars
AVATAR_COLOURS = ["#F2994A", "#EB5757", "#6FCF97", "#2D9CDB", "#9B51E0", "#56CCF2", "#BB6BD9", "#27AE60",
                  "#F2C94C", "#219653", "#2F80ED", "#E07A5F", "#3D405B", "#81B29A"]


def initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.strip()) if p and p[0].isalpha()]
    if not parts:
        return "#"
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


def avatar(name: str, size: int, look: Look, ios_grey: bool | None = None) -> str:
    """Initials avatar. iOS contacts use grey gradient discs, Android / desktop apps use coloured discs."""
    grey = look.os == "ios" if ios_grey is None else ios_grey
    if grey:
        bg = "linear-gradient(180deg,#a5abb8,#858994)"
    else:
        bg = AVATAR_COLOURS[stable_int("av", name) % len(AVATAR_COLOURS)]
    fs = int(size * 0.42)
    return (f'<div class="av" style="width:{size}px;height:{size}px;min-width:{size}px;background:{bg};'
            f'font-size:{fs}px;line-height:{size}px">{esc(initials(name))}</div>')


# ----------------------------------------------------------------------------------------------- css
def font_faces() -> str:
    out = []
    for p in sorted(FONTS.glob("*.woff2")):
        m = re.match(r"(.+)-(\d00)$", p.stem)
        if m:
            out.append(f"@font-face{{font-family:'{m.group(1)}';font-weight:{m.group(2)};src:url('{p.as_uri()}')}}")
    for fam in ("rounded", "outlined"):
        p = FONTS / f"material-symbols-{fam}.woff2"
        if p.exists():
            out.append(f"@font-face{{font-family:'ms-{fam}';src:url('{p.as_uri()}')}}")
    return "\n".join(out)


def base_css(look: Look) -> str:
    d = look.dark
    if look.os == "ios":
        bg, fg, fg2, sep, card, grouped = (("#000", "#fff", "#8d8d93", "#38383a", "#1c1c1e", "#000") if d else
                                           ("#fff", "#000", "#8a8a8e", "#d8d8dc", "#fff", "#f2f2f7"))
    elif look.os == "android":
        bg, fg, fg2, sep, card, grouped = (("#121316", "#e3e2e6", "#a9abb3", "#2c2e33", "#1d1f23", "#121316") if d else
                                           ("#f8f9ff", "#1a1c1e", "#5d5f66", "#e1e2ec", "#ffffff", "#f1f3fb"))
    elif look.os == "windows":
        bg, fg, fg2, sep, card, grouped = (("#202020", "#fff", "#c5c5c5", "#3a3a3a", "#2b2b2b", "#1c1c1c") if d else
                                           ("#f3f3f3", "#1b1b1b", "#5f5f5f", "#e5e5e5", "#ffffff", "#f9f9f9"))
    else:
        bg, fg, fg2, sep, card, grouped = (("#1e1e1e", "#f5f5f7", "#98989d", "#3a3a3c", "#2a2a2c", "#252527") if d else
                                           ("#ffffff", "#1d1d1f", "#86868b", "#e3e3e6", "#ffffff", "#f5f5f7"))
    rh = look.density
    return f"""
{font_faces()}
:root{{--bg:{bg};--fg:{fg};--fg2:{fg2};--sep:{sep};--card:{card};--grouped:{grouped};--accent:{look.accent};
--rh:{rh};--font:'{look.font}',sans-serif}}
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{width:{look.width}px;height:{look.height}px;overflow:hidden}}
body{{font-family:var(--font);color:var(--fg);background:var(--bg);-webkit-font-smoothing:antialiased;position:relative}}
.ms{{font-family:'ms-rounded';font-weight:normal;font-style:normal;line-height:1;letter-spacing:normal;
text-transform:none;display:inline-block;white-space:nowrap;direction:ltr;-webkit-font-feature-settings:'liga';
font-feature-settings:'liga';font-variation-settings:'FILL' 0,'wght' 400,'GRAD' 0,'opsz' 24;vertical-align:middle}}
.msf{{font-variation-settings:'FILL' 1,'wght' 400,'GRAD' 0,'opsz' 24}}
.mso{{font-family:'ms-outlined'}}
.av{{border-radius:50%;color:#fff;text-align:center;font-weight:500;overflow:hidden;flex-shrink:0;letter-spacing:.3px}}
.row{{display:flex;align-items:center}}
.grow{{flex:1;min-width:0}}
.ell{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.sec{{color:var(--fg2)}}
.toggle{{width:51px;height:31px;border-radius:16px;background:#e9e9eb;position:relative;flex-shrink:0}}
.toggle::after{{content:'';position:absolute;top:2px;left:2px;width:27px;height:27px;border-radius:50%;background:#fff;
box-shadow:0 2px 4px rgba(0,0,0,.25)}}
.toggle.on{{background:#34c759}} .toggle.on::after{{left:22px}}
body.dark .toggle{{background:#39393d}}
.atoggle{{width:52px;height:32px;border-radius:16px;background:var(--sep);border:2px solid #74777f;position:relative;flex-shrink:0}}
.atoggle::after{{content:'';position:absolute;top:6px;left:6px;width:16px;height:16px;border-radius:50%;background:#74777f}}
.atoggle.on{{background:var(--accent);border-color:var(--accent)}} .atoggle.on::after{{left:24px;top:2px;width:24px;height:24px;background:#fff}}
.badge{{position:absolute;top:-6px;right:-6px;min-width:22px;height:22px;border-radius:11px;background:#ff3b30;
color:#fff;font-size:13px;font-weight:600;text-align:center;line-height:22px;padding:0 6px;font-family:var(--font)}}
"""


# ----------------------------------------------------------------------------------------------- status bars
def ios_signal(n: int, col: str) -> str:
    bars = "".join(f'<rect x="{i * 5}" y="{9 - i * 2.4:.1f}" width="3.2" height="{3 + i * 2.4:.1f}" rx="0.9" '
                   f'fill="{col if i < n else col}" opacity="{1 if i < n else 0.3}"/>' for i in range(4))
    return f'<svg width="18" height="12" viewBox="0 0 18 12">{bars}</svg>'


def ios_wifi(col: str) -> str:
    return (f'<svg width="16" height="12" viewBox="0 0 16 12"><path d="M8 11.5l2.2-2.6a3.2 3.2 0 0 0-4.4 0z" fill="{col}"/>'
            f'<path d="M3.6 6.9l1.4 1.6a4.4 4.4 0 0 1 6 0l1.4-1.6a6.6 6.6 0 0 0-8.8 0z" fill="{col}"/>'
            f'<path d="M1.2 4.2l1.4 1.6a7.9 7.9 0 0 1 10.8 0l1.4-1.6a10.1 10.1 0 0 0-13.6 0z" fill="{col}"/></svg>')


def ios_battery(level: int, col: str) -> str:
    w = max(2, round(19 * level / 100))
    fill = "#ff3b30" if level <= 20 else col
    return (f'<svg width="27" height="13" viewBox="0 0 27 13"><rect x="0.5" y="0.5" width="23" height="12" rx="3.5" '
            f'fill="none" stroke="{col}" opacity=".4"/><rect x="2" y="2" width="{w}" height="9" rx="2" fill="{fill}"/>'
            f'<path d="M25 4.5v4c.8-.3 1.3-1.1 1.3-2s-.5-1.7-1.3-2z" fill="{col}" opacity=".4"/></svg>')


def fmt_time(hhmm: str, clock24: bool, ampm: bool = False) -> str:
    h, m = (int(x) for x in hhmm.split(":")[:2])
    if clock24:
        return f"{h:02d}:{m:02d}"
    hh = h % 12 or 12
    return f"{hh}:{m:02d}" + ((" AM" if h < 12 else " PM") if ampm else "")


def status_bar(look: Look, now_hhmm: str, on_wall: bool = False, wifi: bool = True) -> str:
    col = "#fff" if (on_wall and look.wall_dark) or (not on_wall and look.dark) else "#000"
    if look.os == "ios":
        t = fmt_time(now_hhmm, look.clock24)
        return (f'<div class="sb" style="position:absolute;top:0;left:0;right:0;height:50px;display:flex;'
                f'align-items:center;justify-content:space-between;padding:6px 30px 0 46px;z-index:50;color:{col}">'
                f'<div style="font-weight:600;font-size:17px;letter-spacing:-.2px;font-family:inter,sans-serif">{t}</div>'
                f'<div style="display:flex;gap:6px;align-items:center">{ios_signal(look.signal, col)}'
                f'{ios_wifi(col) if wifi else ""}{ios_battery(look.battery, col)}</div></div>'
                f'<div style="position:absolute;top:11px;left:50%;transform:translateX(-50%);width:124px;height:36px;'
                f'border-radius:20px;background:#000;z-index:60"></div>')
    t = fmt_time(now_hhmm, look.clock24)
    batt = ["battery_1_bar", "battery_2_bar", "battery_3_bar", "battery_4_bar", "battery_5_bar", "battery_6_bar",
            "battery_full"][min(6, look.battery // 15)]
    sig = f"signal_cellular_{look.signal}_bar" if look.signal < 4 else "signal_cellular_4_bar"
    return (f'<div class="sb" style="position:absolute;top:0;left:0;right:0;height:36px;display:flex;align-items:center;'
            f'justify-content:space-between;padding:4px 22px 0 26px;z-index:50;color:{col};font-family:roboto,sans-serif">'
            f'<div style="font-size:14px;font-weight:500">{t}</div>'
            f'<div style="position:absolute;left:50%;top:9px;width:18px;height:18px;border-radius:50%;background:#000;'
            f'transform:translateX(-50%)"></div>'
            f'<div style="display:flex;gap:3px;align-items:center;font-size:17px">'
            f'{"<span class=\'ms msf\'>wifi</span>" if wifi else ""}<span class="ms msf">{sig}</span>'
            f'<span class="ms msf" style="transform:rotate(90deg)">{batt}</span>'
            f'<span style="font-size:13px;font-weight:500">{look.battery}%</span></div></div>')


def home_indicator(look: Look, on_dark: bool) -> str:
    col = "#fff" if on_dark else "#000"
    if look.os == "ios":
        return (f'<div style="position:absolute;bottom:8px;left:50%;transform:translateX(-50%);width:134px;height:5px;'
                f'border-radius:3px;background:{col};z-index:55"></div>')
    return (f'<div style="position:absolute;bottom:8px;left:50%;transform:translateX(-50%);width:108px;height:4px;'
            f'border-radius:2px;background:{col};opacity:.8;z-index:55"></div>')


def page(look: Look, body: str, extra_css: str = "", body_class: str = "") -> str:
    cls = (body_class + (" dark" if look.dark else "")).strip()
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{base_css(look)}\n{extra_css}</style></head>"
            f"<body class='{cls}'>{body}</body></html>")


# ----------------------------------------------------------------------------------------------- art
def art(title: str, size_w: int, size_h: int, radius: int = 6, text: bool = True, kind: str = "album") -> str:
    """Generated cover art (album, podcast, poster, book): abstract gradient + shapes + the title as typeset text.
    Never a real cover and never a photo of a person."""
    r = random.Random(stable_int("art", title))
    h1 = r.random()
    h2 = (h1 + r.uniform(0.15, 0.5)) % 1
    c1 = "#%02x%02x%02x" % tuple(int(255 * c) for c in colorsys.hls_to_rgb(h1, r.uniform(.25, .6), r.uniform(.4, .9)))
    c2 = "#%02x%02x%02x" % tuple(int(255 * c) for c in colorsys.hls_to_rgb(h2, r.uniform(.2, .7), r.uniform(.4, .9)))
    shapes = []
    for _ in range(r.randint(1, 3)):
        x, y, s = r.randint(-20, 90), r.randint(-20, 90), r.randint(25, 80)
        op = r.uniform(.15, .45)
        if r.random() < .5:
            shapes.append(f'<div style="position:absolute;left:{x}%;top:{y}%;width:{s}%;height:{s}%;border-radius:50%;'
                          f'background:rgba(255,255,255,{op:.2f})"></div>')
        else:
            shapes.append(f'<div style="position:absolute;left:{x}%;top:{y}%;width:{s}%;height:{s // 3}%;'
                          f'transform:rotate({r.randint(-40, 40)}deg);background:rgba(0,0,0,{op:.2f})"></div>')
    label = ""
    if text:
        fs = max(9, int(min(size_w, size_h) * (0.12 if kind != "poster" else 0.13)))
        style = r.choice(["font-weight:800;text-transform:uppercase;letter-spacing:.5px",
                          "font-weight:700", "font-weight:600;font-style:italic", "font-weight:300;letter-spacing:1px"])
        pos = r.choice(["left:8%;bottom:8%;right:8%", "left:8%;top:8%;right:8%", "left:6%;right:6%;top:38%;text-align:center"])
        label = (f'<div style="position:absolute;{pos};color:#fff;font-size:{fs}px;line-height:1.08;{style};'
                 f'text-shadow:0 1px 3px rgba(0,0,0,.35);overflow:hidden;max-height:80%">{esc(title)}</div>')
    return (f'<div style="position:relative;width:{size_w}px;height:{size_h}px;min-width:{size_w}px;border-radius:{radius}px;'
            f'overflow:hidden;background:linear-gradient({r.randint(0, 360)}deg,{c1},{c2})">{"".join(shapes)}{label}</div>')


FILE_ICON = {"docx": ("#2B579A", "W"), "doc": ("#2B579A", "W"), "xlsx": ("#217346", "X"), "xls": ("#217346", "X"),
             "csv": ("#217346", "X"), "pptx": ("#D24726", "P"), "pdf": ("#E2231A", "PDF"), "txt": ("#6b7280", "TXT"),
             "jpg": ("#0ea5e9", "JPG"), "jpeg": ("#0ea5e9", "JPG"), "png": ("#0ea5e9", "PNG"), "heic": ("#0ea5e9", "HEIC"),
             "mp3": ("#a855f7", "MP3"), "m4a": ("#a855f7", "M4A"), "mp4": ("#f59e0b", "MP4"), "mov": ("#f59e0b", "MOV"),
             "zip": ("#78716c", "ZIP"), "pages": ("#f59e0b", "PAGES"), "numbers": ("#16a34a", "NUM"),
             "key": ("#2563eb", "KEY"), "odt": ("#2B579A", "ODT"), "rtf": ("#6b7280", "RTF")}


def ext_of(name: str) -> str:
    m = re.search(r"\.([A-Za-z0-9]{1,7})$", name or "")
    return m.group(1).lower() if m else ""


def file_icon(name: str, size: int, folder: bool = False) -> str:
    """A document icon (folded corner sheet with a coloured type band), or a folder."""
    if folder:
        return (f'<svg width="{size}" height="{size}" viewBox="0 0 48 48"><path d="M4 12a3 3 0 0 1 3-3h11l4 4h19a3 3 0 0 1 '
                f'3 3v21a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3z" fill="#5aa9f0"/><path d="M4 17h40v20a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3z" '
                f'fill="#7cc0fb"/></svg>')
    col, lab = FILE_ICON.get(ext_of(name), ("#64748b", (ext_of(name) or "FILE").upper()[:4]))
    fs = 11 if len(lab) <= 2 else 8 if len(lab) <= 3 else 6.5
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 48 48"><path d="M10 3h20l10 10v30a2 2 0 0 1-2 2H10a2 2 0 0 1-2-2V5'
            f'a2 2 0 0 1 2-2z" fill="#fff" stroke="#c9ced6"/><path d="M30 3v8a2 2 0 0 0 2 2h8" fill="#e8ebf0" stroke="#c9ced6"/>'
            f'<rect x="4" y="25" width="30" height="14" rx="2" fill="{col}"/><text x="19" y="35.5" font-family="sans-serif" '
            f'font-size="{fs}" font-weight="700" fill="#fff" text-anchor="middle">{esc(lab)}</text></svg>')
