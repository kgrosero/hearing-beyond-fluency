"""App catalogue for VoiceCmd device states: real app names with a `logo_key` per app (a design choice:
real logos, collected by the image pipeline, each with its recorded source).

APPS[logo_key] = (display name, category, platforms, aliases). Platforms: i = ios, a = android, w = windows, m = macos.
The same logo_key always means the same app and logo, whatever the platform; system apps that differ by platform have
separate keys (e.g. `ios_messages` vs `google_messages`). NEAR_NEIGHBOURS lists apps that sound alike or do similar
things, used as confounds for open_app / close_app (plan: Camera / Photos, Word / WordPad, Maps / Weather).
"""
from __future__ import annotations

# logo_key: (name, category, platforms, aliases)
APPS = {
    # --- system / phone
    "ios_phone": ("Phone", "communication", "i", []), "google_phone": ("Phone", "communication", "a", ["Dialer"]),
    "ios_messages": ("Messages", "communication", "im", ["iMessage", "texts"]),
    "google_messages": ("Messages", "communication", "a", ["texts"]),
    "ios_mail": ("Mail", "communication", "im", ["email"]), "gmail": ("Gmail", "communication", "aiwm", ["email"]),
    "ios_contacts": ("Contacts", "communication", "im", []), "google_contacts": ("Contacts", "communication", "a", []),
    "ios_camera": ("Camera", "photo_video", "i", []), "android_camera": ("Camera", "photo_video", "a", []),
    "windows_camera": ("Camera", "photo_video", "w", []),
    "ios_photos": ("Photos", "photo_video", "im", ["pictures"]), "google_photos": ("Photos", "photo_video", "a", ["Google Photos"]),
    "windows_photos": ("Photos", "photo_video", "w", ["pictures"]), "android_gallery": ("Gallery", "photo_video", "a", []),
    "ios_clock": ("Clock", "utilities", "i", ["alarms", "timer"]), "android_clock": ("Clock", "utilities", "a", ["alarms"]),
    "windows_clock": ("Clock", "utilities", "w", ["Alarms & Clock"]),
    "ios_calendar": ("Calendar", "productivity", "im", []), "google_calendar": ("Google Calendar", "productivity", "aiw", ["Calendar"]),
    "ios_reminders": ("Reminders", "productivity", "im", []), "ios_notes": ("Notes", "productivity", "im", []),
    "google_keep": ("Keep Notes", "productivity", "ai", ["Google Keep"]),
    "ios_settings": ("Settings", "system", "i", []), "android_settings": ("Settings", "system", "a", []),
    "windows_settings": ("Settings", "system", "w", []), "macos_settings": ("System Settings", "system", "m", ["Settings"]),
    "ios_weather": ("Weather", "news", "im", []), "google_weather": ("Weather", "news", "a", []),
    "ios_maps": ("Maps", "navigation", "im", ["Apple Maps"]), "google_maps": ("Google Maps", "navigation", "aiw", ["Maps"]),
    "waze": ("Waze", "navigation", "ai", []), "ios_music": ("Music", "media", "im", ["Apple Music"]),
    "ios_podcasts": ("Podcasts", "media", "im", ["Apple Podcasts"]), "ios_books": ("Books", "media", "im", ["Apple Books"]),
    "ios_appstore": ("App Store", "system", "im", []), "google_play": ("Play Store", "system", "a", ["Google Play"]),
    "ios_files": ("Files", "utilities", "i", []), "google_files": ("Files", "utilities", "a", ["Files by Google"]),
    "ios_calculator": ("Calculator", "utilities", "iw", []), "android_calculator": ("Calculator", "utilities", "a", []),
    "ios_health": ("Health", "health", "i", []), "ios_wallet": ("Wallet", "finance", "i", []),
    "ios_facetime": ("FaceTime", "communication", "im", []), "ios_home": ("Home", "smart_home", "im", ["Apple Home"]),
    "google_home": ("Google Home", "smart_home", "ai", ["Home"]), "alexa": ("Amazon Alexa", "smart_home", "ai", ["Alexa"]),
    "ios_safari": ("Safari", "browser", "im", []), "chrome": ("Chrome", "browser", "aiwm", ["Google Chrome"]),
    "edge": ("Microsoft Edge", "browser", "wa", ["Edge"]), "firefox": ("Firefox", "browser", "wmai", []),
    "ios_findmy": ("Find My", "utilities", "i", []), "ios_voicememos": ("Voice Memos", "utilities", "im", []),
    "android_recorder": ("Recorder", "utilities", "a", []), "google_assistant": ("Assistant", "utilities", "a", []),
    "ios_translate": ("Translate", "utilities", "i", []), "google_translate": ("Google Translate", "utilities", "a", ["Translate"]),
    "ios_shortcuts": ("Shortcuts", "utilities", "i", []), "ios_tv": ("TV", "media", "im", ["Apple TV"]),
    "ios_measure": ("Measure", "utilities", "i", []), "ios_magnifier": ("Magnifier", "utilities", "i", []),
    "ios_stocks": ("Stocks", "finance", "im", []), "ios_news": ("News", "news", "im", ["Apple News"]),
    "google_news": ("Google News", "news", "a", ["News"]), "youtube_music": ("YouTube Music", "media", "aiw", []),
    "google_drive": ("Drive", "productivity", "aiw", ["Google Drive"]), "google_docs": ("Google Docs", "productivity", "ai", ["Docs"]),
    "google_sheets": ("Google Sheets", "productivity", "ai", ["Sheets"]), "google_meet": ("Google Meet", "communication", "aiw", ["Meet"]),
    # --- desktop system
    "windows_explorer": ("File Explorer", "system", "w", ["Explorer", "files"]), "macos_finder": ("Finder", "system", "m", ["files"]),
    "windows_notepad": ("Notepad", "productivity", "w", []), "windows_wordpad": ("WordPad", "productivity", "w", []),
    "windows_paint": ("Paint", "photo_video", "w", []), "windows_snipping": ("Snipping Tool", "utilities", "w", []),
    "windows_terminal": ("Terminal", "utilities", "w", ["Command Prompt"]), "macos_terminal": ("Terminal", "utilities", "m", []),
    "windows_store": ("Microsoft Store", "system", "w", ["Store"]), "windows_mediaplayer": ("Media Player", "media", "w", []),
    "windows_mail": ("Outlook (new)", "communication", "w", ["Mail"]), "macos_preview": ("Preview", "photo_video", "m", []),
    "macos_textedit": ("TextEdit", "productivity", "m", []), "macos_quicktime": ("QuickTime Player", "media", "m", []),
    "macos_pages": ("Pages", "productivity", "mi", []), "macos_numbers": ("Numbers", "productivity", "mi", []),
    "macos_keynote": ("Keynote", "productivity", "mi", []), "macos_calculator": ("Calculator", "utilities", "m", []),
    "macos_activity": ("Activity Monitor", "utilities", "m", []), "macos_screenshot": ("Screenshot", "utilities", "m", []),
    "macos_photobooth": ("Photo Booth", "photo_video", "m", []),
    # --- third party
    "ms_word": ("Microsoft Word", "productivity", "wmai", ["Word"]), "ms_excel": ("Microsoft Excel", "productivity", "wmai", ["Excel"]),
    "ms_powerpoint": ("Microsoft PowerPoint", "productivity", "wmai", ["PowerPoint"]),
    "ms_outlook": ("Microsoft Outlook", "communication", "wmai", ["Outlook"]), "ms_teams": ("Microsoft Teams", "communication", "wmai", ["Teams"]),
    "ms_onenote": ("OneNote", "productivity", "wmai", []), "onedrive": ("OneDrive", "productivity", "wmai", []),
    "acrobat": ("Adobe Acrobat", "productivity", "wmai", ["Acrobat", "Acrobat Reader"]),
    "zoom": ("Zoom", "communication", "wmai", []), "slack": ("Slack", "communication", "wmai", []),
    "skype": ("Skype", "communication", "wmai", []), "discord": ("Discord", "social", "wmai", []),
    "whatsapp": ("WhatsApp", "communication", "aiwm", []), "telegram": ("Telegram", "communication", "aiwm", []),
    "signal": ("Signal", "communication", "aiwm", []), "messenger": ("Messenger", "communication", "aiw", []),
    "facebook": ("Facebook", "social", "ai", []), "instagram": ("Instagram", "social", "ai", []),
    "threads": ("Threads", "social", "ai", []), "x_twitter": ("X", "social", "ai", ["Twitter"]),
    "tiktok": ("TikTok", "social", "ai", []), "snapchat": ("Snapchat", "social", "ai", []),
    "linkedin": ("LinkedIn", "social", "ai", []), "reddit": ("Reddit", "social", "ai", []),
    "pinterest": ("Pinterest", "social", "ai", []), "spotify": ("Spotify", "media", "aiwm", []),
    "pandora": ("Pandora", "media", "ai", []), "audible": ("Audible", "media", "ai", ["Audiobooks"]),
    "youtube": ("YouTube", "media", "ai", []), "netflix": ("Netflix", "media", "aiw", []),
    "hulu": ("Hulu", "media", "ai", []), "disney_plus": ("Disney+", "media", "aiw", ["Disney Plus"]),
    "max": ("Max", "media", "ai", ["HBO Max", "HBO Now", "HBO"]), "peacock": ("Peacock", "media", "ai", []),
    "prime_video": ("Prime Video", "media", "aiw", ["Amazon Prime Video"]), "twitch": ("Twitch", "media", "ai", []),
    "vlc": ("VLC", "media", "wm", ["VLC media player"]), "kindle": ("Kindle", "media", "ai", []),
    "iheartradio": ("iHeartRadio", "media", "ai", []), "pocket_casts": ("Pocket Casts", "media", "ai", []),
    "amazon": ("Amazon Shopping", "shopping", "ai", ["Amazon"]), "walmart": ("Walmart", "shopping", "ai", []),
    "target": ("Target", "shopping", "ai", []), "instacart": ("Instacart", "shopping", "ai", []),
    "doordash": ("DoorDash", "shopping", "ai", []), "ubereats": ("Uber Eats", "shopping", "ai", []),
    "uber": ("Uber", "travel", "ai", []), "lyft": ("Lyft", "travel", "ai", []), "airbnb": ("Airbnb", "travel", "ai", []),
    "expedia": ("Expedia", "travel", "ai", []), "united": ("United", "travel", "ai", ["United Airlines"]),
    "delta": ("Fly Delta", "travel", "ai", ["Delta"]), "opentable": ("OpenTable", "travel", "ai", []),
    "yelp": ("Yelp", "travel", "ai", []), "paypal": ("PayPal", "finance", "ai", []), "venmo": ("Venmo", "finance", "ai", []),
    "chase": ("Chase", "finance", "ai", []), "cvs": ("CVS Pharmacy", "health", "ai", ["CVS"]),
    "walgreens": ("Walgreens", "health", "ai", []), "medisafe": ("Medisafe", "health", "ai", ["pill reminder"]),
    "mychart": ("MyChart", "health", "ai", []), "fitbit": ("Fitbit", "health", "ai", []),
    "strava": ("Strava", "health", "ai", []), "todoist": ("Todoist", "productivity", "aiwm", []),
    "evernote": ("Evernote", "productivity", "aiwm", []), "notion": ("Notion", "productivity", "aiwm", []),
    "dropbox": ("Dropbox", "productivity", "aiwm", []), "duolingo": ("Duolingo", "games", "ai", []),
    "candy_crush": ("Candy Crush", "games", "ai", []), "wordle": ("NYT Games", "games", "ai", ["Wordle"]),
    "ring": ("Ring", "smart_home", "ai", []), "nest": ("Nest", "smart_home", "ai", []),
    "smartthings": ("SmartThings", "smart_home", "a", []), "philips_hue": ("Hue", "smart_home", "ai", ["Philips Hue"]),
    "accuweather": ("AccuWeather", "news", "ai", []), "cnn": ("CNN", "news", "ai", []), "bbc_news": ("BBC News", "news", "ai", []),
    "espn": ("ESPN", "news", "ai", []), "nytimes": ("NYTimes", "news", "ai", ["New York Times"]),
    "shazam": ("Shazam", "media", "ai", []), "capcut": ("CapCut", "photo_video", "ai", []),
    "canva": ("Canva", "photo_video", "aiw", []), "lightroom": ("Lightroom", "photo_video", "aiwm", []),
    "photoshop": ("Photoshop", "photo_video", "wm", []), "vscode": ("Visual Studio Code", "productivity", "wm", ["VS Code"]),
    "obs": ("OBS Studio", "photo_video", "wm", ["OBS"]), "steam": ("Steam", "games", "wm", []),
    "be_my_eyes": ("Be My Eyes", "health", "ai", []), "voice_access": ("Voice Access", "utilities", "a", []),
    "seeing_ai": ("Seeing AI", "health", "ai", []), "google_lens": ("Google Lens", "utilities", "a", ["Lens"]),
    "qr_scanner": ("QR Scanner", "utilities", "ai", ["QR code reader"]), "nextdoor": ("Nextdoor", "social", "ai", []),
}

NEAR_NEIGHBOURS = [
    ["ios_camera", "ios_photos", "ios_facetime", "macos_photobooth"], ["android_camera", "google_photos", "android_gallery"],
    ["ms_word", "windows_wordpad", "windows_notepad", "google_docs", "macos_pages"],
    ["ms_excel", "google_sheets", "macos_numbers"], ["ms_powerpoint", "macos_keynote"],
    ["ios_maps", "google_maps", "waze", "ios_weather", "google_weather", "accuweather"],
    ["ios_messages", "google_messages", "messenger", "whatsapp", "signal", "telegram"],
    ["ios_mail", "gmail", "ms_outlook", "windows_mail"], ["zoom", "ms_teams", "google_meet", "skype", "ios_facetime"],
    ["ios_music", "spotify", "youtube_music", "pandora", "iheartradio", "shazam"],
    ["ios_podcasts", "pocket_casts", "audible", "ios_books", "kindle"],
    ["netflix", "hulu", "max", "peacock", "disney_plus", "prime_video", "ios_tv", "youtube", "twitch"],
    ["ios_reminders", "ios_notes", "todoist", "google_keep", "evernote", "notion", "ms_onenote"],
    ["ios_calendar", "google_calendar", "ios_clock", "android_clock"], ["uber", "lyft", "ubereats", "doordash"],
    ["amazon", "walmart", "target", "instacart"], ["facebook", "instagram", "threads", "messenger"],
    ["x_twitter", "threads", "tiktok", "snapchat"], ["cvs", "walgreens", "medisafe", "mychart", "ios_health"],
    ["ios_home", "google_home", "alexa", "ring", "nest", "philips_hue", "smartthings"],
    ["ios_files", "google_files", "google_drive", "dropbox", "onedrive", "windows_explorer", "macos_finder"],
    ["ios_settings", "android_settings", "windows_settings", "macos_settings"],
    ["chrome", "ios_safari", "edge", "firefox"], ["slack", "discord", "ms_teams"],
    ["acrobat", "macos_preview", "windows_photos"], ["ios_translate", "google_translate", "duolingo"],
    ["qr_scanner", "google_lens", "ios_camera", "android_camera"], ["cnn", "bbc_news", "nytimes", "ios_news", "google_news", "espn"],
    ["windows_snipping", "macos_screenshot", "windows_paint"],
]

OS_LETTER = {"ios": "i", "android": "a", "windows": "w", "macos": "m"}

# system apps every device of an os_style has (the generators add third-party apps and confounds on top)
CORE = {
    "ios": ["ios_phone", "ios_messages", "ios_mail", "ios_camera", "ios_photos", "ios_clock", "ios_calendar",
            "ios_settings", "ios_safari", "ios_music", "ios_maps", "ios_contacts"],
    "android": ["google_phone", "google_messages", "gmail", "android_camera", "google_photos", "android_clock",
                "google_calendar", "android_settings", "chrome", "google_maps", "google_contacts", "play_store_dummy"],
    "windows": ["windows_explorer", "edge", "windows_settings", "windows_store", "windows_mail", "windows_photos",
                "windows_clock", "windows_notepad"],
    "macos": ["macos_finder", "ios_safari", "ios_mail", "ios_messages", "ios_calendar", "ios_photos", "macos_settings",
              "ios_music", "macos_preview", "ios_notes"],
}
CORE["android"][-1] = "google_play"


def available(os_style: str) -> list[str]:
    letter = OS_LETTER[os_style]
    return [k for k, v in APPS.items() if letter in v[2]]


def app_record(logo_key: str, app_id: str) -> dict:
    name, cat, _, aliases = APPS[logo_key]
    return {"app_id": app_id, "name": name, "logo_key": logo_key, "category": cat, "aliases": list(aliases)}
