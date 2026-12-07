"""Value pools for VoiceCmd device states and scenarios, with the train / dev / test partition.

Every open-class value (person-name tokens, file topics, media titles and artists, drugs, businesses, streets, group
names, target apps) is assigned to exactly one split by `split_of(cls, value)` = sha256(salt, cls, normalised value):
train < 0.8 <= dev < 0.9 <= test. A value used by SAP-Cmd is blocked from every synthetic split
(`block()`), so the synthetic data never contains a real-test value. Closed vocabularies (rooms, settings, list
names, event types, saved-place names like "Home") are shared by all splits.

Names: configs/voicecmd/names.json (Faker en_US lists + the FDB generator's pools; provenance inside).
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SALT = "voicecmd_v1"
FRACS = (0.8, 0.9)  # train < 0.8 <= dev < 0.9 <= test
_BLOCK: dict[str, set] = {}


def nkey(v: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", str(v).lower())).strip()


def split_of(cls: str, value: str) -> str:
    h = int(hashlib.sha256(f"{SALT}|{cls}|{nkey(value)}".encode()).hexdigest()[:12], 16) / 16 ** 12
    return "train" if h < FRACS[0] else "dev" if h < FRACS[1] else "test"


def block(cls: str, values):
    _BLOCK.setdefault(cls, set()).update(nkey(v) for v in values)


def blocked(cls: str, value) -> bool:
    return nkey(value) in _BLOCK.get(cls, set())


def pool(cls: str, values, split: str | None) -> list:
    """Values of `cls` in `split` (None = all splits = SAP-Cmd confounds), minus blocked ones."""
    out = [v for v in values if not blocked(cls, v)]
    return out if split is None else [v for v in out if split_of(cls, v) == split]


@lru_cache(maxsize=1)
def names():
    d = json.load(open(REPO / "configs/voicecmd/names.json"))
    return d["first"], d["last"]


# ------------------------------------------------------------------------------------------- closed vocabularies
ROOMS = ["living room", "kitchen", "bedroom", "den", "office", "basement", "attic", "garage", "nursery", "playroom",
         "bathroom", "dining room", "hallway", "porch", "patio", "guest room", "laundry room", "back yard",
         "front yard", "master bedroom", "kids' room", "study", "sunroom", "mudroom"]
LIST_NAMES = [("Shopping", ["shopping", "grocery", "groceries"]), ("Gift ideas", ["gift", "gifts", "gift list"]),
              ("To-do", ["to do", "todo", "to-do list"]), ("Packing", ["packing list"]),
              ("Hardware store", ["hardware"]), ("Pharmacy", ["pharmacy list"]), ("Costco", []), ("Target run", ["target"]),
              ("Party supplies", ["party"]), ("Books to read", ["reading list", "books"]), ("Movies to watch", ["movies"]),
              ("Weekend chores", ["chores"]), ("Camping gear", ["camping"]), ("Garden", ["garden list"])]
SAVED_PLACE_NAMES = ["Home", "Work", "Gym", "School", "Mom's house", "Dad's house", "Grandma's house", "The office",
                     "Church", "Daycare", "Physical therapy", "Pharmacy", "Doctor's office", "Grocery store",
                     "Sister's place", "Brother's place", "Community center", "Library", "Park and ride",
                     "Dialysis center", "Day program", "Pool"]
EVENT_TYPES = ["Dentist appointment", "Team sync", "Budget review", "Physical therapy", "Book club", "Parent-teacher conference",
               "Haircut", "Car service", "Yoga class", "Doctor's appointment", "Speech therapy", "Lunch", "Coffee",
               "Dinner", "Project kickoff", "Weekly check-in", "Board meeting", "Volunteer shift", "Piano lesson",
               "Soccer practice", "Vet appointment", "Eye exam", "Support group", "Quarterly planning", "Interview",
               "Housing inspection", "Pharmacy pickup", "Family call", "Choir rehearsal", "Swim lesson"]
MESSAGE_TEXTS = [
    "I'm running about ten minutes late", "Can you pick up milk on the way home", "Call me when you get a chance",
    "Happy birthday, hope you have a great day", "I'm outside", "Thanks for dinner last night", "Running late, start without me",
    "Can we move lunch to one o'clock", "I left my keys at your place", "The meeting is cancelled", "Did you feed the dog",
    "I'll be home by six", "Can you send me the address", "Good luck today", "I'm at the pharmacy now",
    "Let me know when you land", "See you at the game", "Don't forget your umbrella", "Please call the landlord",
    "I need a ride tomorrow morning", "The package arrived", "Love you, see you soon", "On my way",
    "Is the store still open", "I got the tickets", "Can you water the plants", "My appointment ran late",
    "We need more coffee", "Can you check on Grandma", "I finished the report", "Are you free Saturday",
    "The bus is delayed", "I'll bring dessert", "Text me the gate code", "Can you record the game for me",
    "I'm leaving work now", "Remind me what time the party starts", "I booked the table for seven",
    "The car is ready", "Can you grab my prescription", "I'm feeling better today", "Meet me at the front entrance",
    "The kids are asleep", "I'll call you after my therapy session", "Please bring the charger", "Dinner is ready",
]
REMINDER_TEXTS = [
    "take out the recycling", "call the insurance company", "water the plants", "pay the electric bill",
    "renew my library books", "charge my wheelchair battery", "pick up the dry cleaning", "book a haircut",
    "send the rent check", "change the air filter", "check the mail", "order more coffee filters",
    "return the library DVD", "schedule the car inspection", "drink a glass of water", "stretch my legs",
    "call the pharmacy", "move the laundry to the dryer", "feed the cat", "lock the back door",
    "bring the folding chairs", "email the landlord", "back up my phone", "buy stamps", "test the smoke alarm",
    "pack my gym bag", "confirm the ride for Monday", "put the trash bins out", "defrost the chicken",
    "take a break", "check my blood pressure", "refill the bird feeder", "clean the coffee maker",
]

# ------------------------------------------------------------------------------------------- open classes
FILE_TOPICS = [
    "Lease agreement", "Lease addendum", "Q1 report", "Q2 report", "Q3 report", "Q4 report", "Budget", "Budget draft",
    "Tax return", "W-2", "Resume", "Cover letter", "Meeting notes", "Project plan", "Grant proposal", "Invoice",
    "Receipt", "Insurance card", "Medical history", "Care plan", "Therapy notes", "Exercise plan", "Recipe book",
    "Garden plan", "Wedding guest list", "Seating chart", "Travel itinerary", "Boarding pass", "Car title",
    "Warranty", "User manual", "Lab results", "Prescription list", "Vaccination record", "School schedule",
    "Volunteer roster", "Newsletter", "Flyer", "Brochure", "Sales forecast", "Inventory", "Timesheet",
    "Expense report", "Mileage log", "Bank statement", "Credit report", "Loan application", "Mortgage statement",
    "Utility bill", "Phone bill", "Lesson plan", "Syllabus", "Thesis draft", "Book chapter", "Poem", "Speech",
    "Eulogy", "Birthday card", "Thank you note", "Party invite", "Floor plan", "Moving checklist", "Packing list",
    "Holiday letter", "Family tree", "Photo album", "Scanned letter", "Power of attorney", "Living will",
    "Rental application", "Pet records", "Adoption papers", "Benefits summary", "Claim form", "Appeal letter",
    "IEP meeting", "Accessibility request", "Ramp quote", "Wheelchair warranty", "Hearing aid receipt",
    "Doctor's letter", "Disability form", "Job description", "Offer letter", "Performance review", "Training slides",
    "Onboarding guide", "Safety plan", "Board minutes", "Annual report", "Donor list", "Event budget",
    "Menu", "Shopping budget", "Savings plan", "Retirement plan", "Fundraiser plan", "Club roster", "Game schedule",
    "Recital program", "Science fair poster", "Book report", "Field trip form", "Permission slip", "Lunch menu",
    "Chore chart", "Workout log", "Sleep log", "Blood pressure log", "Diet plan", "Meal plan", "Grocery list",
    "Contact sheet", "Phone numbers", "Passwords hint", "Network diagram", "Product roadmap", "Press release",
    "Marketing plan", "Logo ideas", "Brand guide", "Website copy", "Customer survey", "Survey results",
    "Market research", "Pitch deck", "Investor update", "Quarterly goals", "Team photo", "Holiday photo",
    "Beach trip", "Graduation photo", "Kitchen remodel", "Paint colors", "Furniture quote", "Roof estimate",
    "Plumber invoice", "HOA rules", "Parking permit", "Library card", "Passport scan", "Visa application",
    "Driver's license", "Jury summons", "Court date", "Settlement offer", "Will draft", "Estate inventory",
]
DOC_KIND_EXT = {"pdf": "pdf", "docx": "docx", "xlsx": "xlsx", "pptx": "pptx", "txt": "txt", "jpg": "jpg", "png": "png"}

TITLE_ADJ = ["Midnight", "Golden", "Paper", "Silver", "Quiet", "Electric", "Hollow", "Velvet", "Broken", "Northern",
             "Summer", "Winter", "Burning", "Lonely", "Crystal", "Wild", "Distant", "Little", "Endless", "Neon", "Gentle",
             "Rusty", "Blue", "Scarlet", "Sunday", "Hidden", "Faded", "Bright", "Secret", "Last", "Open", "Restless",
             "Tender", "Copper", "Amber", "Falling", "Rising", "Painted", "Frozen", "Sweet", "Stormy", "Patient", "Lucky",
             "Heavy", "Easy", "Slow", "Long", "Empty", "Morning", "Evening", "Southern", "Western", "Crooked", "Honest"]
TITLE_NOUN = ["Harbor", "Lanterns", "Highway", "River", "Garden", "Engine", "Letters", "Mountain", "Kingdom", "Window",
              "Shadows", "Thunder", "Horizon", "Echoes", "Satellite", "Orchard", "Compass", "Lighthouse", "Parade",
              "Carousel", "Avenue", "Station", "Valley", "Fireflies", "Mirrors", "Waves", "Signals", "Postcards",
              "Island", "Canyon", "Rooftops", "Wildflowers", "Daydream", "Heartbeat", "Skyline", "Tides", "Footsteps",
              "Bridges", "Embers", "Meadow", "Rain", "Stars", "Feathers", "Hearts", "Roads", "Clocks", "Dreams",
              "Seasons", "Voices", "Ghosts", "Diamonds", "Oceans", "Cities", "Forests"]
BAND_NOUN = ["Foxes", "Owls", "Pilots", "Wolves", "Sparrows", "Lions", "Rivers", "Machines", "Strangers", "Kings",
             "Saints", "Brothers", "Sisters", "Travelers", "Dreamers", "Monarchs", "Rebels", "Ravens", "Hearts", "Echoes"]
PODCAST_WORDS = ["Daily", "Weekly", "Hidden", "Big", "Small", "Curious", "Honest", "Slow", "Deep", "Modern",
                 "Everyday", "Happy", "Brave", "Busy", "Smart", "Calm", "Open", "True", "Wild", "Simple"]
PODCAST_NOUNS = ["History", "Kitchen", "Science", "Money", "Garden", "Minds", "Stories", "Questions", "Mysteries",
                 "Health", "Parenting", "Travel", "Sports Talk", "Book Club", "Tech", "Music", "Comedy Hour", "Crime",
                 "Nature", "Movies", "Faith", "Careers", "Classics", "Politics", "Wellness"]
CHANNELS = ["Hallmark Channel", "Comedy Central", "History Channel", "Food Network", "Discovery", "ESPN", "CNN", "Fox News",
            "MSNBC", "Cartoon Network", "Nickelodeon", "Disney Channel", "HGTV", "TLC", "Animal Planet", "PBS", "NBC",
            "CBS", "ABC", "Weather Channel", "Bravo", "AMC", "TNT", "USA Network", "Travel Channel", "Golf Channel",
            "National Geographic", "Syfy", "Lifetime", "BET", "MTV", "CNBC", "Bloomberg", "QVC", "C-SPAN"]

BUSINESS_TYPES = ["Dental", "Pharmacy", "Bakery", "Hardware", "Diner", "Pizza", "Coffee", "Books", "Florist", "Clinic",
                  "Physical Therapy", "Hair Studio", "Auto Repair", "Market", "Grill", "Deli", "Fitness", "Vet Clinic",
                  "Library", "Barbershop", "Tailor", "Thai Kitchen", "Taqueria", "Steakhouse", "Bistro", "Optometry",
                  "Laundromat", "Music Store", "Garden Center", "Pet Supply", "Urgent Care", "Credit Union"]
PLACE_KINDS = ["Station", "Park", "Mall", "Stadium", "Arena", "Museum", "Zoo", "Airport", "Beach", "Lake",
               "Community College", "High School", "Hospital", "Medical Center", "Courthouse", "City Hall",
               "Botanical Garden", "Aquarium", "Convention Center", "Public Library"]
STREET_SUFFIX = ["Street", "Avenue", "Road", "Lane", "Drive", "Court", "Way", "Boulevard", "Place", "Terrace"]

# generic drug names with look-alike / sound-alike pairs (ISMP-style confusions) used as confounds
DRUGS = [
    "Hydroxyzine", "Hydralazine", "Clonidine", "Klonopin", "Clonazepam", "Lorazepam", "Alprazolam", "Metformin",
    "Metoprolol", "Metolazone", "Lamotrigine", "Lamivudine", "Levetiracetam", "Levothyroxine", "Losartan", "Lisinopril",
    "Atenolol", "Amlodipine", "Amiodarone", "Atorvastatin", "Simvastatin", "Pravastatin", "Rosuvastatin", "Glipizide",
    "Glyburide", "Glimepiride", "Prednisone", "Prednisolone", "Primidone", "Tramadol", "Trazodone", "Topiramate",
    "Tizanidine", "Tiagabine", "Sertraline", "Cetirizine", "Citalopram", "Escitalopram", "Fluoxetine", "Paroxetine",
    "Duloxetine", "Bupropion", "Buspirone", "Gabapentin", "Pregabalin", "Baclofen", "Carbamazepine", "Oxcarbazepine",
    "Risperidone", "Ropinirole", "Quetiapine", "Olanzapine", "Aripiprazole", "Donepezil", "Memantine", "Carbidopa",
    "Levodopa", "Rasagiline", "Selegiline", "Pramipexole", "Riluzole", "Dantrolene", "Omeprazole", "Esomeprazole",
    "Pantoprazole", "Famotidine", "Furosemide", "Torsemide", "Spironolactone", "Warfarin", "Apixaban", "Rivaroxaban",
    "Allopurinol", "Colchicine", "Montelukast", "Albuterol", "Fluticasone", "Loratadine", "Fexofenadine", "Diphenhydramine",
    "Melatonin", "Fish oil", "Vitamin D", "Magnesium", "Potassium", "Iron", "Calcium", "Folic acid", "Biotin",
    "Methotrexate", "Methocarbamol", "Cyclobenzaprine", "Oxybutynin", "Tamsulosin", "Finasteride", "Sildenafil",
    "Tadalafil", "Insulin glargine", "Insulin lispro", "Propranolol", "Nadolol", "Labetalol", "Carvedilol", "Digoxin",
    "Diltiazem", "Verapamil", "Nifedipine", "Doxycycline", "Amoxicillin", "Azithromycin", "Cephalexin", "Ciprofloxacin",
    "Valacyclovir", "Acyclovir", "Zolpidem", "Eszopiclone", "Modafinil", "Methylphenidate", "Guanfacine", "Guaifenesin",
    "Atomoxetine", "Lithium", "Divalproex", "Valproic acid", "Phenytoin", "Mirtazapine", "Nortriptyline", "Amitriptyline",
    "Ondansetron", "Meclizine", "Docusate", "Senna", "Polyethylene glycol", "Lactulose", "Estradiol", "Progesterone",
]


def similar(a: str, b: str) -> float:
    """Name similarity for confounds: max of character ratio and phonetic-key agreement."""
    import difflib
    ka, kb = phonetic(a), phonetic(b)
    r = difflib.SequenceMatcher(None, nkey(a), nkey(b)).ratio()
    return max(r, 0.9 if ka == kb and a != b else 0.0)


def phonetic(s: str) -> str:
    """A small Soundex-like key over the whole string (letters only)."""
    s = re.sub(r"[^a-z]", "", s.lower())
    if not s:
        return ""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"), "l": "4",
             **dict.fromkeys("mn", "5"), "r": "6"}
    out, prev = s[0], codes.get(s[0], "")
    for ch in s[1:]:
        c = codes.get(ch, "")
        if c and c != prev:
            out += c
        prev = c if ch not in "hw" else prev
    return (out + "000")[:4]


@lru_cache(maxsize=1)
def drug_clusters() -> dict:
    """drug -> cluster key: look-alike / sound-alike drugs share a small cluster (greedy complete linkage: similar() >=
    0.6 to every member, at most 4 members), and a cluster is assigned to one split as a whole, so a drug's closest
    confounds are available in its own split."""
    clusters: list[list[str]] = []
    for d in DRUGS:
        best = None
        for c in clusters:
            if len(c) < 4 and all(similar(d, m) >= 0.6 for m in c):
                score = min(similar(d, m) for m in c)
                if best is None or score > best[0]:
                    best = (score, c)
        if best:
            best[1].append(d)
        else:
            clusters.append([d])
    return {d: c[0] for c in clusters for d in c}


def drug_pool(split: str | None) -> list:
    cl = drug_clusters()
    return [d for d in DRUGS if not blocked("drug", d) and (split is None or split_of("drug", cl[d]) == split)]


# file topics -> plausible file kinds (names must match their type: no "Loan application.jpg")
_SHEET = re.compile(r"budget|inventory|timesheet|expense|mileage|forecast|log\b|roster|donor list|seating chart|"
                    r"savings plan|statement|survey results|game schedule|phone numbers|contact sheet|grocery list|"
                    r"shopping budget|meal plan|chore chart|guest list|market research", re.I)
_SLIDES = re.compile(r"slides|pitch deck|training|onboarding|roadmap|quarterly goals|investor update|marketing plan|"
                     r"annual report|brand guide|lesson plan|science fair", re.I)
_PHOTO = re.compile(r"photo|beach trip|kitchen remodel|paint colors|logo ideas|floor plan|family tree", re.I)
_SCAN = re.compile(r"scan|card|license|passport|w-2|receipt|warranty|title|boarding pass|summons|permit|statement|"
                   r"form|slip|record|results|bill|invoice|report\b|application|offer letter|claim", re.I)


def topic_kinds(topic: str) -> list[str]:
    if _PHOTO.search(topic):
        return ["jpg", "png"]
    if _SLIDES.search(topic):
        return ["pptx", "pdf"]
    if _SHEET.search(topic):
        return ["xlsx", "pdf"]
    if _SCAN.search(topic):
        return ["pdf", "docx"]
    return ["docx", "pdf", "txt"]


KIND_WORD = {"pdf": "PDF", "docx": "document", "xlsx": "spreadsheet", "pptx": "slides", "txt": "notes file",
             "jpg": "photo", "png": "picture", "pages": "document", "numbers": "spreadsheet", "key": "slides"}

EMAIL_BODIES = ["Here is the {t} you asked for", "Can you look over the {t} before Friday", "Quick question about the {t}",
                "I just updated the {t}", "Please send me the latest {t}", "Thanks for sending the {t}",
                "The {t} is ready for you to review", "Do you have a copy of the {t}", "I'll bring the {t} tomorrow",
                "Let's go over the {t} next week"]
REPLY_BODIES = ["Thanks, I'll take a look today", "Got it, thank you", "Sounds good to me", "I'll get back to you tomorrow",
                "Thanks, see you then", "Can we talk about this on Monday", "Received, thanks for the quick reply"]
DOC_TEXTS = ["Notes for the {t}", "First draft of the {t}", "Ideas for the {t}", "To do for the {t}",
             "Questions about the {t}", "Summary of the {t}", "Changes to the {t}"]
