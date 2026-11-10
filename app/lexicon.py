"""
Classification lexicon — shared by the rule layer (classify.py) and the
training-data generator (train/seed_data.py).

Two facts about the LHDN Classification Code list shape everything here:

1. It is NOT a product taxonomy.  It is a list of tax-relevant *purposes*
   (tax reliefs and special e-Invoice scenarios).  The overwhelming majority
   of what an SME buys or sells — food, groceries, stationery, fuel, rent,
   professional services, software, marketing — is "022 Others".  A
   classifier that tries to spread items evenly across 45 codes is wrong by
   construction; the real task is: "is this one of the ~30 special
   categories, and if not, 022".

2. Twelve codes are decided by the DOCUMENT SCENARIO, never by the item
   text: 004 (consolidated), 008/009 (e-commerce platform), 011/012
   (consignment), 023 (petroleum operations), 032 (foreign income),
   033-037 and 045 (self-billed).  They are excluded from the text
   classifier and set from document context / the invoice-type the user
   picks in the UI.
"""
from __future__ import annotations

import re

SCENARIO_CODES = {"004", "008", "009", "011", "012", "023", "032", "033", "034", "035", "036", "037", "045"}

# Receipt-style abbreviations → full words (applied before rules and model).
ABBREVIATIONS = {
    "svc": "service", "svcs": "services", "srv": "service", "chg": "charge", "chrg": "charge", "chgs": "charges",
    "subs": "subscription", "subsc": "subscription", "mth": "month", "mthly": "monthly",
    "mnth": "month", "yr": "year", "yrly": "yearly", "rntl": "rental", "rent": "rental", "maint": "maintenance",
    "mtce": "maintenance", "rpr": "repair", "insur": "insurance", "med": "medical",
    "mdcl": "medical", "consult": "consultation", "reg": "registration",
    "regn": "registration", "regist": "registration", "fees": "fee", "yuran": "fee", "bayaran": "payment",
    "pkg": "package", "pkt": "packet", "pcs": "pieces", "nb": "notebook", "lptop": "laptop",
    "elec": "electricity", "elect": "electricity",
    "acct": "account", "a/c": "account", "aircond": "air conditioner", "aircon": "air conditioner",
    "a/cond": "air conditioner", "prtg": "printing", "prt": "print", "stnry": "stationery", "trn": "training", "trng": "training", "mbrship": "membership", "membshp": "membership", "dntl": "dental", "vacc": "vaccination", "exam": "examination",
    "scrn": "screening", "labtest": "lab test", "bk": "book", "bks": "books", "nwspr": "newspaper", "spt": "sport", "eqpt": "equipment", "equip": "equipment", "bdmtn": "badminton", "kereta": "car", "kenderaan": "vehicle", "motosikal": "motorcycle", "sewa": "rental",
    "baiki": "repair", "pembaikan": "repair", "penyelenggaraan": "maintenance", "derma": "donation",
    "sumbangan": "donation", "pinjaman": "loan", "faedah": "interest", "bunga": "interest", "cukai": "tax",
    "tuisyen": "tuition", "pengajian": "education", "sekolah": "school", "tadika": "kindergarten",
    "taska": "childcare", "pusat jagaan": "care centre", "jagaan": "care", "klinik": "clinic", "ubat": "medicine",
    "rawatan": "treatment", "pergigian": "dental", "gigi": "dental", "pemeriksaan": "examination",
    "kesihatan": "health", "insurans": "insurance", "langganan": "subscription", "internet": "internet",
    "buku": "book", "majalah": "magazine", "akhbar": "newspaper", "surat khabar": "newspaper",
    "baucar": "voucher", "baucer": "voucher", "kad hadiah": "gift card", "mata ganjaran": "loyalty points",
    "pengecasan": "charging", "penyelidikan": "research", "pembangunan": "development", "tanah": "land",
    "bangunan": "building", "kursus": "course", "latihan": "training", "peperiksaan": "examination",
    "pendaftaran": "registration", "kelab": "club", "gelanggang": "court", "sukan": "sports",
    "peralatan": "equipment", "kerusi roda": "wheelchair", "orang kurang upaya": "disabled", "oku": "disabled",
    "penyusuan": "breastfeeding", "pam susu": "breast pump", "kesuburan": "fertility",
    "rumah": "house", "kediaman": "residential", "pejabat": "office", "kedai": "shop", "simen": "cement", "pasir": "sand", "besi": "steel", "bata": "brick", "jubin": "tile", "paip": "pipe", "bumbung": "roofing", "konkrit": "concrete",
}

# Text-decidable codes: ordered, first match wins.  Each rule: (regex, code, confidence)
# Regexes are applied to the normalised (lowercase, abbreviation-expanded) description.
RULES: list[tuple[str, str, float]] = [
    # ── 001 Breastfeeding equipment ───────────────────────────────────────
    (r"\b(breast ?pump|breastfeeding|breast milk (storage|bag)|milk storage bag|nursing (bra|cover|pad)|"
     r"nipple (shield|cream)|bottle (steril|warmer)|steriliser|sterilizer|lactation)\b", "001", 92),
    # ── 041 Dental ────────────────────────────────────────────────────────
    (r"\b(dental|dentist|scaling|polishing|tooth|teeth|braces|orthodont|root canal|filling|denture|"
     r"crown|veneer|wisdom tooth|extraction)\b", "041", 92),
    # ── 042 Fertility ─────────────────────────────────────────────────────
    (r"\b(ivf|iui|fertility|in vitro|embryo|egg freezing|sperm|infertility|ovulation induction)\b", "042", 92),
    # ── 019 Learning disabilities ─────────────────────────────────────────
    (r"\b(learning disabilit|dyslexia|autism|adhd|speech therapy|occupational therapy|early intervention|"
     r"developmental (assessment|screening)|special needs (assessment|therapy))\b", "019", 90),
    # ── 021 Serious disease treatment ─────────────────────────────────────
    (r"\b(chemotherapy|chemo|radiotherapy|dialysis|cancer treatment|oncology|bypass surgery|angioplasty|"
     r"stroke rehab|organ transplant|leukemia|leukaemia|tumou?r removal|heart surgery)\b", "021", 88),
    # ── 043 Nursing / care centres ────────────────────────────────────────
    (r"\b(home care nursing|home nursing|nursing home|nursing care|residential care|elderly care|"
     r"old folks home|day ?care centre|daycare centre|care centre|care center|caregiver|palliative)\b", "043", 90),
    # ── 039 Disabled support equipment ────────────────────────────────────
    (r"\b(wheelchair|hearing aid|prosthe|walking (frame|stick|aid)|crutch|braille|mobility scooter|"
     r"commode chair|disabled|oku)\b", "039", 90),
    # ── 020 Medical examination / vaccination ─────────────────────────────
    (r"\b(vaccin|vaksin|immuni[sz]ation|jab\b|booster dose|health screening|medical (check|examination|exam|screening|report)|"
     r"full blood|blood test|lab test|x-?ray|ultrasound|mammogram|pap smear|ecg|body check|"
     r"executive screening|covid test|pcr test|(doctor|gp|clinic|medical|specialist) consultation|"
     r"consultation (fee )?(clinic|doctor|medical|specialist)|medical (fee|treatment|expense))\b", "020", 85),
    # ── 002 Child care / kindergarten fees ────────────────────────────────
    (r"\b(kindergarten|kindy|tadika|taska|nursery fee|childcare|child care|preschool|pre-school|daycare fee|"
     r"playschool|montessori)\b", "002", 92),
    # ── 010 Education fees ────────────────────────────────────────────────
    (r"\b(tuition|tuisyen|school fee|semester fee|tertiary|university|universiti|college fee|kolej|"
     r"course fee|exam fee|examination fee|registration fee (course|semester|exam)|diploma|degree|"
     r"masters|phd|certification course|training course|enrichment class|music class|piano class|"
     r"language class|bootcamp|e-?learning|online course|workshop fee|seminar fee|education fee|"
     r"yuran)\b", "010", 88),
    # ── 013 Gym membership ────────────────────────────────────────────────
    (r"\b(gym|fitness (centre|center|membership|club|first)|celebrity fitness|anytime fitness|"
     r"health club membership)\b", "013", 92),
    # ── 038 Sports ────────────────────────────────────────────────────────
    (r"\b(badminton|futsal|football|soccer|basketball|tennis|squash|swimming pool|pool entry|"
     r"court (rental|booking|hire)|sports? (equipment|facility|hall|complex|centre|center|club)|"
     r"shuttlecock|racket|racquet|marathon|fun run|tournament|competition (fee|entry|registration)|"
     r"golf|bowling|archery|jersey|treadmill|dumbbell|yoga mat|cycling|bicycle|"
     r"swimming (lesson|class)|coaching fee|sports training)\b", "038", 88),
    # ── 015 Life insurance / takaful ──────────────────────────────────────
    (r"\b(takaful|life (insurance|policy|plan)|whole life|term life|endowment|investment[- ]linked|"
     r"premium (life|takaful)|prudential|great eastern|aia|allianz life|etiqa life|zurich life|"
     r"insurance premium|policy premium|premium (paid|payment|due|renewal))\b", "015", 85),
    # ── 014 Education / medical insurance ─────────────────────────────────
    (r"\b(medical (insurance|card|plan|takaful)|education (insurance|plan|policy)|hospitali[sz]ation plan|"
     r"health insurance|critical illness)\b", "014", 90),
    # ── 016 Interest / financing ──────────────────────────────────────────
    (r"\b(interest (charge|expense|payment|on loan)|loan interest|hire purchase interest|financ(e|ing) (charge|cost|fee)|"
     r"late (payment )?interest|overdraft interest|profit rate|bank charges?|processing fee (loan)|faedah)\b", "016", 88),
    # ── 018 Land and building ─────────────────────────────────────────────
    (r"\b(purchase of (land|property|building|shop ?lot|office unit|condominium|apartment|house)|"
     r"land (purchase|acquisition)|building (purchase|acquisition)|freehold|leasehold|"
     r"property (purchase|sale)|shoplot|shop lot|industrial lot|sale and purchase)\b", "018", 88),
    # ── 024 Private retirement scheme ─────────────────────────────────────
    (r"\b(private retirement scheme|prs contribution|deferred annuity|annuity)\b", "024", 92),
    # ── 040 Voluntary provident fund ──────────────────────────────────────
    (r"\b(epf (voluntary|self)|kwsp (voluntary|self)|voluntary (contribution|epf|kwsp)|i-?saraan|i-?suri|"
     r"provident fund)\b", "040", 92),
    # ── 029 EV charging ───────────────────────────────────────────────────
    (r"\b(ev charg|electric vehicle charg|charging station|charging point|wallbox|chargev|jomcharge|gentari charg|"
     r"dc fast charg|ac charg(er|ing) (ev|installation))\b", "029", 92),
    # ── 028 Rental of motor vehicle ───────────────────────────────────────
    (r"\b((car|van|vehicle|motorcycle|lorry|truck|bus|bike|myvi|vios|hilux) (rental|rent|hire|lease)|"
     r"rental (car|van|vehicle|motorcycle|lorry|truck)|sewa (kereta|van|lori|motosikal)|"
     r"car rent|hertz|avis|socar|gocar|trevo|daily rental|monthly rental (car|van|vehicle))\b", "028", 92),
    # ── 025 Motor vehicle (purchase) ──────────────────────────────────────
    (r"\b((perodua|proton|toyota|honda|nissan|mazda|bmw|mercedes|hyundai|kia|yamaha|suzuki|kawasaki|tesla|byd)"
     r" [a-z0-9\- ]{0,20}(unit|purchase|booking|deposit|sedan|hatchback|suv|mpv|motorcycle|motor)|"
     r"motor ?vehicle|vehicle purchase|car purchase|new car|used car|second hand car|motorcycle purchase|"
     r"motosikal|kereta baru|lorry purchase|van purchase)\b", "025", 88),
    # ── 030 Repair & maintenance ──────────────────────────────────────────
    (r"\b(repair|repairing|servicing|maintenance|overhaul|tune[- ]?up|baiki|pembaikan|penyelenggaraan|"
     r"engine oil (change|service)|oil change|brake pad (replace|service)|tyre (replace|change|service)|"
     r"aircon(d)? (service|cleaning|chemical wash)|air conditioner (service|cleaning)|plumbing|wiring (repair|work)|"
     r"leak(ing)? (repair|fix)|spare part|workshop labour|labour charge|replacement of|touch ?up paint|"
     r"screen replacement|battery replacement|pest control|annual maintenance contract|amc\b)\b", "030", 88),
    # ── 017 Internet subscription ─────────────────────────────────────────
    (r"\b(internet|broadband|fibre|fiber|unifi|streamyx|wifi (plan|subscription|package)|"
     r"time fibre|maxis fibre|celcom fibre|digi fibre|yes 4g|4g (plan|home)|5g (plan|home)|home ?wifi|"
     r"leased line|dedicated line|mbps|isp)\b", "017", 90),
    # ── 026 Books / publications ──────────────────────────────────────────
    (r"\b(book(s)?\b(?! ?ing)|textbook|e-?book|kindle|novel|journal|magazine|newspaper|the star|nst|"
     r"berita harian|harian metro|sin chew|the edge|publication|encyclopedia|dictionary|workbook|"
     r"reference book|buku|majalah|akhbar|periodical|comic|manga|audiobook|subscription (magazine|newspaper|journal))\b", "026", 88),
    # ── 044 Vouchers / gift cards / loyalty ───────────────────────────────
    (r"\b(voucher|gift card|gift voucher|cash voucher|e-?voucher|loyalty point|reward point|points redemption|"
     r"top ?up card|prepaid card|stored value|baucar|baucer)\b", "044", 90),
    # ── 007 Donation ──────────────────────────────────────────────────────
    (r"\b(donation|donate|derma|sumbangan|charity|charitable|zakat|wakaf|waqf|sadaqah|infaq|tithe|"
     r"contribution to (charity|fund|temple|mosque|church))\b", "007", 92),
    # ── 006 Disbursement / 027 Reimbursement ──────────────────────────────
    (r"\b(disbursement|paid on behalf|on behalf of client|out[- ]of[- ]pocket|stamp duty paid|filing fee paid)\b", "006", 90),
    (r"\b(reimburse|reimbursement|staff claim|expense claim|claim (for|of)|mileage claim|petrol claim)\b", "027", 90),
    # ── 031 R&D ───────────────────────────────────────────────────────────
    (r"\b(research (and|&) development|r ?& ?d|research project|prototype (development|testing)|"
     r"feasibility study|lab research|clinical trial|product development research)\b", "031", 90),
    # ── 005 Construction materials ────────────────────────────────────────
    (r"\b(cement|simen|concrete|ready ?mix|aggregate|sand\b|pasir|steel bar|rebar|bricks?|bata|"
     r"roofing sheet|roof tile|floor tile|wall tile|tiles?\b|jubin|plywood|timber|kayu|"
     r"reinforcement bar|wire mesh|hollow block|sanitary ware|pvc pipe|upvc|scaffold|"
     r"paint (5l|20l|emulsion|exterior|interior)|emulsion paint|"
     r"construction material|building material|bahan binaan|gypsum|plaster ?board|bitumen|asphalt)\b", "005", 85),
    # ── 003 Computer / smartphone / tablet ────────────────────────────────
    (r"\b(laptop|notebook (pc|computer)?|macbook|chromebook|desktop (pc|computer)|pc\b|computer\b|komputer|"
     r"all[- ]in[- ]one|workstation|iphone|smartphone|smart phone|handphone|hand phone|mobile phone|"
     r"android phone|galaxy (s|a|z|note|tab)|redmi|xiaomi \d|oppo (reno|a\d|find)|vivo (v|y)\d|"
     r"realme|pixel \d|huawei (p|mate|nova)|honor \d|ipad|tablet|tab (a|s)\d|surface (pro|go|laptop)|"
     r"thinkpad|ideapad|vivobook|zenbook|rog|legion|inspiron|latitude|pavilion|envy|aspire|nitro|"
     r"mini pc|nuc|imac|mac mini|mac studio)\b", "003", 90),
]

# Product words that look like a rule keyword but are Others.
NEGATIVE_GUARDS: list[tuple[str, str]] = [
    (r"\b(booking|bookkeeping|book ?shelf|bookcase|book ?mark|facebook|notebook (a4|a5|b5|spiral|exercise|ruled)|"
     r"exercise book|note ?book \d+ ?pages|receipt book|cheque book|invoice book|log ?book|record book|"
     r"guest book|cash book)\b", "026"),
    (r"\b(mouse|keyboard|cable|charger|adapter|adaptor|power ?bank|case\b|cover\b|screen protector|"
     r"tempered glass|earphone|headphone|headset|speaker|webcam|monitor|printer|toner|ink|cartridge|"
     r"usb|hdmi|ssd|hdd|ram\b|pendrive|thumb ?drive|memory card|sd card|router|modem|stand\b|sleeve|bag)\b", "003"),
    (r"\b(repair kit|maintenance kit|service kit|servicing kit)\b", "030"),
    (r"\b(interest free|0% interest|no interest)\b", "016"),
    (r"\b(gym (bag|shorts|towel|glove|wear|shirt|bottle))\b", "013"),
    (r"\b(sports? (drink|shoe|shoes|wear|attire|bag|bra|socks|watch|cap|towel|bottle))\b", "038"),
    (r"\b(premium (quality|grade|beef|rice|coffee|tea|milk|chicken|paper|leather|wash|car wash|membership|version|plan|package))\b", "015"),
    (r"\b(sand ?paper|sand ?wich|sandwich|sandal|sand play|sandbox)\b", "005"),
    (r"\b(tile cleaner|tile adhesive remover|brick oven|cement mixer rental)\b", "005"),
    (r"\b(land(ing)? (page|fee|charge)|landscap|landline|landlord)\b", "018"),
    (r"\b(pc (world|mart)|computer (bag|desk|table|chair|cleaning|repair|servicing))\b", "003"),
    (r"\b(dental (floss|kit|pick)|toothpaste|toothbrush|mouthwash|tooth ?paste|tooth ?brush)\b", "041"),
    (r"\b(baby formula|milk powder|infant formula|feeding bottle|baby bottle|teat\b)\b", "001"),
    (r"\b(charging cable|charging (dock|pad|stand|case)|phone charg|wireless charg|fast charg(er|ing) (cable|adapter))\b", "029"),
    (r"\b(driving (lesson|class)|road ?tax|car ?park|parking)\b", "030"),
]

# Supplier-name priors: (regex on supplier name, {code: multiplier})
SUPPLIER_PRIORS: list[tuple[str, dict[str, float]]] = [
    (r"\b(dental|dentist|pergigian|orthodontic)\b", {"041": 4.0}),
    (r"\b(klinik|clinic|poliklinik|medical (centre|center|hall)|hospital|pusat perubatan|specialist centre|health screening)\b",
     {"020": 3.0, "021": 1.5, "041": 1.2}),
    (r"\b(fertility|ivf|reproductive)\b", {"042": 4.0}),
    (r"\b(gym|fitness|celebrity fitness|anytime fitness)\b", {"013": 4.0, "038": 1.5}),
    (r"\b(insurance|insurans|takaful|assurance|prudential|great eastern|aia\b|allianz|etiqa|zurich|tokio marine)\b",
     {"015": 3.0, "014": 2.5}),
    (r"\b(tadika|taska|kindergarten|kindy|nursery|childcare|child care|preschool|montessori|playschool)\b", {"002": 4.0}),
    (r"\b(tuition|tuisyen|school|sekolah|college|kolej|university|universiti|academy|akademi|institute|institut|"
     r"learning centre|education|pendidikan|training centre)\b", {"010": 3.0, "002": 1.2}),
    (r"\b(book ?store|books|popular|mph|kinokuniya|times bookstore|borders|publisher|publishing|press)\b", {"026": 3.0}),
    (r"\b(unifi|tm\b|telekom|maxis|celcom|digi|time dotcom|yes\b|u mobile|astro)\b", {"017": 2.5}),
    (r"\b(car rental|kereta sewa|rent a car|hertz|avis|socar|gocar|trevo|vehicle rental)\b", {"028": 4.0}),
    (r"\b(workshop|bengkel|auto (service|care|repair)|tyre|tayar|motor service|car service|service centre|aircon service)\b",
     {"030": 3.0}),
    (r"\b(perodua|proton|toyota|honda|nissan|mazda|bmw|mercedes|hyundai|kia|yamaha|suzuki|tesla|byd|motors?\b|"
     r"auto sdn bhd|automobile)\b", {"025": 2.0, "030": 1.8}),
    (r"\b(sports? (centre|center|complex|arena|hall|club)|badminton|futsal|stadium|swimming|golf club|"
     r"sports?\b|sukan)\b", {"038": 3.0}),
    (r"\b(nursing|care (centre|center|home)|elderly|old folks|senior living)\b", {"043": 3.0}),
    (r"\b(hardware|building material|bahan binaan|construction|cement|concrete|steel|timber)\b", {"005": 2.5, "030": 1.3}),
    (r"\b(charity|foundation|yayasan|persatuan|association|masjid|mosque|temple|church|society|ngo|welfare|kebajikan)\b",
     {"007": 3.0}),
    (r"\b(ev\b|charg(e|ing)|chargev|gentari|jomcharge)\b", {"029": 3.0}),
    (r"\b(computer|it\b|tech|technology|digital|electronics?|senheng|harvey norman|apple|samsung|machines|switch|"
     r"courts|all it hypermarket)\b", {"003": 2.0}),
    (r"\b(pharmacy|farmasi|guardian|watsons|caring|big pharmacy|alpro)\b", {"022": 1.2, "020": 1.3}),
    (r"\b(property|properties|realty|developer|land|hartanah)\b", {"018": 3.0}),
    (r"\b(bank|finance|financing|leasing|credit)\b", {"016": 2.5}),
]

_ABBR_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(k) for k in ABBREVIATIONS), key=len, reverse=True)) + r")\b")
_SIZE_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(ml|l|g|kg|mg|cm|mm|m|inch|in|\"|pcs|pc|pkt|pk|x|nos|ea|units?)\b", re.I)
_CODE_RE = re.compile(r"\b[a-z]{0,3}\d{4,}\b|#\d+|\b\d{1,3}x\b", re.I)


def normalise(text: str) -> str:
    """Lowercase, strip sizes/codes, expand receipt abbreviations."""
    t = text.lower()
    t = t.replace("&", " and ").replace("/", " / ")
    t = _SIZE_RE.sub(" ", t)
    t = _CODE_RE.sub(" ", t)
    t = re.sub(r"[^a-z0-9%'.\-/ ]", " ", t)
    t = re.sub(r"(?<=[a-z])\.(?=\s|$)", " ", t)
    t = _ABBR_RE.sub(lambda m: ABBREVIATIONS[m.group(1)], t)
    return re.sub(r"\s+", " ", t).strip()


def rule_match(norm_text: str) -> tuple[str, float, str] | None:
    """Return (code, confidence, matched_pattern) for the first rule that fires and is not guarded."""
    for pat, code, conf in RULES:
        if re.search(pat, norm_text):
            if any(code == gcode and re.search(gpat, norm_text) for gpat, gcode in NEGATIVE_GUARDS):
                continue
            return code, conf, pat
    return None


# Rules that only fire when the SUPPLIER is of a given kind: a bare
# "Consultation" is a professional fee (022) at a law firm but a medical
# examination (020) at a clinic.  (supplier-prior code, text regex, code, conf)
CONTEXT_RULES: list[tuple[str, str, str, float]] = [
    ("020", r"\b(consultation|consult|treatment|procedure|injection|medicine|medication|drug|ubat|check ?up|follow ?up|"
            r"dressing|screening|test)\b", "020", 80),
    ("041", r"\b(consultation|treatment|cleaning|check ?up|procedure|x-?ray|filling|whitening)\b", "041", 85),
    ("013", r"\b(membership|monthly|annual|joining fee|admin fee|access|pass)\b", "013", 85),
    ("010", r"\b(fee|monthly|term|semester|registration|deposit|class|lesson|exam|material|level|grade|form \d)\b", "010", 80),
    ("002", r"\b(fee|monthly|registration|deposit|meal|enrol|enrollment|term)\b", "002", 82),
    ("038", r"\b(court|hour|hr|session|entry|rental|booking|pass|lane|field|pitch|membership|coaching|class)\b", "038", 82),
    ("028", r"\b(rental|rent|day|daily|week|month|deposit|excess|mileage|hire)\b", "028", 85),
    ("017", r"\b(plan|subscription|monthly|package|mbps|fibre|fiber|broadband|home)\b", "017", 80),
    ("015", r"\b(premium|policy|plan|contribution|renewal|cover)\b", "015", 82),
    ("043", r"\b(fee|monthly|daily|care|nursing|room|board|package)\b", "043", 82),
    ("007", r"\b(donation|contribution|fund|sponsor|zakat|infaq|sumbangan|derma)\b", "007", 88),
    ("029", r"\b(charg|kwh|session|energy)\b", "029", 85),
    ("018", r"\b(deposit|purchase|booking fee|unit|lot|progress payment|instalment|installment)\b", "018", 75),
    ("016", r"\b(interest|profit|finance charge|late charge|instalment charge)\b", "016", 85),
    ("030", r"\b(labour|labor|service|servicing|part|parts|replace|oil|filter|brake|tyre|battery|inspection)\b", "030", 82),
]


def context_rule_match(norm_text: str, prior: dict[str, float]) -> tuple[str, float, str] | None:
    for prior_code, pat, code, conf in CONTEXT_RULES:
        if prior.get(prior_code, 1.0) > 1.0 and re.search(pat, norm_text):
            return code, conf, pat
    return None


def guarded_codes(norm_text: str) -> set[str]:
    """Codes whose negative guard fires on this text (e.g. 003 for 'iphone case')."""
    return {gcode for gpat, gcode in NEGATIVE_GUARDS if re.search(gpat, norm_text)}


def supplier_prior(supplier_name: str | None) -> dict[str, float]:
    if not supplier_name:
        return {}
    s = supplier_name.lower()
    prior: dict[str, float] = {}
    for pat, boosts in SUPPLIER_PRIORS:
        if re.search(pat, s):
            for code, mult in boosts.items():
                prior[code] = max(prior.get(code, 1.0), mult)
    return prior
