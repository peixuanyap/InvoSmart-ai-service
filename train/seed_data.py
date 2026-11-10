"""
Generate the seed training set for the LHDN classification-code model.

    python -m train.seed_data            # writes train/data/classification_train.csv

Design (see app/lexicon.py for the reasoning):
  * Only TEXT-DECIDABLE codes are trained.  Scenario codes (004, 008, 009,
    011, 012, 023, 032, 033-037, 045) are set from document context.
  * "022 Others" is deliberately the largest class and spans every domain a
    Malaysian SME receipt actually contains — food, groceries, pharmacy,
    hardware, stationery, utilities, fuel, professional services, software,
    marketing, transport, hotel, salon, laundry, pets, toys …  The model must
    learn that "special category" is the exception.
  * Augmentation mimics how POS systems print (UPPERCASE, truncation,
    abbreviation, size/qty suffixes) and how OCR breaks text (character
    substitutions, dropped spaces).  Every variant keeps the base phrase in
    a `group` column so cross-validation never leaks a phrase across folds.

Real receipt lines you label yourself (train/data/real_lines.csv, same
columns) are merged in by train_classifier.py and weighted higher.
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

random.seed(7)
OUT = Path("train/data/classification_train.csv")

# ── Phrase bank ──────────────────────────────────────────────────────────────
E: dict[str, list[str]] = {}

E["001"] = [
    "Medela Swing breast pump", "Spectra S1 electric breast pump", "manual breast pump", "double electric breast pump",
    "breast milk storage bags 30pcs", "nursing bra", "nursing cover", "breast pad disposable 60pcs",
    "nipple cream lanolin", "milk storage bottle set", "bottle steriliser UV", "breast pump accessories kit",
    "pam susu elektrik", "beg simpanan susu ibu", "nipple shield size M", "breast pump flange 24mm",
    "wearable breast pump", "lactation massager", "breastfeeding pillow", "hands free pumping bra",
]
E["002"] = [
    "Tadika monthly fee", "Kindergarten fee September", "Yuran tadika bulan Ogos", "Taska registration fee",
    "Childcare centre monthly fee", "Preschool term fee", "Nursery monthly fee", "Daycare fee for August",
    "Little Caliphs monthly fee", "Q-dees kindergarten fee", "Smart Reader Kids fee", "Montessori preschool tuition",
    "Playschool fee", "Kindy annual registration", "Taska Nur Iman yuran bulanan", "Child care deposit",
    "Kindergarten meal and fee", "Pusat jagaan kanak-kanak yuran", "Kindergarten enrolment fee",
    "Childcare after school care fee",
]
E["003"] = [
    "Dell Latitude 5440 laptop", "iPhone 15 128GB", "Samsung Galaxy Tab A9", "HP Pavilion 15 notebook",
    "Lenovo ThinkPad E14 Gen 5", "iPad Air 11 inch", "komputer riba Acer Aspire 5", "desktop PC set with monitor",
    "MacBook Air M3 13", "Asus Vivobook 15 OLED", "Xiaomi Redmi Note 13", "Samsung Galaxy S24", "Oppo Reno 11 5G",
    "Vivo Y27", "Realme 12", "Huawei MatePad 11", "Acer Nitro 5 gaming laptop", "Asus ROG Strix G16",
    "Lenovo IdeaPad Slim 3", "Apple iPad 10th gen", "Google Pixel 8", "Honor X9b", "Samsung Galaxy A55",
    "Custom built desktop PC", "Mini PC Intel NUC", "iMac 24 inch", "Mac mini M2", "Microsoft Surface Pro 9",
    "Chromebook 14", "Tablet Android 10 inch", "Smartphone 5G 256GB", "Handphone Samsung", "Telefon pintar",
    "Notebook computer i5 8GB 512GB", "Workstation Dell Precision", "All-in-one PC HP 24", "Gaming PC RTX 4060",
    "Laptop Asus TUF A15", "Tab S9 FE", "iPhone 14 Pro Max", "Nothing Phone 2a", "Infinix Note 40",
    "Refurbished laptop Dell", "Second hand iPhone 12", "MacBook Pro 14 M3 Pro", "HP Envy x360",
    "LAPTOP LENOVO V15", "NB ASUS X515", "SMARTPHONE SAMSUNG A15", "TABLET LENOVO M10",
]
E["005"] = [
    "Cement OPC 50kg", "Ready mix concrete G25 per m3", "River sand per tonne", "Steel bar Y12 6m", "Rebar Y16",
    "Clay bricks 1000pcs", "Cement bricks", "Sand and aggregate", "Floor tile 60x60 porcelain", "Wall tiles ceramic",
    "Roofing sheet metal deck", "Roof tiles concrete", "Plywood 18mm", "Timber 2x4", "BRC wire mesh A8",
    "Hollow block 6 inch", "Sanitary ware set", "PVC pipe 4 inch", "uPVC pipe fittings", "Scaffolding rental",
    "Emulsion paint 20L", "Gypsum board 12mm", "Plasterboard ceiling", "Bitumen premix", "Simen 50kg",
    "Pasir sungai 1 lori", "Besi Y10", "Bata merah", "Jubin lantai", "Bahan binaan pelbagai",
    "Construction materials supply", "Building materials for site", "Aggregate 3/4 inch", "Crusher run",
    "Cement mortar", "Tile adhesive 20kg", "Steel beam I-section", "Precast concrete slab", "Waterproofing membrane",
]
E["006"] = [
    "Disbursement - stamp duty paid on behalf", "Disbursement of court filing fee", "Disbursement land office fee",
    "Disbursement SSM search fee", "Disbursement paid on behalf of client", "Out of pocket disbursement",
    "Disbursement - courier charges on behalf", "Disbursement travel expenses on behalf", "Disbursement registration fee",
    "Reimbursable disbursement stamp duty", "Disbursement - MyEG road tax renewal", "Disbursement Suruhanjaya fee",
    "Disbursement of government fees", "Disbursement land search", "Disbursement bankruptcy search",
]
E["007"] = [
    "Donation to charity home", "Sumbangan kebajikan", "Derma masjid", "Donation to orphanage", "Zakat perniagaan",
    "Charity contribution", "Donation to flood relief fund", "Wakaf contribution", "Sumbangan ikhlas",
    "Donation Tabung Kebajikan", "Donation to temple building fund", "Church offering", "Infaq", "Sadaqah",
    "Donation to Yayasan", "Contribution to welfare society", "Donation for school fund", "Sponsorship donation",
    "Derma kilat", "Donation to animal shelter",
]
E["010"] = [
    "Tuition fee for Form 5 Mathematics", "Yuran pengajian semester 1", "Professional certification course fee",
    "Online course registration", "University tuition fee", "College semester fee", "SPM tuition monthly",
    "Piano lesson monthly fee", "English class fee", "Mandarin class 4 sessions", "Coding bootcamp fee",
    "ACCA exam fee", "Driving theory course", "Diploma in Business fee", "Degree tuition instalment",
    "Master programme fee", "School fee Term 2", "Yuran sekolah tahunan", "Tuisyen Bahasa Melayu",
    "Enrichment class abacus", "Art class monthly", "Swimming class fee", "Music school fee", "Kumon monthly fee",
    "Exam registration fee IELTS", "Training course fee HRDF", "Seminar registration fee", "Workshop fee Excel",
    "E-learning subscription course", "Udemy course", "Coursera certificate fee", "Language centre fee",
    "International school fee", "Private school term fee", "Tuition centre registration", "Semester fee UM",
    "Yuran kolej", "Yuran universiti", "Kelas tambahan", "Education fee 2026",
]
E["013"] = [
    "Gym membership 12 months", "Fitness centre annual pass", "Celebrity Fitness monthly subscription",
    "Anytime Fitness membership", "Gym monthly fee", "Fitness First membership renewal", "Gym joining fee",
    "Gym membership 3 months", "Gym access pass monthly", "Health club membership", "Yuran gym bulanan",
    "Chi Fitness membership", "Gym admin fee", "Gym membership upgrade", "24 hour gym membership",
]
E["014"] = [
    "Medical card premium", "Medical insurance annual premium", "Education insurance plan", "Hospitalisation plan premium",
    "Health insurance premium", "Medical takaful contribution", "Education takaful plan", "Critical illness plan premium",
    "Family medical plan", "Group medical insurance", "Child education policy premium", "Medical rider premium",
    "Insurans perubatan", "Pelan pendidikan takaful", "AIA medical card premium",
]
E["015"] = [
    "Takaful family plan premium", "Life insurance annual premium", "Prudential policy renewal", "Whole life policy premium",
    "Term life insurance", "Investment-linked policy premium", "Great Eastern life premium", "AIA life plan premium",
    "Etiqa takaful contribution", "Zurich life policy", "Endowment plan premium", "Insurans hayat", "Premium takaful keluarga",
    "Life policy premium monthly", "Allianz life insurance premium", "Takaful contribution", "Insurance premium",
    "Premium policy no 12345", "Hong Leong life premium", "Sun Life takaful contribution",
]
E["016"] = [
    "Interest charge on overdue account", "Loan interest", "Hire purchase interest", "Finance charge",
    "Late payment interest 1.5%", "Overdraft interest", "Bank interest expense", "Financing cost",
    "Interest on term loan", "Profit rate Islamic financing", "Faedah pinjaman", "Instalment interest",
    "Credit card finance charge", "Late charge interest", "Interest and financing expenses",
]
E["017"] = [
    "Unifi 300Mbps monthly subscription", "Broadband internet monthly bill", "Maxis Fibre 100Mbps plan",
    "Internet subscription September", "TIME Fibre 500Mbps", "Streamyx monthly", "Celcom Home Fibre",
    "Yes 4G home wifi", "Digi Fibre subscription", "Unifi Home 100Mbps", "Internet plan monthly", "Fibre broadband",
    "Wifi subscription monthly", "Langganan internet", "Broadband bill August", "Home internet plan",
    "Unifi Business 800Mbps", "Dedicated internet line", "Leased line monthly", "5G home internet plan",
    "Internet service monthly charge", "ISP subscription", "Mobile broadband plan", "Unifi Air",
]
E["018"] = [
    "Purchase of shop lot", "Purchase of land Lot 123", "Property purchase deposit", "Office unit purchase",
    "Land acquisition", "Building purchase", "Freehold land", "Purchase of condominium unit",
    "Sale and purchase of property", "Industrial lot purchase", "Progress payment for property", "Booking fee property",
    "Pembelian tanah", "Pembelian bangunan", "Shoplot purchase instalment",
]
E["019"] = [
    "Learning disability assessment", "Dyslexia assessment", "Autism early intervention programme",
    "Speech therapy session", "Occupational therapy session", "ADHD assessment", "Developmental screening",
    "Special needs therapy", "Early intervention centre fee", "Rehabilitation treatment learning disability",
    "Psychoeducational assessment", "Special education therapy",
]
E["020"] = [
    "Medical examination package", "Influenza vaccination", "Health screening full blood test",
    "Pemeriksaan kesihatan tahunan", "Covid-19 vaccination", "Executive health screening", "Blood test lipid profile",
    "Vaksin influenza", "Medical check up", "Full body check up", "X-ray chest", "Ultrasound scan",
    "Mammogram screening", "Pap smear", "ECG test", "Doctor consultation fee", "GP consultation",
    "Clinic consultation and medication", "Vaccination HPV", "Hepatitis B vaccine", "Pre-employment medical examination",
    "Medical report fee", "Lab test urine", "PCR test", "Dengue test", "Medical examination for driving licence",
    "Vaccination tetanus", "Booster dose", "Health screening basic", "Medical fee",
]
E["021"] = [
    "Chemotherapy session", "Radiotherapy treatment", "Dialysis treatment", "Cancer treatment",
    "Heart bypass surgery", "Angioplasty procedure", "Oncology consultation", "Kidney dialysis session",
    "Stroke rehabilitation", "Organ transplant", "Leukaemia treatment", "Tumour removal surgery",
    "Chemo drug cycle 3", "Haemodialysis", "Serious disease treatment",
]
E["024"] = ["Private retirement scheme contribution", "PRS contribution", "Deferred annuity premium", "Annuity scheme",
            "PRS top up", "Private retirement scheme monthly", "Deferred annuity plan", "Retirement scheme contribution"]
E["025"] = [
    "Perodua Myvi 1.5 AV unit", "Honda City sedan purchase", "Yamaha Y15ZR motorcycle", "Toyota Vios 1.5G",
    "Proton Saga Premium", "Perodua Axia booking", "Motorcycle purchase Honda Wave", "Nissan Almera purchase",
    "Motor vehicle purchase", "New car deposit", "Used car purchase", "Kereta baru Perodua Bezza",
    "Motosikal Yamaha", "Lorry purchase Isuzu", "Van purchase Toyota Hiace", "Proton X50 Flagship",
    "Tesla Model 3", "BYD Atto 3", "Honda Civic purchase", "Mazda CX-5 unit", "Vehicle purchase price",
    "Toyota Hilux 2.4", "Perodua Alza unit", "Motorcycle Honda RS150", "Second hand car Myvi",
]
E["026"] = [
    "The Star newspaper annual subscription", "Programming textbook", "Buku rujukan SPM", "Business magazine subscription",
    "Novel paperback", "Harian Metro subscription", "The Edge weekly subscription", "Kindle e-book",
    "Journal subscription IEEE", "Reference book accounting", "Children story book", "Dictionary Oxford",
    "Comic book", "Textbook Form 4 Physics", "Newspaper daily", "Majalah bulanan", "Akhbar harian",
    "Buku cerita kanak-kanak", "Magazine subscription annual", "Textbook university", "Workbook Year 3",
    "Cookbook", "Audiobook subscription", "Scientific journal", "Sin Chew Daily subscription", "NST subscription",
    "Encyclopedia set", "Novel Harry Potter", "Manga volume 5", "E-book subscription Scribd",
]
E["027"] = [
    "Reimbursement of travel expenses", "Staff claim reimbursement - parking", "Reimbursement for client entertainment",
    "Expense claim reimbursement", "Reimbursement petrol", "Mileage claim", "Reimbursement of hotel accommodation",
    "Reimbursement toll charges", "Staff claim meals", "Reimbursement medical claim", "Reimbursement office supplies",
    "Reimbursement of flight ticket", "Claim for taxi fare", "Reimbursement mobile bill", "Tuntutan perbelanjaan",
]
E["028"] = [
    "Car rental 3 days Toyota Vios", "Sewa van 14 seater harian", "Vehicle rental monthly corporate", "Myvi rental daily",
    "Car rental weekly", "Van rental with driver", "Lorry rental 1 tonne", "Motorcycle rental", "Socar rental 4 hours",
    "GoCar rental", "Hertz car rental", "Avis rental Vios", "Sewa kereta Bezza", "Bus rental 40 seater",
    "Car hire airport", "Vehicle lease monthly", "Rental of motor vehicle", "Truck rental daily",
    "Car rental deposit", "Trevo car rental",
]
E["029"] = [
    "EV charging station installation", "EV charging subscription monthly", "EV charging session 30kWh",
    "ChargEV membership", "Gentari charging", "JomCharge session", "Wallbox home charger installation",
    "DC fast charging 20 minutes", "AC charger 7kW installation", "EV charging fee", "Electric vehicle charging",
    "Charging point rental", "EV charger purchase", "Pengecasan kenderaan elektrik", "EV charging credit top up",
]
E["030"] = [
    "Air conditioner servicing", "Vehicle repair and maintenance", "Penyelenggaraan lif bulanan", "Laptop screen repair",
    "Plumbing repair work", "Car service engine oil change", "Aircond chemical wash", "Brake pad replacement labour",
    "Tyre replacement and alignment", "Roof leak repair", "Office renovation maintenance", "Printer repair",
    "Handphone screen replacement", "Lift maintenance contract", "Pest control service", "Building maintenance monthly",
    "Generator servicing", "Fire extinguisher maintenance", "CCTV repair", "Servis kereta 10000km",
    "Baiki paip bocor", "Pembaikan bumbung", "Annual maintenance contract", "Machine overhaul",
    "Wiring repair", "Water heater repair", "Washing machine repair", "Motorcycle service", "Spare parts and labour",
    "Repair charges", "Maintenance fee", "Servicing fee", "Air cond service 2 units", "Car wash and polish",
    "Windscreen replacement", "Battery replacement car", "Electrical repair", "Door lock repair",
]
E["031"] = [
    "Research and development project phase 1", "R&D prototype testing", "Product development research",
    "Feasibility study", "Lab research services", "Clinical trial research", "R&D consultancy",
    "Prototype development", "Research project grant expense", "Development testing R&D",
]
E["038"] = [
    "Badminton court rental 2 hours", "Sports equipment - shuttlecock", "Marathon registration fee", "Futsal court booking",
    "Yonex badminton racket", "Football boots Nike", "Swimming pool entry", "Tennis court hire", "Gym equipment dumbbell set",
    "Treadmill home", "Basketball Spalding", "Golf club set", "Bowling 2 games", "Archery session",
    "Sports club membership", "Badminton coaching fee", "Football training monthly", "Jersey printing team",
    "Yoga mat", "Bicycle mountain bike", "Running shoes Asics", "Squash court booking", "Sport competition entry fee",
    "Sports training fee", "Pingpong table", "Table tennis bat", "Fun run registration", "Cycling event registration",
    "Sewa gelanggang badminton", "Bola sepak", "Raket badminton", "Shuttlecock Yonex AS30",
]
E["039"] = [
    "Wheelchair foldable", "Hearing aid digital", "Prosthetic leg", "Walking frame", "Crutches pair",
    "Braille display", "Mobility scooter", "Commode chair", "Wheelchair electric", "Hearing aid battery",
    "Supporting equipment for disabled", "Kerusi roda", "Alat bantu pendengaran", "Walking stick quad", "Prosthesis fitting",
]
E["040"] = [
    "EPF voluntary contribution", "KWSP self contribution", "i-Saraan contribution", "Voluntary contribution to provident fund",
    "EPF self contribution top up", "i-Suri contribution", "Caruman sukarela KWSP", "Provident fund voluntary",
]
E["041"] = [
    "Dental scaling and polishing", "Tooth extraction procedure", "Rawatan pergigian tampalan", "Dental filling",
    "Braces monthly adjustment", "Root canal treatment", "Dental check up", "Teeth whitening", "Dental crown",
    "Denture full set", "Wisdom tooth surgery", "Dental x-ray", "Dental consultation", "Orthodontic treatment",
    "Cabut gigi", "Scaling gigi", "Dental implant", "Fluoride treatment", "Dental cleaning", "Veneer",
]
E["042"] = ["Fertility treatment", "IVF cycle", "IUI procedure", "Egg freezing", "Fertility consultation",
            "Embryo transfer", "Fertility medication", "Rawatan kesuburan", "IVF package", "Infertility treatment"]
E["043"] = [
    "Home care nursing monthly", "Nursing home fee", "Elderly care centre monthly", "Residential care fee",
    "Day care centre for elderly", "Caregiver service", "Nursing care package", "Old folks home fee",
    "Palliative home care", "Pusat jagaan warga emas", "Home nursing visit", "Residential care deposit",
]
E["044"] = [
    "Shopping voucher RM50", "Gift card 100", "Loyalty points redemption", "Cash voucher", "E-voucher Shopee",
    "Gift voucher birthday", "Baucar tunai", "Reward points", "Touch n Go reload card", "Prepaid gift card",
    "Voucher RM20", "Gift card Starbucks", "Points redemption", "Baucer hadiah", "Stored value card",
]
E["022"] = [
    # food & beverage
    "Nasi lemak ayam goreng", "Teh tarik", "Kopi O panas", "Mee goreng mamak", "Roti canai telur", "Ayam penyet set",
    "Air limau ais", "Nasi goreng kampung", "Chicken rice", "Char kuey teow", "Laksa", "Milo ais", "Nasi campur",
    "Set lunch A", "Cappuccino large", "Latte", "Fried chicken 2pcs", "Burger cheese", "Pizza regular",
    "Bubble tea", "Mineral water 500ml", "Coke 1.5L", "100 Plus can", "Fresh orange juice", "Ice cream cone",
    "Dim sum", "Satay 10 sticks", "Nasi kandar", "Roti bakar kaya", "Half boiled eggs", "Wantan mee",
    "Curry puff", "Kuih muih", "Bihun goreng", "Tom yam seafood", "Sushi set", "Ramen", "Steak set",
    "Catering for 50 pax", "Buffet dinner", "Wedding catering", "Teh O ais limau", "Sirap bandung",
    # groceries
    "Milo 1kg", "Gardenia bread", "Eggs grade A 30pcs", "Rice 10kg Jasmine", "Cooking oil 5kg", "Sugar 1kg",
    "Flour 1kg", "Maggi curry 5 pack", "Fresh chicken 1.2kg", "Beef sirloin", "Salmon fillet", "Apple fuji",
    "Banana", "Onion", "Garlic", "Chilli", "Tomato", "Cabbage", "Dutch Lady milk 1L", "Nestle yogurt",
    "Butter Anchor", "Cheese slices", "Instant noodles", "Biscuits Jacob", "Chips Lays", "Chocolate Cadbury",
    "Soy sauce", "Sardine can", "Tuna can", "Baby diapers M size", "Baby wipes", "Milk powder Dumex",
    "Cat food 1.5kg", "Dog food Pedigree", "Bird seed",
    # personal care / pharmacy
    "Shampoo Sunsilk 650ml", "Body wash Dettol", "Toothpaste Colgate", "Toothbrush", "Facial cleanser",
    "Moisturiser 50ml", "Sunscreen SPF50", "Acne cleanser 100g", "Serum vitamin C", "Face mask sheet",
    "Panadol 10 tablets", "Cough syrup", "Vitamin C 1000mg", "Paracetamol", "Antiseptic cream", "Plaster strips",
    "Hand sanitizer", "Face mask 3ply 50pcs", "Cotton buds", "Contact lens solution", "Lip balm",
    "Deodorant", "Hair dye", "Nail polish", "Perfume 100ml", "Diapers adult", "Supplement fish oil",
    "Blood pressure monitor", "Thermometer digital", "Weighing scale", "Tretinoin cream 20g", "Antibiotic",
    # household
    "Detergent Top 4kg", "Dishwashing liquid", "Floor cleaner", "Tissue box", "Toilet roll 10 rolls",
    "Garbage bags", "Mop and bucket", "Broom", "Light bulb LED 9W", "Extension cord", "Battery AA 4pcs",
    "Kettle electric", "Rice cooker", "Fan standing", "Air fryer", "Blender", "Iron", "Vacuum cleaner",
    "Bed sheet queen", "Pillow", "Towel", "Curtain", "Sofa 3 seater", "Dining table", "Office chair",
    "Cabinet", "Mattress", "Storage box", "Hanger 20pcs", "Frying pan", "Plate set", "Mug", "Water bottle",
    # clothing
    "T-shirt cotton", "Jeans", "Baju kurung", "Baju melayu", "Shoes leather", "Sandals", "Socks 3 pairs",
    "Jacket", "Dress", "Handbag", "Wallet", "Belt", "Cap", "Uniform shirt", "School shoes", "Slippers",
    # electronics accessories (NOT 003)
    "Phone case iPhone", "Screen protector tempered glass", "USB-C cable 1m", "Charger 20W", "Power bank 10000mAh",
    "Wireless mouse Logitech", "Keyboard mechanical", "Monitor 24 inch", "Printer Canon", "Ink cartridge",
    "Toner HP 85A", "Earphones", "Headphones Sony", "Bluetooth speaker", "Webcam", "HDMI cable", "SSD 1TB",
    "RAM 8GB DDR4", "Pendrive 64GB", "Memory card 128GB", "Router TP-Link", "Laptop bag", "Laptop stand",
    "Smartwatch", "Fitness tracker", "Television 55 inch", "Washing machine", "Refrigerator", "Microwave",
    "Camera Canon", "Drone DJI", "Game console PS5", "Game controller", "Printer paper A4",
    # stationery / office
    "Office stationery set", "Printing A4 colour 100 pages", "Photocopy service", "A4 paper 80gsm ream",
    "Pen ballpoint blue", "Marker pen", "Stapler", "File folder", "Envelope", "Exercise book A4",
    "Notebook A5 ruled", "Receipt book", "Invoice book", "Sticky notes", "Calculator", "Whiteboard",
    "Name card printing 100pcs", "Banner printing", "Flyer printing", "Rubber stamp", "Lamination",
    "Binding service", "Sticker printing", "Business card design",
    # services / professional
    "Professional consultation fee", "Consultation fee", "Consultation charges", "Business consultation",
    "Legal consultation", "Engineering consultation", "IT consultation hourly", "Consultation session 1 hour",
    "Consultancy service", "Advisory fee", "Monthly retainer fee", "Service charge 10%", "Legal fee", "Audit fee",
    "Accounting service monthly", "Tax filing service", "Company secretary fee", "Consultancy fee",
    "Design and branding service", "Logo design", "Website development", "Software subscription annual",
    "Web hosting renewal 1 year", "Domain renewal", "Microsoft 365 subscription", "Adobe Creative Cloud",
    "Zoom subscription", "Canva Pro", "Cloud storage", "SaaS subscription", "IT support monthly",
    "Cleaning service monthly", "Security guard service", "Landscaping service", "Laundry service", "Dry cleaning",
    "Haircut", "Hair colouring", "Facial treatment", "Massage 60 minutes", "Spa package", "Manicure",
    "Photography service", "Videography", "Event management fee", "Wedding planner", "DJ service",
    "Translation service", "Notary fee", "Recruitment fee", "Payroll service", "Marketing service", "Facebook ads",
    "Google Ads", "SEO service", "Social media management", "Influencer fee", "Advertising billboard",
    "Freight charges", "Packaging materials", "Delivery charge", "Courier service Poslaju", "J&T delivery",
    "Shipping fee", "Storage fee", "Warehouse rental", "Handling charge", "Customs clearance fee",
    # utilities, rent, transport, travel
    "Electricity bill TNB August", "Water bill Air Selangor", "Office rental September", "Shop rental monthly",
    "Indah Water bill", "Gas cylinder 14kg", "Mobile prepaid top up RM30", "Postpaid mobile plan", "Astro subscription",
    "Netflix subscription", "Spotify premium", "Petrol RON95 40 litre", "Diesel", "Parking fee", "Toll charge",
    "Grab ride", "Taxi fare", "Bus ticket", "Train ticket KTM", "Flight ticket AirAsia", "Hotel room 2 nights",
    "Airbnb stay", "Travel insurance", "Road tax renewal", "Car insurance renewal", "Motor insurance premium",
    "Fire insurance premium", "Car wash", "Parking monthly season", "Touch n Go reload", "Smart tag",
    "Event ticket concert", "Cinema ticket", "Theme park entry", "Museum entry", "Zoo ticket",
    # hardware / tools / garden (not construction materials)
    "Screwdriver set", "Hammer", "Drill Bosch", "Nails 1kg", "Screws", "Glue", "Tape masking", "Padlock",
    "Garden hose", "Fertiliser", "Plant pot", "Seeds", "Lawn mower", "Ladder", "Toolbox", "Paint brush",
    "Wall paint 1L", "Spray paint", "Sandpaper", "Silicone sealant", "Extension ladder", "Safety helmet", "Gloves",
    # misc
    "Flowers bouquet", "Birthday cake", "Toys Lego", "Board game", "Stuffed toy", "Kids bicycle", "Pram",
    "Baby car seat", "Feeding bottle", "Baby formula", "Gift wrapping", "Greeting card", "Membership fee club",
    "Subscription box monthly", "Tuition for staff? no", "Lucky draw ticket", "Pet grooming", "Vet consultation",
    "Registration fee event", "Deposit refundable", "Miscellaneous", "Sundry", "Others", "Service fee",
    "Admin fee", "Processing fee", "Late fee", "Penalty", "Interest free instalment", "Sugar free gum",
    "Total care shampoo", "Free range eggs", "Premium beef", "Premium rice 5kg", "Book shelf", "Notebook A4 spiral",
    "Sports drink 100 Plus", "Gym bag", "Dental floss", "Tile cleaner", "Land page design", "Booking fee hotel",
    "Computer desk", "Sandwich", "Facebook boost post", "Repair kit bicycle",
]
E["022"] = [x for x in E["022"] if "? no" not in x]

# ── Augmentation ─────────────────────────────────────────────────────────────
OCR_SUBS = {"O": "0", "0": "O", "I": "1", "1": "I", "S": "5", "5": "S", "B": "8", "E": "3", "G": "6", "Z": "2", "l": "1"}
ABBR = [("SERVICE", "SVC"), ("CHARGE", "CHG"), ("SUBSCRIPTION", "SUBS"), ("MONTHLY", "MTHLY"), ("MONTH", "MTH"),
        ("RENTAL", "RNTL"), ("MAINTENANCE", "MAINT"), ("REPAIR", "RPR"), ("INSURANCE", "INSUR"), ("MEDICAL", "MED"),
        ("CONSULTATION", "CONSULT"), ("REGISTRATION", "REG"), ("PACKAGE", "PKG"), ("EQUIPMENT", "EQPT"),
        ("MEMBERSHIP", "MBRSHIP"), ("VACCINATION", "VACC"), ("EXAMINATION", "EXAM"), ("PRINTING", "PRTG"),
        ("TRAINING", "TRNG"), ("PREMIUM", "PREM"), ("CONTRIBUTION", "CONTRIB"), ("PURCHASE", "PURCH")]
SUFFIXES = ["", "", "", " 1PCS", " X2", " 500ML", " 1KG", " (S)", " @ 1", " #2", " 2024", " - PROMO", " 12MTH", " 1 UNIT"]


def augment(text: str) -> list[str]:
    out = {text, text.upper(), text.lower()}
    up = text.upper()
    words = up.split()
    if len(words) > 2:
        out.add(" ".join(words[:-1]))                          # truncated on narrow paper
        out.add(" ".join(words[:3]))
    ab = up
    for full, short in ABBR:
        ab = ab.replace(full, short)
    out.add(ab)
    # vowel-dropped word (thermal-printer style abbreviation)
    if len(words) >= 2:
        i = random.randrange(len(words))
        w = words[i]
        if len(w) > 4:
            words2 = words.copy()
            words2[i] = w[0] + re.sub(r"[AEIOU]", "", w[1:])
            out.add(" ".join(words2))
    # OCR substitutions
    if len(up) > 6:
        chars = list(up)
        for _ in range(random.choice([1, 1, 2])):
            i = random.randrange(len(chars))
            if chars[i] in OCR_SUBS:
                chars[i] = OCR_SUBS[chars[i]]
        out.add("".join(chars))
    # dropped space (PP-OCR sometimes glues words)
    if len(words) >= 3:
        j = random.randrange(len(words) - 1)
        out.add(" ".join(words[:j] + [words[j] + words[j + 1]] + words[j + 2:]))
    # size / qty suffix
    out.add(up + random.choice(SUFFIXES))
    return [t for t in out if len(t) > 1]


def main() -> None:
    rows: list[tuple[str, str, str]] = []
    for code, samples in E.items():
        for s in samples:
            for v in augment(s):
                rows.append((v, code, s))
    random.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["description", "code", "group"])
        w.writerows(rows)
    from collections import Counter
    c = Counter(code for _, code, _ in rows)
    print(f"Wrote {len(rows)} rows, {len(c)} codes -> {OUT}")
    print("  per code:", dict(sorted(c.items())))


if __name__ == "__main__":
    main()
