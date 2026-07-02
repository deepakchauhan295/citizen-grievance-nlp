"""Generate synthetic 311-style citizen grievance dataset."""

import random
from pathlib import Path

import pandas as pd

DEPARTMENTS = [
    "Water",
    "Electricity",
    "Roads",
    "Sanitation",
    "Transport",
    "Housing",
    "Health",
    "Education",
]

SENTIMENTS = ["Positive", "Neutral", "Negative", "Critical"]

# Templates: (department, sentiment) -> list of complaint templates
TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("Water", "Negative"): [
        "No water supply in our area for the past {days} days. Residents are struggling.",
        "Dirty contaminated water coming from taps. Health risk for children.",
        "Water pipeline burst on {street} causing flooding and water wastage.",
        "Low water pressure makes it impossible to fill tanks on upper floors.",
        "Borewell water smells bad and is unfit for drinking in sector {n}.",
    ],
    ("Water", "Critical"): [
        "EMERGENCY: Main water line ruptured, entire block flooded, need immediate action!",
        "URGENT: No drinking water for 72 hours in {street} ward, elderly patients affected.",
        "Critical water contamination outbreak suspected, multiple families ill.",
    ],
    ("Water", "Neutral"): [
        "Request to install new water connection at house number {n}.",
        "Inquiry about water bill discrepancy for account {n}.",
        "Please schedule routine inspection of community water tank.",
    ],
    ("Water", "Positive"): [
        "Thank you for fixing the water leak quickly last week.",
        "Appreciate the new water ATM installed in our colony.",
    ],
    ("Electricity", "Negative"): [
        "Frequent power cuts in {street} area, {hours} hours daily outage.",
        "Transformer near market is making loud noise and sparking occasionally.",
        "Street lights not working on {street} for two weeks, safety concern.",
        "Wrong electricity bill charged, meter reading seems incorrect.",
        "Power fluctuation damaging home appliances in block {n}.",
    ],
    ("Electricity", "Critical"): [
        "LIVE WIRE hanging dangerously on {street}! Children play nearby, fix immediately!",
        "Transformer explosion caused fire, emergency crew needed NOW.",
        "Hospital zone without power for 6 hours, patients at risk.",
    ],
    ("Electricity", "Neutral"): [
        "Request for new electricity meter installation at flat {n}.",
        "Need clarification on solar panel subsidy application process.",
    ],
    ("Electricity", "Positive"): [
        "Quick response to restore power after storm, thank you linemen.",
        "Happy with new LED street lighting on main road.",
    ],
    ("Roads", "Negative"): [
        "Huge potholes on {street} causing accidents and vehicle damage.",
        "Road construction incomplete for months, dust and traffic jams daily.",
        "Broken footpath forces pedestrians onto busy road.",
        "No proper drainage, roads waterlogged every monsoon on {street}.",
        "Speed breakers missing paint, invisible at night.",
    ],
    ("Roads", "Critical"): [
        "Bridge on {street} has visible cracks, collapse risk, evacuate area!",
        "Sinkhole opened on main highway, vehicles stuck, need emergency repair.",
    ],
    ("Roads", "Neutral"): [
        "Request speed bump installation near school on {street}.",
        "When will road resurfacing on ward {n} be completed?",
    ],
    ("Roads", "Positive"): [
        "Newly paved road in our lane is excellent, thank you PWD.",
        "Appreciate prompt pothole repair after my earlier complaint.",
    ],
    ("Sanitation", "Negative"): [
        "Garbage not collected for {days} days, foul smell and mosquito breeding.",
        "Open drain overflowing near {street}, sewage on roads.",
        "Public toilet near bus stand is unusable, no water or cleaning.",
        "Stray animals scattering trash from bins across colony.",
        "Illegal dumping of construction waste in vacant plot.",
    ],
    ("Sanitation", "Critical"): [
        "Sewage backup into homes on {street}, health emergency!",
        "Dead animal on road for 3 days, disease outbreak feared.",
    ],
    ("Sanitation", "Neutral"): [
        "Request additional garbage bin at park entrance.",
        "Apply for bulk waste pickup for apartment society.",
    ],
    ("Sanitation", "Positive"): [
        "Swachh Bharat drive in our ward was well organized, cleaner streets.",
        "Thank you for regular door-to-door waste collection.",
    ],
    ("Transport", "Negative"): [
        "Bus route {n} cancelled without notice, commuters stranded.",
        "Auto rickshaw drivers overcharging at railway station.",
        "No bus shelter at {street} stop, people wait in rain.",
        "Traffic signal not working at {street} junction, daily jams.",
        "Potholed bus depot road damaging public buses.",
    ],
    ("Transport", "Critical"): [
        "Bus accident due to brake failure on route {n}, injuries reported!",
        "Overcrowded bus fell into ditch, passengers trapped, send help!",
    ],
    ("Transport", "Neutral"): [
        "Suggest new bus stop near hospital on {street}.",
        "Request timetable update for metro feeder buses.",
    ],
    ("Transport", "Positive"): [
        "New electric buses on route {n} are comfortable and on time.",
        "Traffic police improved flow at {street} intersection, thanks.",
    ],
    ("Housing", "Negative"): [
        "Builder not handing over flats despite full payment in project {n}.",
        "Society maintenance charges increased without resident consent.",
        "Encroachment on public land by illegal construction.",
        "No occupancy certificate for our building, banks refusing loans.",
        "Water seepage in basement parking of apartment {n}.",
    ],
    ("Housing", "Critical"): [
        "Building wall collapse in {street}, families homeless, need shelter!",
        "Gas leak in housing society block {n}, evacuate immediately!",
    ],
    ("Housing", "Neutral"): [
        "Apply for property tax reassessment for house {n}.",
        "Request building plan approval status update.",
    ],
    ("Housing", "Positive"): [
        "Affordable housing scheme allotment process was transparent.",
        "Municipal inspection helped resolve society dispute fairly.",
    ],
    ("Health", "Negative"): [
        "Government hospital lacks basic medicines and staff.",
        "Long queues at PHC, appointment system not working.",
        "Mosquito fogging not done in {street} despite dengue cases.",
        "Ambulance took 45 minutes to arrive, patient critical.",
        "Unhygienic conditions at community health center.",
    ],
    ("Health", "Critical"): [
        "Patient dying without ICU bed at district hospital, need bed NOW!",
        "Food poisoning outbreak from school mid-day meal, children hospitalized!",
    ],
    ("Health", "Neutral"): [
        "Register for free health camp on {street} next month.",
        "Request vaccination camp schedule for ward {n}.",
    ],
    ("Health", "Positive"): [
        "Free health camp organized by municipality was very helpful.",
        "ASHA worker provided excellent prenatal care guidance.",
    ],
    ("Education", "Negative"): [
        "School roof leaking during monsoon, classes held in corridor.",
        "Teacher shortage in government school, single teacher for 5 classes.",
        "Mid-day meal quality poor, children refusing to eat.",
        "No textbooks distributed even after 2 months of session.",
        "School boundary wall broken, safety risk for students.",
    ],
    ("Education", "Critical"): [
        "School building declared unsafe still open, earthquake risk!",
        "Student injured in ceiling collapse, negligence by authorities!",
    ],
    ("Education", "Neutral"): [
        "Apply for scholarship for daughter in class {n}.",
        "Request transfer certificate from municipal school.",
    ],
    ("Education", "Positive"): [
        "Digital classroom initiative in our school is excellent.",
        "Thank you for new playground equipment at primary school.",
    ],
}

STREETS = [
    "MG Road", "Station Road", "Market Street", "Lake View", "Park Avenue",
    "Gandhi Nagar", "Nehru Colony", "Shivaji Marg", "Ring Road", "Civil Lines",
]
FILLERS = {"days": lambda: random.randint(2, 14), "hours": lambda: random.randint(2, 12),
           "street": lambda: random.choice(STREETS), "n": lambda: random.randint(1, 99)}


def _fill_template(template: str) -> str:
    result = template
    for key, fn in FILLERS.items():
        result = result.replace("{" + key + "}", str(fn()))
    return result


def generate_grievance(department: str, sentiment: str) -> str:
    templates = TEMPLATES.get((department, sentiment), [])
    if not templates:
        return f"General complaint about {department.lower()} services in the city."
    return _fill_template(random.choice(templates))


def generate_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    rows = []

    # Balanced-ish distribution with slight oversampling of Critical
    weights = {"Positive": 0.15, "Neutral": 0.25, "Negative": 0.45, "Critical": 0.15}

    for i in range(n_samples):
        dept = random.choice(DEPARTMENTS)
        sentiment = random.choices(SENTIMENTS, weights=[weights[s] for s in SENTIMENTS])[0]
        text = generate_grievance(dept, sentiment)
        # Add occasional noise: URLs, caps, extra punctuation
        if random.random() < 0.1:
            text += " See http://complaint.example.com/ref/" + str(i)
        if random.random() < 0.05:
            text = text.upper()
        rows.append({
            "id": f"GRV-{i+1:05d}",
            "text": text,
            "department": dept,
            "sentiment": sentiment,
            "municipality": random.choice(["North", "South", "East", "West", "Central"]),
            "created_at": f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        })

    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data" / "raw" / "grievances.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=2500)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} grievances -> {out_path}")
    print(df["department"].value_counts())
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    main()
