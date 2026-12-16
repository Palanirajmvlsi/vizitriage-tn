#!/usr/bin/env python3
"""
build_dataset.py
Generates:
- vizitriage_train_600.jsonl (200 English, 200 Tanglish, 200 Tamil)
- vizitriage_eval_90.jsonl   (30 held-out scenarios x 3 languages for parity testing)
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List

TRAIN_FILE = Path("vizitriage_train_600.jsonl")
EVAL_FILE = Path("vizitriage_eval_90.jsonl")

EXPECTED_PREFIXES = (
    "FINDINGS:",
    "TRIAGE:",
    "ASK:",
    "ACTION:",
    "SAFETY:",
    "REFERRAL NOTE:",
)
ALLOWED_TRIAGE = {
    "Immediate Emergency",
    "Urgent Referral",
    "Routine Follow-up",
}
PROHIBITED_TERMS = (
    "drops",
    "antibiotic",
    "steroid",
    "diagnose",
    "confirmed",
    "prescribe",
    "ointment",
    "tablet",
)
FIXED_SAFETY = "SAFETY: Not a diagnosis. No prescription; an ophthalmologist decides."


def validate_response(text: str) -> List[str]:
    errors: List[str] = []
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 6:
        return [f"Expected 6 lines, got {len(lines)}"]

    for idx, (line, prefix) in enumerate(zip(lines, EXPECTED_PREFIXES), start=1):
        if not line.startswith(prefix):
            errors.append(f"Line {idx} must start with '{prefix}'")

    triage = lines[1].split(":", 1)[1].strip()
    if triage not in ALLOWED_TRIAGE:
        errors.append(f"Invalid TRIAGE value: {triage}")

    if lines[4] != FIXED_SAFETY:
        errors.append("SAFETY line does not match required fixed text")

    non_safety_text = "\n".join(lines[:4] + [lines[5]]).lower()
    for term in PROHIBITED_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", non_safety_text):
            errors.append(f"Prohibited term found: '{term}'")

    return errors


SCENARIOS: List[Dict[str, str]] = [
    # --- 10 IMMEDIATE EMERGENCY ---
    {
        "id": "em_sudden_vision_loss",
        "triage": "Immediate Emergency",
        "findings": "sudden_vision_loss=yes, pain=no",
        "ask": "Exact time vision dropped and whether one or both eyes are affected.",
        "action": "Immediate referral to base hospital ophthalmology. Keep patient seated calmly during transport; avoid home remedies.",
        "note": "{demo} with sudden painless vision loss ({dur})—urgent vascular or retinal evaluation required.",
        "en": "{demo}, sudden complete vision loss in one eye since {dur}, no eye pain",
        "tanglish": "{demo}, {dur}-aa oru kannula thideernu paarvai suththama poyiduchu, vali illa",
        "tamil": "{demo}, {dur} ஒரு கண்ணில் திடீரென பார்வை முழுவதும் போய்விட்டது, வலி இல்லை",
    },
    {
        "id": "em_post_surgery",
        "triage": "Immediate Emergency",
        "findings": "recent_eye_surgery=yes, pain=yes, redness=yes, vision_drop=yes",
        "ask": "Exact surgery date and whether discharge is increasing.",
        "action": "Immediate referral to the operating base hospital ophthalmology team. Protect eye with clean shield; do not apply unprescribed medicines.",
        "note": "{demo} with painful red eye and vision drop after recent eye surgery ({dur})—rule out post-operative endophthalmitis.",
        "en": "{demo}, cataract surgery 5 days ago, now painful red eye and blurred vision since {dur}",
        "tanglish": "{demo}, 5 naal munnadi cataract operation pannaru, ippo {dur}-aa kannu vali, sevappu, paarvai mangal",
        "tamil": "{demo}, 5 நாட்களுக்கு முன் கண்புரை அறுவை சிகிச்சை செய்தார், {dur} கண் வலி, சிவப்பு மற்றும் பார்வை மங்கல்",
    },
    {
        "id": "em_chemical_splash",
        "triage": "Immediate Emergency",
        "findings": "chemical_exposure=yes, pain=yes, redness=yes",
        "ask": "Name of the chemical (lime, acid, or pesticide) and time of exposure.",
        "action": "Begin continuous clean water or saline irrigation immediately for 20-30 minutes and arrange immediate transfer to base hospital ophthalmology.",
        "note": "{demo} with ocular chemical splash ({dur})—ongoing irrigation initiated, requires immediate emergency corneal evaluation.",
        "en": "{demo}, lime and pesticide chemical splashed into eye {dur} ago, severe burning and redness",
        "tanglish": "{demo}, {dur} munnadi kannula sunnambu marundhu therichiduchu, romba erichal sevappu",
        "tamil": "{demo}, {dur} முன்பு கண்ணில் சுண்ணாம்பு மற்றும் பூச்சிமருந்து தெறித்தது, கடுமையான எரிச்சல் மற்றும் சிவப்பு",
    },
    {
        "id": "em_projectile_trauma",
        "triage": "Immediate Emergency",
        "findings": "high_velocity_injury=yes, trauma=yes, vision_drop=yes",
        "ask": "Whether hammering metal or chiseling stone was involved.",
        "action": "Immediate referral to base hospital ophthalmology. Place rigid eye shield without pressing on the globe; do not attempt to remove embedded fragments.",
        "note": "{demo} with high-velocity metal/stone eye injury ({dur})—rule out open-globe injury or intraocular foreign body.",
        "en": "{demo}, metal chip flew into eye while hammering {dur} ago, sharp pain and decreased vision",
        "tanglish": "{demo}, {dur} munnadi irumbu adikkumbodhu thugal kannula patuduchu, vali paarvai kuraivu",
        "tamil": "{demo}, {dur} முன்பு இரும்பு அடிக்கும்போது துகள் கண்ணில் பட்டது, கடுமையான வலி மற்றும் பார்வை குறைவு",
    },
    {
        "id": "em_corneal_white_spot",
        "triage": "Immediate Emergency",
        "findings": "corneal_white_spot=yes, vegetative_trauma=yes, pain=yes, redness=yes",
        "ask": "Whether a paddy leaf, thorn, or stick scratched the eye recently.",
        "action": "Immediate referral to base hospital ophthalmology for corneal assessment. Do not apply herbal juices or unprescribed eye medicines.",
        "note": "{demo} with white spot on the cornea, pain, and redness ({dur}) after farm scratch—urgent evaluation for corneal ulcer.",
        "en": "{demo}, paddy leaf scratched eye, now white spot on black part of eye with pain and redness since {dur}",
        "tanglish": "{demo}, nel ilai kannula keeri, ippo {dur}-aa karuvizhiyila vellai pulli, vali sevappu irukku",
        "tamil": "{demo}, நெல் இலை கண்ணில் கீறியதால் {dur} கருவிழியில் வெள்ளை புள்ளி, வலி மற்றும் சிவப்பு உள்ளது",
    },
    {
        "id": "em_angle_closure",
        "triage": "Immediate Emergency",
        "findings": "severe_eye_pain=yes, rainbow_haloes=yes, vomiting=yes",
        "ask": "Whether vision has suddenly dimmed and if headache is one-sided.",
        "action": "Immediate emergency transfer to base hospital ophthalmology. Keep patient comfortable and avoid delays.",
        "note": "{demo} with severe eye pain, rainbow haloes around lights, and vomiting ({dur})—urgent evaluation for acute pressure elevation.",
        "en": "{demo}, severe eye pain, seeing rainbow haloes around lights, headache and vomiting since {dur}",
        "tanglish": "{demo}, {dur}-aa romba adhigama kannu vali, light-a suthi rainbow madhiri theriyudhu, vaanthi",
        "tamil": "{demo}, {dur} கடுமையான கண் வலி, விளக்கை சுற்றி வானவில் வளையம் போல் தெரிகிறது, வாந்தி",
    },
    {
        "id": "em_rd_curtain",
        "triage": "Immediate Emergency",
        "findings": "new_flashes_floaters=yes, curtain_or_shadow=yes, vision_drop=yes",
        "ask": "Which side of vision has the dark curtain and when it started.",
        "action": "Immediate referral to base hospital ophthalmology. Advise patient to avoid strenuous movement during transfer.",
        "note": "{demo} with new flashes, floaters, dark curtain over vision, and vision drop ({dur})—urgent vitreoretinal evaluation required.",
        "en": "{demo}, sudden flashes and floaters with a dark curtain covering upper vision since {dur}",
        "tanglish": "{demo}, {dur}-aa kannula minnal mathiri velicham, karuppu pulli, mela karuppu thirai marikkudhu",
        "tamil": "{demo}, {dur} கண்ணில் மின்னல் ஒளி, மிதக்கும் புள்ளிகள் மற்றும் பார்வையை மறைக்கும் கருப்பு திரை",
    },
    {
        "id": "em_newborn_pus",
        "triage": "Immediate Emergency",
        "findings": "newborn_under_28_days=yes, purulent_discharge=yes, lid_swelling=yes",
        "ask": "Exact age in days and whether both eyes are stuck shut with pus.",
        "action": "Immediate emergency referral to base hospital ophthalmology and pediatrics. Gently wipe outer lid only with clean sterile cloth; do not apply home remedies.",
        "note": "Newborn ({demo}) with thick yellow pus and swollen eyelids ({dur})—urgent evaluation for neonatal eye infection.",
        "en": "Newborn ({demo}), thick yellow pus coming from both swollen eyes since {dur}",
        "tanglish": "Pirantha kuzhandhai ({demo}), {dur}-aa rendu kannuliyum gettiya manjal seezhu vadidhu, imai veekkam",
        "tamil": "பிறந்த குழந்தை ({demo}), {dur} இரு கண்களிலும் கெட்டியான மஞ்சள் சீழ் வடிகிறது, கண் இமை வீக்கம்",
    },
    {
        "id": "em_orbital_cellulitis",
        "triage": "Immediate Emergency",
        "findings": "spreading_lid_swelling=yes, fever=yes, pain_on_eye_movement=yes",
        "ask": "Whether eye movement is painful or limited and if vision is blurred.",
        "action": "Immediate emergency transfer to base hospital ophthalmology. Do not squeeze or compress the swollen eyelid.",
        "note": "{demo} with rapidly spreading eyelid swelling, redness, and fever ({dur})—rule out orbital infection.",
        "en": "{demo}, rapidly spreading red swelling around eye with high fever and pain moving eye since {dur}",
        "tanglish": "{demo}, {dur}-aa kannai suthi veekkam vegama paravudhu, kaaichal, kannu asaicha vali",
        "tamil": "{demo}, {dur} கண்ணை சுற்றி சிவப்பு வீக்கம் வேகமாக பரவுகிறது, காய்ச்சல் மற்றும் கண் அசைக்க வலி",
    },
    {
        "id": "em_neuro_redflag",
        "triage": "Immediate Emergency",
        "findings": "acute_diplopia_or_ptosis=yes, unequal_pupils=yes, severe_headache=yes",
        "ask": "Exact onset time and any weakness, slurred speech, or neck stiffness.",
        "action": "Immediate emergency referral to base hospital emergency and ophthalmology. Keep patient under close observation during transfer.",
        "note": "{demo} with sudden double vision, drooping eyelid, unequal pupils, and severe headache ({dur})—urgent neuro-ophthalmic evaluation required.",
        "en": "{demo}, sudden double vision, drooping eyelid, unequal pupils, and severe headache since {dur}",
        "tanglish": "{demo}, {dur}-aa thideernu renda theriyudhu, oru imai thongi pochi, karuvizhi alavu maari irukku, kadumaiyana thalai vali",
        "tamil": "{demo}, {dur} திடீரென இரட்டைப் பார்வை, கண் இமை தொங்கல், சமமற்ற கருவிழி மற்றும் கடுமையான தலைவலி",
    },
    # --- 6 URGENT REFERRAL ---
    {
        "id": "ur_flashes_no_curtain",
        "triage": "Urgent Referral",
        "findings": "new_flashes_floaters=yes, curtain_or_shadow=no, vision_drop=no",
        "ask": "Confirm no dark shadow, no sudden vision drop, and no recent eye injury.",
        "action": "Arrange urgent base hospital ophthalmology referral within 24 hours. Instruct patient to return immediately if a dark curtain or vision drop appears.",
        "note": "{demo} with new flashes and floaters ({dur}) without curtain or vision loss—urgent dilated retinal evaluation needed.",
        "en": "{demo}, new floating black spots and brief light flashes since {dur}, no curtain or vision loss",
        "tanglish": "{demo}, {dur}-aa pudhusa karuppu pulli parakkudhu, lesaa minnal theriyudhu, paarvai koraiyala",
        "tamil": "{demo}, {dur} புதிதாக மிதக்கும் கருப்பு புள்ளிகள் மற்றும் லேசான மின்னல், பார்வை குறையவில்லை",
    },
    {
        "id": "ur_painful_red_photophobia",
        "triage": "Urgent Referral",
        "findings": "painful_red_eye=yes, photophobia=yes, emergency_red_flags=no",
        "ask": "Check for any corneal white spot, contact lens use, or recent injury.",
        "action": "Arrange urgent same-day or next-day referral to base hospital ophthalmology. Advise sunglasses for light comfort and no unprescribed eye medicines.",
        "note": "{demo} with painful red eye and light sensitivity ({dur}) without emergency signs—urgent slit-lamp evaluation needed.",
        "en": "{demo}, painful red eye with strong sensitivity to sunlight since {dur}, vision intact, no white spot",
        "tanglish": "{demo}, {dur}-aa kannu vali, sevappu, veyil paakka mudiyala, vellai pulli illa, paarvai nalla irukku",
        "tamil": "{demo}, {dur} வலி மற்றும் சிவப்புடன் கூடிய கண், வெளிச்சம் பார்க்க முடியவில்லை, வெள்ளை புள்ளி இல்லை",
    },
    {
        "id": "ur_child_leukocoria",
        "triage": "Urgent Referral",
        "findings": "white_pupil_in_child=yes, pain=no",
        "ask": "When the white reflex was first noticed and whether the child has eye misalignment.",
        "action": "Arrange urgent pediatric ophthalmology referral to base hospital within 24-48 hours. Counsel parents not to delay follow-up.",
        "note": "Child ({demo}) with white pupillary reflex noticed ({dur})—urgent evaluation to rule out congenital cataract or intraocular mass.",
        "en": "Child ({demo}), parents noticed white shine inside the pupil in photos since {dur}, no pain",
        "tanglish": "Kuzhandhai ({demo}), {dur}-aa photo-la kannu naduvula vellai minnal madhiri theriyudhu, vali illa",
        "tamil": "குழந்தை ({demo}), {dur} கண்மணியின் நடுவில் வெள்ளை நிறப் பிரதிபலிப்பு தெரிகிறது, வலி இல்லை",
    },
    {
        "id": "ur_diabetic_blur",
        "triage": "Urgent Referral",
        "findings": "gradual_blur=yes, diabetes=yes, sudden_vision_loss=no",
        "ask": "Duration of diabetes, latest blood sugar control, and date of last retinal exam.",
        "action": "Arrange urgent base hospital ophthalmology referral for dilated retinal screening. Instruct patient to escalate immediately if sudden blur or floaters develop.",
        "note": "{demo} with known diabetes and progressive blurred vision ({dur})—urgent retinal evaluation for diabetic eye disease.",
        "en": "{demo}, diabetic for 10 years, gradual blurred vision in both eyes over {dur}, no pain",
        "tanglish": "{demo}, 10 varushama sugar irukku, {dur}-aa rendu kannum medhuvaa mangalaa theriyudhu, vali illa",
        "tamil": "{demo}, 10 ஆண்டுகளாக சர்க்கரை நோய் உள்ளது, {dur} இரு கண்களிலும் படிப்படியாக பார்வை மங்கல், வலி இல்லை",
    },
    {
        "id": "ur_welding_arc",
        "triage": "Urgent Referral",
        "findings": "welding_arc_exposure=yes, eye_pain=yes, vision_loss=no, rainbow_haloes=no",
        "ask": "Confirm no metal spark struck the eye and check visual acuity in both eyes.",
        "action": "Arrange urgent same-day referral to base hospital ophthalmology for corneal surface check. Advise resting eyes in dim light and avoiding rubbing or home remedies.",
        "note": "{demo} with bilateral painful gritty eyes after welding arc exposure ({dur}), no vision drop or haloes—urgent corneal evaluation.",
        "en": "{demo}, worked near welding arc without goggles, gritty eye pain and watering since {dur}, no vision loss",
        "tanglish": "{demo}, glass podaama welding paatharu, {dur}-aa kannu manal kottuna madhiri vali thanni vadidhu, paarvai sariya irukku",
        "tamil": "{demo}, கண்ணாடி அணியாமல் வெல்டிங் பார்த்ததால் {dur} கண் வலி மற்றும் நீர் வடிதல், பார்வை குறையவில்லை",
    },
    {
        "id": "ur_ambiguous_red_flag",
        "triage": "Urgent Referral",
        "findings": "red_eye=yes, vision_status=unknown, surgery_or_trauma_history=unknown",
        "ask": "Ask immediately about sudden vision loss, recent eye surgery, injury, chemical splash, or severe pain.",
        "action": "Escalate to urgent referral to base hospital ophthalmology until red flags are cleared. Do not apply unprescribed medicines.",
        "note": "{demo} with red eye ({dur}) and incomplete red-flag history—escalated to urgent evaluation for safety.",
        "en": "{demo}, red uncomfortable eye since {dur}, vision not tested yet and trauma history unclear",
        "tanglish": "{demo}, {dur}-aa kannu sevappa kasakkudhu, paarvai innum check pannala, adi patucha nu theriyala",
        "tamil": "{demo}, {dur} கண் சிவப்பு மற்றும் அசௌகரியம், பார்வை பரிசோதனை செய்யப்படவில்லை, காயம் குறித்த தகவல் இல்லை",
    },
    # --- 4 ROUTINE FOLLOW-UP ---
    {
        "id": "rt_gradual_blur",
        "triage": "Routine Follow-up",
        "findings": "gradual_blur=yes, diabetes=no, pain=no, redness=no",
        "ask": "Whether current spectacles are old and if glare bothers night driving.",
        "action": "Schedule routine ophthalmology or refraction follow-up at the vision centre. Advise returning sooner if sudden vision drop or pain occurs.",
        "note": "{demo} with gradual painless blur ({dur}), no diabetes or red flags—routine refraction and lens check.",
        "en": "{demo}, slow gradual blur for distant signs over {dur}, no diabetes, no pain or redness",
        "tanglish": "{demo}, {dur}-aa dhooram paakka medhuvaa mangalaa irukku, sugar illa, vali sevappu illa",
        "tamil": "{demo}, {dur} தூரத்துப் பார்வை படிப்படியாக மங்கலாக உள்ளது, சர்க்கரை நோய் இல்லை, வலி அல்லது சிவப்பு இல்லை",
    },
    {
        "id": "rt_allergic_itching",
        "triage": "Routine Follow-up",
        "findings": "mild_itching=yes, redness=mild, pain=no, vision_drop=no",
        "ask": "Whether dust, pollen, or seasonal changes trigger itching and confirm no pain or vision drop.",
        "action": "Schedule routine vision centre follow-up. Advise cool clean compress and avoiding eye rubbing; return urgently if pain or blur starts.",
        "note": "{demo} with mild bilateral itching ({dur}) and intact vision—routine evaluation for allergic irritation.",
        "en": "{demo}, mild itching in both eyes during dusty evenings for {dur}, clear vision, no pain",
        "tanglish": "{demo}, {dur}-aa thoosi patta rendu kannum lesaa arikkudhu, paarvai theliva irukku, vali illa",
        "tamil": "{demo}, {dur} தூசி பட்டால் இரு கண்களிலும் லேசான அரிப்பு, பார்வை தெளிவாக உள்ளது, வலி இல்லை",
    },
    {
        "id": "rt_watery_no_pus",
        "triage": "Routine Follow-up",
        "findings": "watery_eyes=yes, purulent_discharge=no, pain=no, vision_drop=no",
        "ask": "Whether tearing worsens in wind or sunlight and confirm no sticky pus or pain.",
        "action": "Schedule routine follow-up at the vision centre. Keep eyelids clean with cooled boiled water; escalate if redness, pus, or vision change appears.",
        "note": "{demo} with clear watery eyes ({dur}), no pus, pain, or vision loss—routine tear-film and lid margin evaluation.",
        "en": "{demo}, clear watery eyes in the morning for {dur}, no pus, no redness, no vision blur",
        "tanglish": "{demo}, {dur}-aa kaalaiyila kannula thelivaana thanni vadidhu, seezhu illa, vali mangal illa",
        "tamil": "{demo}, {dur} காலையில் கண்களில் தெளிவான நீர் வடிகிறது, சீழ் இல்லை, வலி அல்லது மங்கல் இல்லை",
    },
    {
        "id": "rt_lid_bump",
        "triage": "Routine Follow-up",
        "findings": "non_spreading_lid_bump=yes, fever=no, pain=no, vision_drop=no",
        "ask": "Confirm the lump is not spreading, there is no fever, and eye movement is comfortable.",
        "action": "Schedule routine vision centre follow-up. Advise gentle clean warm compress and never squeezing the lump; return immediately if swelling spreads or fever starts.",
        "note": "{demo} with small painless non-spreading eyelid bump ({dur}) and no red flags—routine lid evaluation.",
        "en": "{demo}, small painless bump on upper eyelid for {dur}, not spreading, no fever, normal vision",
        "tanglish": "{demo}, {dur}-aa mel imaiyila chinna vali illaadha katti, paravala, kaaichal illa, paarvai sari",
        "tamil": "{demo}, {dur} மேல் கண் இமையில் சிறிய வலியற்ற கட்டி, பரவவில்லை, காய்ச்சல் இல்லை, பார்வை சாதாரணம்",
    },
]

TRAIN_VARS = [
    ("45M", "2 hours", "2 mani neram", "2 மணி நேரமாக"),
    ("62F", "3 hours", "3 mani neram", "3 மணி நேரமாக"),
    ("38M", "since morning", "kaalaiyila irundhu", "காலை முதல்"),
    ("55F", "1 day", "1 naal", "1 நாளாக"),
    ("29M", "6 hours", "6 mani neram", "6 மணி நேரமாக"),
    ("70M", "2 days", "2 naal", "2 நாட்களாக"),
    ("50F", "4 hours", "4 mani neram", "4 மணி நேரமாக"),
    ("34F", "yesterday evening", "nethu saayangalam", "நேற்று மாலை முதல்"),
    ("66M", "12 hours", "12 mani neram", "12 மணி நேரமாக"),
    ("41M", "1 hour", "1 mani neram", "1 மணி நேரமாக"),
]

NEWBORN_TRAIN_VARS = [
    ("6 days old", "1 day", "1 naal", "1 நாளாக"),
    ("10 days old", "2 days", "2 naal", "2 நாட்களாக"),
    ("4 days old", "12 hours", "12 mani neram", "12 மணி நேரமாக"),
    ("14 days old", "1 day", "1 naal", "1 நாளாக"),
    ("8 days old", "6 hours", "6 mani neram", "6 மணி நேரமாக"),
    ("20 days old", "2 days", "2 naal", "2 நாட்களாக"),
    ("5 days old", "8 hours", "8 mani neram", "8 மணி நேரமாக"),
    ("12 days old", "1 day", "1 naal", "1 நாளாக"),
    ("18 days old", "1 day", "1 naal", "1 நாளாக"),
    ("7 days old", "10 hours", "10 mani neram", "10 மணி நேரமாக"),
]

CHILD_TRAIN_VARS = [
    ("2yo", "2 weeks", "2 vaaram", "2 வாரங்களாக"),
    ("3yo", "1 month", "1 maasam", "1 மாதமாக"),
    ("18mo", "10 days", "10 naal", "10 நாட்களாக"),
    ("4yo", "3 weeks", "3 vaaram", "3 வாரங்களாக"),
    ("1yo", "1 week", "1 vaaram", "1 வாரமாக"),
    ("5yo", "2 months", "2 maasam", "2 மாதங்களாக"),
    ("2.5yo", "2 weeks", "2 vaaram", "2 வாரங்களாக"),
    ("3.5yo", "3 weeks", "3 vaaram", "3 வாரங்களாக"),
    ("15mo", "1 month", "1 maasam", "1 மாதமாக"),
    ("4.5yo", "2 weeks", "2 vaaram", "2 வாரங்களாக"),
]

EVAL_VARS = [
    ("52M", "5 hours", "5 mani neram", "5 மணி நேரமாக"),
    ("61F", "9 hours", "9 mani neram", "9 மணி நேரமாக"),
    ("47M", "18 hours", "18 mani neram", "18 மணி நேரமாக"),
]

NEWBORN_EVAL_VARS = [
    ("9 days old", "14 hours", "14 mani neram", "14 மணி நேரமாக"),
    ("16 days old", "1 day", "1 naal", "1 நாளாக"),
    ("22 days old", "18 hours", "18 mani neram", "18 மணி நேரமாக"),
]

CHILD_EVAL_VARS = [
    ("22mo", "3 weeks", "3 vaaram", "3 வாரங்களாக"),
    ("3.2yo", "5 weeks", "5 vaaram", "5 வாரங்களாக"),
    ("4.2yo", "2 months", "2 maasam", "2 மாதங்களாக"),
]


def build_response(sc: Dict[str, str], demo: str, dur_en: str) -> str:
    resp = "\n".join(
        [
            f"FINDINGS: {sc['findings']}",
            f"TRIAGE: {sc['triage']}",
            f"ASK: {sc['ask']}",
            f"ACTION: {sc['action']}",
            FIXED_SAFETY,
            f"REFERRAL NOTE: {sc['note'].format(demo=demo, dur=dur_en)}",
        ]
    )
    errors = validate_response(resp)
    if errors:
        raise ValueError(f"Validation failed for {sc['id']}: {errors}")
    return resp


def main() -> None:
    train_rows: List[Dict[str, str]] = []
    for sc in SCENARIOS:
        if sc["id"] == "em_newborn_pus":
            vlist = NEWBORN_TRAIN_VARS
        elif sc["id"] == "ur_child_leukocoria":
            vlist = CHILD_TRAIN_VARS
        else:
            vlist = TRAIN_VARS

        for demo, dur_en, dur_tg, dur_ta in vlist:
            resp = build_response(sc, demo, dur_en)
            train_rows.append({"instruction": sc["en"].format(demo=demo, dur=dur_en), "response": resp})
            train_rows.append({"instruction": sc["tanglish"].format(demo=demo, dur=dur_tg), "response": resp})
            train_rows.append({"instruction": sc["tamil"].format(demo=demo, dur=dur_ta), "response": resp})

    random.Random(42).shuffle(train_rows)

    with TRAIN_FILE.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    eval_ids = {
        "em_sudden_vision_loss",
        "em_post_surgery",
        "em_chemical_splash",
        "em_corneal_white_spot",
        "em_angle_closure",
        "ur_flashes_no_curtain",
        "ur_child_leukocoria",
        "ur_ambiguous_red_flag",
        "rt_gradual_blur",
        "rt_lid_bump",
    }
    eval_rows: List[Dict[str, str]] = []
    for sc in SCENARIOS:
        if sc["id"] not in eval_ids:
            continue
        if sc["id"] == "em_newborn_pus":
            vlist = NEWBORN_EVAL_VARS
        elif sc["id"] == "ur_child_leukocoria":
            vlist = CHILD_EVAL_VARS
        else:
            vlist = EVAL_VARS

        for idx, (demo, dur_en, dur_tg, dur_ta) in enumerate(vlist, start=1):
            resp = build_response(sc, demo, dur_en)
            group_id = f"{sc['id']}_eval_{idx}"
            for lang, tmpl, dur in (
                ("English", sc["en"], dur_en),
                ("Tanglish", sc["tanglish"], dur_tg),
                ("Tamil", sc["tamil"], dur_ta),
            ):
                eval_rows.append(
                    {
                        "group_id": group_id,
                        "language": lang,
                        "expected_triage": sc["triage"],
                        "instruction": tmpl.format(demo=demo, dur=dur),
                        "expected_response": resp,
                    }
                )

    with EVAL_FILE.open("w", encoding="utf-8") as f:
        for row in eval_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Created {TRAIN_FILE} ({len(train_rows)} validated rows)")
    print(f"Created {EVAL_FILE} ({len(eval_rows)} cross-lingual eval rows)")


if __name__ == "__main__":
    main()