"""
Simulated student finance data for the Blackbullion statistics project -- EXACT-AMOUNT ("unsanitised") version.

Writes one workbook with three linked sheets:

  Transactions          one row per student-week-category; exactly one of Inflow / Outflow is filled (whole GBP)
  Funding Applications  one row per application; a student who applies more than once appears more than once
  Student Details       one row per student

Time model
  The Blackbullion budgeting app launched in September 2023, so every student's data sit in a sub-window of
  the weeks 2023-09-04 .. 2026-10-12.  "Week" and "Year" are the ISO week / ISO year of that week's Monday.
  A student starts using the app mostly around the start of the academic year or of a term, and stops after
  ~60 days, a term, about a year, several years -- or uses it in separate bursts (gappy).  The calendar drives
  loan instalments (start of term), tuition, start-of-term spending and day-of-month bills (rent, utilities...).

Funding applications
  Exactly N_APPLICANTS distinct students apply; some apply again (>= 6 weeks later).  Applications only happen
  in weeks when the student is using the app, and are likelier for stressed students, overdrawn students,
  students spending more than they receive, and around end-of-term (and only rarely in the summer vacation).

The sanitised version, generate_sanitised_data.py, imports this module, re-uses the same simulation (same seed, same
underlying students) and replaces every exact amount with a range.

Run:  python simulate_unsanitised_data.py [--students 2000] [--applicants 200] [--seed 20261016]
                                         [--out-dir .] [--format xlsx|csv]
"""
import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261016
N_STUDENTS = 2_000        # simulated students (the real dataset will be closer to 20,000)
N_APPLICANTS = 200        # distinct students with at least one funding application
EXCEL_MAX_ROWS = 1_048_576
OUT_STEM = "unsanitised_simulated_data_v2"

APP_LAUNCH = date(2023, 9, 4)    # Monday of the launch week (September 2023)
DATA_END = date(2026, 10, 12)    # Monday of the last complete week (data are 'as at' 2026-10-19)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def gbp(x):
    """Whole pounds, at least GBP 1."""
    return np.maximum(1, np.rint(x)).astype(np.int64)


def lnorm(rng, med, sig, size=None):
    """Log-normal draw with the given median and sigma (size defaults to the shape of med / sig)."""
    if size is None:
        size = np.shape(med) or np.shape(sig) or None
    return med * np.exp(rng.normal(0.0, sig, size))


# ---------------------------------------------------------------- categories
CATEGORIES = """bank_fees_and_currency_exchange cash_withdrawals interest other_banking overdraft_fees
refunds_and_reversals unpaid_transactions buy_now_pay_later credit_cards debt_management loan_incoming
loan_repayment other_borrowing_and_loans student_loan vehicle_loan charity other_charity child_support
childcare childrens_expenses childrens_school_fees other_dependent_costs driving_lessons other_education
university_and_tuition books_and_reading cinema gaming leisure_and_amusement_activities other_entertainment
other_events sport_events theatre_concerts_and_tickets business_expenses financial_and_legal_expenses
other_expenses other_memberships_and_services postage_and_office_supplies bars_and_pubs coffee
eating_out_and_takeaways groceries other_eating_out other_food_and_drink speciality_food_and_drink
gambling_and_betting lotteries_and_sweepstakes other_gambling_and_lotteries beauty dental gym_and_fitness
healthcare optical other_health_and_personal_care pharmacies_and_health_products
sport_accessories_and_equipment furniture gardening home_maintenance household_goods laundry other_home pets
benefits child_support_income crypto_platform_incoming deposits employment_income investment_income
other_income pension_income rental_income business_insurance health_and_life_insurance home_insurance
other_insurance pet_insurance travel_insurance vehicle_insurance broadband digital_media_and_software mobile
other_media_and_telecoms tv_broadband_and_mobile tv_licence tv_streaming_services housing_deposits mortgage
other_mortgage_and_rent rent crypto_platform_outgoing investments other_pensions_savings_and_investments
pensions savings clothing_and_accessories department_stores electronics_appliances_and_technology
flowers_and_gifts general_online_shopping hobbies other_shopping smoking_and_vaping council_tax other_taxes
internal_transfers other_transfers shared_bills_and_expenses transfers_in transfers_out other_transport
parking_and_tolls petrol_and_vehicle_charging public_transport service_stations taxi vehicle vehicle_rental
flights_and_airport_expenses holiday_and_travel_expenses other_travel other_utilities utilities_energy
utilities_water_and_sewage waste_and_recycling""".split()
CAT_SET = set(CATEGORIES)
CAT_NAMES = np.array(sorted(CATEGORIES))                  # codes follow alphabetical order, so sorting codes sorts names
CAT_CODE = {c: i for i, c in enumerate(CAT_NAMES)}

# ------------------------------------------------------- universities / courses
UNIS = ["Bristol", "Durham", "Oxford", "Cambridge", "Manchester", "Leeds", "Edinburgh", "Glasgow", "Birmingham",
        "Warwick", "Nottingham", "Sheffield", "Southampton", "Exeter", "Newcastle", "Liverpool",
        "King's College London", "UCL", "Imperial College London", "Cardiff", "York", "Bath", "Lancaster",
        "Loughborough", "Leicester", "Sussex", "Queen Mary", "Kent", "Aberdeen", "Swansea"]
UNI_W = np.array([4, 3, 3, 3, 5, 4, 4, 3, 4, 3, 4, 3, 3, 3, 3, 3, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 3, 2, 2, 2], float)
COURSES = ["Maths", "English", "Computer Science", "Physics", "Chemistry", "Biology", "Economics", "Law",
           "Medicine", "Psychology", "History", "Politics", "Engineering", "Business Management", "Architecture",
           "Geography", "Philosophy", "Data Science", "Nursing", "Sociology", "Accounting and Finance",
           "Modern Languages", "Art and Design", "Pharmacy"]
COURSE_W = np.array([3, 3, 5, 2, 2, 3, 4, 4, 3, 4, 2, 2, 5, 5, 1.5, 2, 1.5, 3, 3, 2, 3, 1.5, 1.5, 1.5], float)
BASE_COURSE_LEN = {"Medicine": 5, "Architecture": 5, "Pharmacy": 4, "Engineering": 4, "Modern Languages": 4}  # else 3

# ------------------------------------------------------------ transactions spec
# (category, who, weekly prob, median GBP, lognormal sigma, kind)   all outflows
VAR = [
 ('groceries','all',.93,30,.45,'ess'), ('eating_out_and_takeaways','all',.75,14,.5,'disc'),
 ('coffee','all',.5,4.5,.35,'disc'), ('bars_and_pubs','all',.5,22,.5,'disc'),
 ('other_eating_out','all',.05,12,.5,'disc'), ('other_food_and_drink','all',.06,10,.5,'disc'),
 ('speciality_food_and_drink','all',.05,14,.5,'disc'), ('public_transport','all',.5,11,.5,'ess'),
 ('taxi','all',.22,11,.5,'disc'), ('other_transport','all',.03,12,.5,'disc'),
 ('parking_and_tolls','car',.15,6,.4,'ess'), ('petrol_and_vehicle_charging','car',.45,40,.35,'ess'),
 ('service_stations','car',.1,9,.4,'disc'), ('vehicle','car',.05,80,.8,'ess'),
 ('vehicle_rental','all',.01,60,.5,'disc'), ('driving_lessons','young',.04,32,.3,'disc'),
 ('laundry','all',.3,6,.35,'ess'), ('beauty','all',.15,14,.5,'disc'), ('dental','all',.015,45,.6,'ess'),
 ('healthcare','all',.02,30,.7,'ess'), ('optical','all',.008,70,.5,'ess'),
 ('other_health_and_personal_care','all',.05,10,.5,'disc'),
 ('pharmacies_and_health_products','all',.2,8,.5,'ess'),
 ('sport_accessories_and_equipment','all',.04,30,.6,'disc'),
 ('clothing_and_accessories','all',.22,28,.6,'disc'), ('department_stores','all',.06,25,.6,'disc'),
 ('electronics_appliances_and_technology','all',.035,90,.8,'disc'),
 ('flowers_and_gifts','all',.05,20,.5,'disc'), ('general_online_shopping','all',.28,20,.7,'disc'),
 ('hobbies','all',.1,18,.6,'disc'), ('other_shopping','all',.08,15,.7,'disc'),
 ('smoking_and_vaping','smoker',.85,14,.3,'ess'), ('furniture','all',.01,70,.7,'disc'),
 ('gardening','all',.005,15,.5,'disc'), ('home_maintenance','all',.01,30,.7,'ess'),
 ('household_goods','all',.12,12,.5,'ess'), ('other_home','all',.04,12,.5,'ess'),
 ('pets','pet',.35,12,.5,'ess'), ('books_and_reading','all',.08,20,.5,'disc'),
 ('cinema','all',.06,10,.3,'disc'), ('gaming','all',.1,12,.6,'disc'),
 ('leisure_and_amusement_activities','all',.08,15,.5,'disc'), ('other_entertainment','all',.04,12,.5,'disc'),
 ('other_events','all',.03,18,.5,'disc'), ('sport_events','all',.015,25,.5,'disc'),
 ('theatre_concerts_and_tickets','all',.035,38,.5,'disc'), ('charity','all',.03,5,.5,'disc'),
 ('other_charity','all',.01,5,.5,'disc'), ('other_education','all',.02,20,.6,'ess'),
 ('postage_and_office_supplies','all',.05,7,.5,'ess'), ('business_expenses','all',.01,25,.7,'ess'),
 ('financial_and_legal_expenses','all',.005,40,.7,'ess'), ('other_expenses','all',.03,12,.6,'disc'),
 ('other_memberships_and_services','all',.03,10,.5,'disc'), ('other_banking','all',.01,5,.5,'ess'),
 ('transfers_out','all',.12,40,.8,'disc'), ('other_taxes','all',.004,40,.5,'ess'),
 ('other_utilities','all',.02,15,.5,'ess'), ('other_media_and_telecoms','all',.02,10,.5,'ess'),
 ('lotteries_and_sweepstakes','all',.02,3,.3,'disc'), ('holiday_and_travel_expenses','all',.02,70,.7,'disc'),
 ('other_travel','all',.01,30,.7,'disc'), ('travel_insurance','all',.02,25,.4,'ess'),
 ('business_insurance','all',.002,20,.4,'ess'), ('other_insurance','all',.01,15,.5,'ess'),
 ('childcare','child',.55,85,.4,'ess'), ('childrens_expenses','child',.5,25,.5,'ess'),
 ('childrens_school_fees','child',.03,150,.5,'ess'), ('other_dependent_costs','child',.1,20,.5,'ess'),
 ('child_support','child',.03,60,.4,'ess'), ('investments','all',.015,50,.8,'disc'),
 ('crypto_platform_outgoing','all',.01,30,.8,'disc'),
 ('other_pensions_savings_and_investments','all',.005,30,.6,'disc'),
 ('housing_deposits','all',.004,600,.5,'ess'), ('other_mortgage_and_rent','all',.01,30,.6,'ess'),
 ('shared_bills_and_expenses','all',.18,25,.6,'ess'),
]
# inflows: (category, who, prob, median, sigma)
INFLOW_VAR = [
 ('refunds_and_reversals','all',.06,18,.6), ('interest','all',.08,1,.5), ('other_income','all',.06,25,.7),
 ('investment_income','all',.01,10,.7), ('crypto_platform_incoming','all',.005,40,.8),
 ('child_support_income','child',.04,60,.4), ('deposits','all',.004,500,.4),
]
# monthly bills: (category, P(have) young, P(have) older, GBP per month) -- paid on a fixed day of the month
MONTHLY = [
 ('mobile',.85,.9,15), ('tv_streaming_services',.6,.5,10), ('digital_media_and_software',.35,.3,9),
 ('gym_and_fitness',.3,.15,25), ('broadband',.3,.85,26), ('utilities_energy',.25,.9,55),
 ('utilities_water_and_sewage',.1,.8,22), ('tv_licence',.1,.5,14), ('health_and_life_insurance',.05,.3,20),
 ('tv_broadband_and_mobile',.08,.1,40), ('waste_and_recycling',.0,.2,12),
]
RENT_BASE = np.array([430, 600, 850])      # rule: rent depends on income level (0 low, 1 mid, 2 high)
LOAN_BASE = np.array([4400, 3800, 3100])   # maintenance-loan instalment (one per term) by income level
BAL_BASE = np.array([120, 350, 800])       # balance when a burst of app use starts
IM = np.array([.85, 1.0, 1.2])             # income-level spending scale

# --------------------------------------------------------------------- calendar
N_WEEKS = (DATA_END - APP_LAUNCH).days // 7 + 1
MONDAYS = [APP_LAUNCH + timedelta(weeks=k) for k in range(N_WEEKS)]
WEEK_YEAR = np.array([m.isocalendar()[0] for m in MONDAYS])
WEEK_NO = np.array([m.isocalendar()[1] for m in MONDAYS])


def monday_on_or_after(d):
    return d + timedelta(days=-d.weekday() % 7)


def week_index(d):
    """Index of the week (0 = launch week) that contains date d; negative before launch."""
    return (d - APP_LAUNCH).days // 7


# terms: (kind, first Monday, last day, academic year that began the previous September)
TERMS = []
for _ay in range(2022, 2027):
    TERMS += [("autumn", monday_on_or_after(date(_ay, 9, 24)), date(_ay, 12, 15), _ay),
              ("spring", monday_on_or_after(date(_ay + 1, 1, 8)), date(_ay + 1, 3, 22), _ay),
              ("summer", monday_on_or_after(date(_ay + 1, 4, 15)), date(_ay + 1, 6, 14), _ay)]
IS_TERM_START = np.zeros(N_WEEKS, bool)
IN_TERM = np.zeros(N_WEEKS, bool)
for _kind, _s, _e, _ay in TERMS:
    _k = week_index(_s)
    if 0 <= _k < N_WEEKS:
        IS_TERM_START[_k] = True
    for _t in range(max(_k, 0), N_WEEKS):
        if MONDAYS[_t] > _e:
            break
        IN_TERM[_t] = True
_starts = sorted(week_index(s) for _, s, _, _ in TERMS)
TERM_WK = np.array([t - max(k for k in _starts if k <= t) for t in range(N_WEEKS)])   # weeks since term start
VAC = np.array([(6, 15) <= (m.month, m.day) < (9, 24) for m in MONDAYS])               # summer vacation
DOM = np.zeros((N_WEEKS, 32), bool)       # DOM[t, d] -> day-of-month d falls inside week t
for _t, _m in enumerate(MONDAYS):
    for _d in range(7):
        DOM[_t, (_m + timedelta(days=_d)).day] = True


def seasonal_weight(week_no):
    """Relative odds of applying for funds by ISO week (carried over from v1)."""
    w = 0.15 if 25 <= week_no <= 37 else 1.0                          # summer vacation
    if week_no in (10, 11, 12, 22, 23, 24, 48, 49, 50, 51):          # end-of-term squeeze
        w *= 2.0
    return w


LOG_SEASON = np.log([seasonal_weight(w) for w in WEEK_NO])

# when students start using the app: mostly the first weeks of a term, mainly the autumn term
TERM_KIND_W = {"autumn": 0.60, "spring": 0.22, "summer": 0.08}
YEAR_W = {2022: 0.0, 2023: 0.75, 2024: 1.0, 2025: 1.25, 2026: 0.3}      # user base grows; 2026 cohort has barely begun
OFFSET_P = (0.45, 0.30, 0.15, 0.10)                                      # term-start week, +1, +2, +3
_cluster = np.zeros(N_WEEKS)
for _kind, _s, _e, _ay in TERMS:
    for _o, _p in enumerate(OFFSET_P):
        _k = week_index(_s) + _o
        if 0 <= _k < N_WEEKS:
            _cluster[_k] += TERM_KIND_W[_kind] * YEAR_W[_ay] * _p
_cluster[:3] += 0.06 * _cluster.sum() / 3                               # launch weeks before the autumn term
ADOPT_P = 0.8 * _cluster / _cluster.sum() + 0.2 * IN_TERM / IN_TERM.sum()   # 20%: any term-time week
ADOPT_P /= ADOPT_P.sum()


# ------------------------------------------------------------------- students
# Two kinds of student trait, drawn in two steps:
#   OBSERVED (profile) traits -- drawn here AND written to the output tables, as Blackbullion's real data holds them
#       Student UUID, University, Course, Student Type (intl), Course Intensity (pt)
#   HIDDEN traits -- drawn from the profile, drive behaviour in the simulation, but are never written to any table
#       older, income level, stress score / band, child, mortgage, car, vehicle loan, pet, smoker, gambler,
#       pension, rental income, benefits   (job, loan, family funding etc. follow in draw_finances)
def draw_profile(rng, n):
    """OBSERVED traits: the profile fields that appear in Student Details.  Draw order is fixed (reproducible seeds)."""
    p = {}
    p["uid"] = np.sort(rng.choice(19_000_000, n, replace=False) + 1_000_000)               # student IDs
    p["uni"] = rng.choice(len(UNIS), n, p=UNI_W / UNI_W.sum())                              # index into UNIS
    p["course"] = rng.choice(len(COURSES), n, p=COURSE_W / COURSE_W.sum())                  # index into COURSES
    p["intl"] = rng.random(n) < 0.24                                 # Student Type: 24% international
    p["pt"] = rng.random(n) < 0.19                                   # Course Intensity: 19% part-time
    return p


def draw_hidden_traits(rng, profile, n):
    """HIDDEN traits that drive behaviour (v1 rules, unchanged).  Built from the observed profile (intl, pt)."""
    intl, pt = profile["intl"], profile["pt"]
    h = {}
    h["older"] = older = rng.random(n) < np.where(pt, 0.70, 0.06)    # part-time students are older
    u = rng.random(n)
    h["income"] = np.where(pt, (u > 0.20).astype(int) + (u > 0.65),
                           (u > 0.30).astype(int) + (u > 0.80))      # 0 low, 1 mid, 2 high
    # hidden financial stress score: 70% low / 20% medium / 10% high
    z = -0.7 * h["income"] + 0.25 * intl + rng.normal(0, 1, n)
    pct = (z.argsort().argsort() + 0.5) / n
    h["stress"] = np.where(pct < 0.70, pct / 0.70 * 0.33,
                  np.where(pct < 0.90, 0.33 + (pct - 0.70) / 0.20 * 0.33, 0.66 + (pct - 0.90) / 0.10 * 0.34))
    h["band"] = np.where(pct < 0.70, "low", np.where(pct < 0.90, "medium", "high"))
    h["child"] = rng.random(n) < np.where(older, 0.35, 0.01)
    h["mortgage"] = rng.random(n) < np.where(older, 0.22, 0.005)
    h["car"] = rng.random(n) < np.where(older, 0.35, 0.05)
    h["veh_loan"] = h["car"] & older & (rng.random(n) < 0.30)
    h["pet"] = rng.random(n) < 0.08
    h["smoker"] = rng.random(n) < 0.08
    h["gambler"] = rng.random(n) < (0.02 + 0.10 * h["stress"])       # ~5% overall, tilted to stress
    h["pension"] = older & pt & (rng.random(n) < 0.15)
    h["rental"] = older & (rng.random(n) < 0.05)
    h["benefit"] = rng.random(n) < np.where(intl, 0.02, 0.15)
    return h


def course_lengths(rng, courses, pt):
    """Years the course lasts: 3 (4-5 for some subjects, +1 for a placement year); part-time takes twice as long."""
    base = np.array([BASE_COURSE_LEN.get(c, 3) for c in courses])
    length = base + ((~pt) & (base <= 4) & (rng.random(len(base)) < 0.2))
    return np.where(pt, np.minimum(6, 2 * length), length)


# ------------------------------------------------------------------ usage windows
USAGE_KINDS = ["short", "term", "year", "multi", "gappy"]
USAGE_P = np.array([.27, .17, .17, .15, .24])
YEAR_OF_STUDY_P = np.array([.55, .22, .14, .06, .03])      # year of study in which a student starts using the app


def usage_windows(rng, n, length):
    """When each student uses the app (weekly resolution, right-censored at the data end and the course end).

    Returns active[n, N_WEEKS], seg_start[n, N_WEEKS] (first week of each burst), usage kind, Course Start Year.
    """
    active = np.zeros((n, N_WEEKS), bool)
    seg_start = np.zeros((n, N_WEEKS), bool)
    t0 = rng.choice(N_WEEKS, n, p=ADOPT_P)                                       # first week of use
    ay0 = np.array([MONDAYS[t].year if MONDAYS[t].month >= 8 else MONDAYS[t].year - 1 for t in t0])
    kmax = np.minimum(np.minimum(length - 1, ay0 - 2019), len(YEAR_OF_STUDY_P) - 1)
    cum = np.cumsum(YEAR_OF_STUDY_P)
    k = (rng.random(n)[:, None] * cum[kmax][:, None] > cum[None, :]).sum(1)      # truncated year-of-study draw
    start_year = ay0 - k
    last = np.minimum([week_index(date(int(sy) + int(L), 6, 30)) for sy, L in zip(start_year, length)], N_WEEKS - 1)
    kind = rng.choice(len(USAGE_KINDS), n, p=USAGE_P)
    for i in range(n):
        a, name = int(t0[i]), USAGE_KINDS[kind[i]]
        if name == "short":                                   # about 60 days
            segs = [(a, a + int(rng.integers(8, 11)) - 1)]
        elif name == "term":
            segs = [(a, a + int(rng.integers(10, 15)) - 1)]
        elif name == "year":
            segs = [(a, a + int(rng.integers(34, 47)) - 1)]
        elif name == "multi":                                 # until graduation or the data end, whichever is first
            segs = [(a, a + int(rng.integers(70, 190)) - 1)]
        else:                                                 # gappy: separate bursts with gaps in between
            segs, s = [], a
            for _ in range(int(rng.integers(2, 5))):
                e = s + int(rng.integers(4, 21)) - 1
                segs.append((s, e))
                s = e + 1 + int(rng.integers(3, 31))
        for s, e in segs:
            e = min(e, int(last[i]))
            if s <= e:
                active[i, s:e + 1] = True
                seg_start[i, s] = True
    return active, seg_start, np.array(USAGE_KINDS)[kind], start_year.astype(int)


# --------------------------------------------------------------- fixed finances
RENT_DAY_P = np.full(28, 0.50 / 23)
RENT_DAY_P[0], RENT_DAY_P[24:28] = 0.30, 0.05            # rent mostly due on the 1st or around the 25th-28th
BILL_NAMES = [m[0] for m in MONTHLY] + ['council_tax', 'home_insurance', 'pet_insurance', 'vehicle_insurance',
                                         'vehicle_loan', 'loan_repayment', 'pensions']
INBILL_NAMES = ['pension_income', 'rental_income']


def draw_finances(rng, h, n):
    """Per-student fixed amounts, pay days and who has which bill."""
    inc, s, intl, older = h["income"], h["stress"], h["intl"], h["older"]
    P = {}
    P["job"] = rng.random(n) < np.where(h["pt"], 0.85, 0.55)
    P["job_base"] = np.where(h["pt"], 150, 60)                       # rule: part-time students earn more
    P["summer_job"] = ~P["job"] & (rng.random(n) < 0.35)             # no term-time job, but works in the vacation
    P["loan"] = rng.random(n) < np.where(intl, 0.10, 0.90)           # rule: domestic students more likely
    P["loan_amt"] = gbp(LOAN_BASE[inc] + rng.normal(0, 150, n))
    P["loan_lag"] = rng.integers(0, 2, n)                            # instalment lands in the term-start week or the next
    P["tuition_amt"] = gbp(np.clip(lnorm(rng, 3200, .25, n), 1500, 6000))
    P["pays_tuition"] = intl.copy()                                  # every international student pays fees
    P["tuition_lag"] = rng.integers(0, 3, n)
    P["topup_day"] = rng.integers(1, 29, n)
    P["rent_amt"] = gbp(RENT_BASE[inc] * lnorm(rng, 1, .08, n))      # rule: rent depends on income level
    P["mort_amt"] = gbp(lnorm(rng, RENT_BASE[inc] * 1.3, .1, n))
    P["rent_day"] = rng.choice(np.arange(1, 29), n, p=RENT_DAY_P)
    P["rent_term_only"] = ~h["mortgage"] & (rng.random(n) < 0.45)    # 10-month tenancies: no rent in the vacation
    P["benefit_amt"] = gbp(lnorm(rng, 55, .15, n))
    has, amt = [], []
    for _, py, po, a in MONTHLY:
        has.append(rng.random(n) < np.where(older, po, py))
        amt.append(lnorm(rng, a, .15, n))
    for mask, a, sg in ((h["mortgage"], 130, .1), (h["mortgage"], 22, .15), (h["pet"] & (rng.random(n) < .4), 12, .15),
                        (h["car"], 60, .2), (h["veh_loan"], 190, .2), (older & (rng.random(n) < .15), 70, .3),
                        (older & P["job"] & (rng.random(n) < .3), 85, .3)):
        has.append(mask)
        amt.append(lnorm(rng, a, sg, n))
    P["bill_has"], P["bill_amt"] = np.column_stack(has), gbp(np.column_stack(amt))
    P["bill_day"] = rng.integers(1, 29, (n, len(BILL_NAMES)))
    P["inbill_has"] = np.column_stack([h["pension"], h["rental"]])
    P["inbill_amt"] = gbp(np.column_stack([lnorm(rng, 220, .2, n), lnorm(rng, 380, .2, n)]))
    P["inbill_day"] = rng.integers(1, 29, (n, 2))
    who = {'all': np.ones(n, bool), 'car': h["car"], 'pet': h["pet"], 'smoker': h["smoker"],
           'child': h["child"], 'young': ~older}
    P["app"] = np.column_stack([who[v[1]] for v in VAR])             # who buys which variable-spend category
    P["app_in"] = np.column_stack([who[v[1]] for v in INFLOW_VAR])

    # family / sponsor support: a monthly top-up covering part of the gap between expected spending and income
    mean_spend = np.array([v[2] * v[3] * np.exp(v[4] ** 2 / 2) for v in VAR])
    disc = np.array([v[5] == 'disc' for v in VAR])
    exp_var = IM[inc] * (P["app"][:, ~disc] @ mean_spend[~disc] + P["app"][:, disc] @ mean_spend[disc])
    exp_rent = np.where(h["mortgage"], P["mort_amt"], P["rent_amt"]) * 12 / 52 * np.where(P["rent_term_only"], .83, 1.)
    exp_bills = (P["bill_has"] * P["bill_amt"]).sum(1) * 12 / 52
    exp_other = np.where(intl, 55.0, 30.0)                           # cash, cards, bank fees, flights ...: not in the lists above
    fee = P["tuition_amt"] * 2 / 52                                  # fees fall due twice a year
    exp_fee_in = np.where(P["pays_tuition"], fee, 0.0)
    exp_in = (P["loan"] * P["loan_amt"] * 3 / 52 + P["job"] * 0.9 * P["job_base"] * (1 + 0.5 * s) * 1.05
              + h["benefit"] * P["benefit_amt"] + (P["inbill_has"] * P["inbill_amt"]).sum(1) * 12 / 52 + exp_fee_in)
    gap = np.maximum(0.0, exp_var + exp_rent + exp_bills + exp_other + P["pays_tuition"] * fee - exp_in)
    cover = np.where(intl, 0.8, np.array([0.7, 0.95, 1.05])[inc]) * (1 - 0.5 * s)
    monthly = gap * cover * 52 / 12
    P["support_amt"] = np.where(monthly >= 5, gbp(monthly * lnorm(rng, 1.0, 0.15, n)), 0)
    return P



# ------------------------------------------------------- weekly transactions: setup
IN, OUT = 0, 1
K = CAT_CODE
assert {v[0] for v in VAR} | {v[0] for v in INFLOW_VAR} | set(BILL_NAMES) | set(INBILL_NAMES) <= CAT_SET

LOAN_MULT = np.array([1.0, 0.9, 1.1])        # loan instalment at the start of the autumn / spring / summer term
TERM_KIND_AT = np.full(N_WEEKS, -1)          # 0 / 1 / 2 on the Monday a term starts, else -1
for _kind, _s, _e, _ay in TERMS:
    if 0 <= week_index(_s) < N_WEEKS:
        TERM_KIND_AT[week_index(_s)] = ("autumn", "spring", "summer").index(_kind)
LOAN_MULT_AT = np.where(TERM_KIND_AT >= 0, LOAN_MULT[np.maximum(TERM_KIND_AT, 0)], 0.0)
TUITION_AT = np.isin(TERM_KIND_AT, (0, 1))   # international fees are due at the start of the autumn and spring terms

V_CAT = np.array([K[v[0]] for v in VAR])
V_P = np.array([v[2] for v in VAR])
V_MED = np.array([v[3] for v in VAR], float)
V_SIG = np.array([v[4] for v in VAR])
V_DISC = np.array([v[5] == 'disc' for v in VAR])
V_BOOKS = np.array([v[0] == 'books_and_reading' for v in VAR])
I_CAT = np.array([K[v[0]] for v in INFLOW_VAR])
I_P = np.array([v[2] for v in INFLOW_VAR])
I_MED = np.array([v[3] for v in INFLOW_VAR], float)
I_SIG = np.array([v[4] for v in INFLOW_VAR])
B_CAT = [K[b] for b in BILL_NAMES]
IB_CAT = [K[b] for b in INBILL_NAMES]
SWEEP_CATS, SWEEP_P = np.array([K['savings'], K['investments']]), [.78, .22]


def shifted(arr, t, lag):
    """arr[t - lag] for an array of lags (0 where that is before the first week)."""
    k = t - lag
    return np.where(k >= 0, arr[np.maximum(k, 0)], 0)


# ------------------------------------------------------------- weekly transactions
def simulate_weeks(rng, h, P, active, seg_start):
    """Run the calendar week by week for every student at once.

    Returns the transactions (one entry per student-week-category-side, whole GBP) and the weekly histories that the
    funding-application model needs (money in / out, overdraft-fee and unpaid-transaction flags, balance).
    """
    n = active.shape[0]
    bal = np.zeros(n)
    ev = {k: [] for k in ("stu", "wk", "cat", "side", "amt")}
    hist = {"in": np.zeros((n, N_WEEKS)), "out": np.zeros((n, N_WEEKS)), "od": np.zeros((n, N_WEEKS), bool),
            "unp": np.zeros((n, N_WEEKS), bool), "bal": np.full((n, N_WEEKS), np.nan, np.float32)}

    for t in range(N_WEEKS):
        idx = np.flatnonzero(active[:, t])                  # students using the app this week
        m = idx.size
        if m == 0:
            continue
        s, inc, older = h["stress"][idx], h["income"][idx], h["older"][idx]
        intl = h["intl"][idx]
        new = idx[seg_start[idx, t]]
        bal[new] = BAL_BASE[h["income"][new]] * lnorm(rng, 1.0, 0.4, new.size)      # balance when a burst of use starts
        b = bal[idx]                                        # running balance, updated by every transaction
        w_in, w_out = np.zeros(m), np.zeros(m)
        od, unp = np.zeros(m, bool), np.zeros(m, bool)
        vac = bool(VAC[t])

        def put(sel, cat, side, amt, track=True):
            """Record one transaction for each student in sel (positions among this week's active students)."""
            if sel.size == 0:
                return
            amt = np.broadcast_to(amt, sel.shape).astype(np.int64)
            ev["stu"].append(idx[sel].astype(np.int32))
            ev["wk"].append(np.full(sel.size, t, np.int32))
            ev["cat"].append(np.broadcast_to(cat, sel.shape).astype(np.int16))
            ev["side"].append(np.full(sel.size, side, np.int8))
            ev["amt"].append(amt.astype(np.int32))
            tot = np.bincount(sel, weights=amt, minlength=m)
            b[:] += tot if side == IN else -tot
            if track:                                       # balancing transfers stay out of the weekly totals
                (w_in if side == IN else w_out)[:] += tot

        # ---- balancing transfers: family help when badly overdrawn, surplus swept into savings / investments
        sel = np.flatnonzero((b < -150) & (rng.random(m) < 0.05 + 0.25 * (1 - s)))
        put(sel, K['transfers_in'], IN, gbp(-b[sel] * rng.uniform(0.6, 1.4, sel.size)), track=False)
        sel = np.flatnonzero((b > 2500) & (rng.random(m) < 0.15))
        put(sel, rng.choice(SWEEP_CATS, sel.size, p=SWEEP_P), OUT,
            gbp((b[sel] - 2000) * rng.uniform(0.3, 0.7, sel.size)), track=False)

        # ---- inflows
        mult = shifted(LOAN_MULT_AT, t, P["loan_lag"][idx])         # loan instalment: term-start week, or the week after
        sel = np.flatnonzero(P["loan"][idx] & (mult > 0))
        put(sel, K['student_loan'], IN, gbp(P["loan_amt"][idx[sel]] * mult[sel]))

        works = P["job"][idx] | (vac & P["summer_job"][idx])      # a term-time job, or a summer job
        sel = np.flatnonzero(works & (rng.random(m) < 0.9))
        put(sel, K['employment_income'], IN,                      # stressed students work more; more hours in the vacation
            gbp(lnorm(rng, P["job_base"][idx[sel]] * (1 + 0.5 * s[sel]), 0.3) * (1.6 if vac else 1.0)))
        sel = np.flatnonzero(h["benefit"][idx])
        put(sel, K['benefits'], IN, P["benefit_amt"][idx[sel]])

        fee_week = shifted(TUITION_AT, t, P["tuition_lag"][idx]).astype(bool)
        sel = np.flatnonzero(intl & P["pays_tuition"][idx] & fee_week)       # international fees, matched by a transfer in
        fee = P["tuition_amt"][idx[sel]]
        put(sel, K['transfers_in'], IN, fee)                                 # family sends the fee, the student pays it
        put(sel, K['university_and_tuition'], OUT, fee)

        sel = np.flatnonzero((P["support_amt"][idx] > 0) & DOM[t, P["topup_day"][idx]] & (rng.random(m) < 0.9))
        put(sel, K['transfers_in'], IN, gbp(P["support_amt"][idx[sel]] * lnorm(rng, 1.0, 0.1, sel.size)))
        sel = np.flatnonzero(rng.random(m) < np.where(intl, 0.04, 0.12))      # one-off gifts
        put(sel, K['transfers_in'], IN, gbp(lnorm(rng, np.where(intl[sel], 80, 60), 0.5)))
        for j, cat in enumerate(IB_CAT):                                      # monthly pension / rental income
            sel = np.flatnonzero(P["inbill_has"][idx, j] & DOM[t, P["inbill_day"][idx, j]])
            put(sel, cat, IN, P["inbill_amt"][idx[sel], j])
        ii, jj = np.nonzero((rng.random((m, len(I_P))) < I_P) & P["app_in"][idx])
        put(ii, I_CAT[jj], IN, gbp(I_MED[jj] * np.exp(rng.normal(0.0, I_SIG[jj]))))
        sel = np.flatnonzero(rng.random(m) < 0.012)
        put(sel, K['savings'], IN, gbp(lnorm(rng, 40, 0.6, sel.size)))
        sel = np.flatnonzero(rng.random(m) < 0.003 + 0.03 * s)
        put(sel, K['loan_incoming'], IN, gbp(lnorm(rng, 150, 0.6, sel.size)))

        # ---- fixed outflows
        due = DOM[t, P["rent_day"][idx]] & ~(vac & P["rent_term_only"][idx])      # term-time tenancies: no rent in the vacation
        mort = h["mortgage"][idx]
        sel = np.flatnonzero(due & mort)
        put(sel, K['mortgage'], OUT, P["mort_amt"][idx[sel]])
        sel = np.flatnonzero(due & ~mort)
        put(sel, K['rent'], OUT, P["rent_amt"][idx[sel]])
        # domestic tuition fees are paid straight to the university (by the Student Loans Company or by parents): not in the data
        for j, cat in enumerate(B_CAT):                                           # monthly bills, on their day of the month
            sel = np.flatnonzero(P["bill_has"][idx, j] & DOM[t, P["bill_day"][idx, j]])
            put(sel, cat, OUT, P["bill_amt"][idx[sel], j])

        # ---- variable spending (broke students cut back; stressed students spend a larger share of what they have)
        thr = np.clip((b + 150) / 350, 0.3, 1.0)
        spike = 1 + 0.35 * max(0.0, 1 - TERM_WK[t] / 3)                # loan-day spike in the first weeks of term
        scale = 0.85 + 0.45 * s
        p_mat = np.tile(V_P, (m, 1))
        if TERM_WK[t] < 3:
            p_mat[:, V_BOOKS] *= 3                                      # textbooks at the start of term
        p_mat = np.where(V_DISC, np.minimum(0.98, p_mat * (0.6 + 0.4 * thr)[:, None]), p_mat)
        ii, jj = np.nonzero((rng.random(p_mat.shape) < p_mat) & P["app"][idx])
        amt = V_MED[jj] * np.exp(rng.normal(0.0, V_SIG[jj])) * IM[inc[ii]]
        amt = np.where(V_DISC[jj], amt * scale[ii] * thr[ii] * spike * (0.85 if vac else 1.0), amt)
        put(ii, V_CAT[jj], OUT, gbp(amt))
        sel = np.flatnonzero(rng.random(m) < 0.07 * (1 - s))             # stressed students save less
        put(sel, K['savings'], OUT, gbp(lnorm(rng, 40, 0.6, sel.size) * thr[sel]))

        # ---- bank fees and flights (more for international students; more flying in the vacation)
        sel = np.flatnonzero(rng.random(m) < np.where(intl, 0.25, 0.015))
        put(sel, K['bank_fees_and_currency_exchange'], OUT,
            gbp(lnorm(rng, np.where(intl[sel], 8, 5), np.where(intl[sel], 0.8, 0.6))))
        sel = np.flatnonzero(rng.random(m) < np.where(intl, 0.04, 0.012) * (2 if vac else 1))
        put(sel, K['flights_and_airport_expenses'], OUT, gbp(lnorm(rng, np.where(intl[sel], 320, 90), 0.5)))

        # ---- stress-driven behaviours (more likely when stress is high AND the balance is low)
        lowbal = np.where(b < 100, 2.0, 1.0)
        for cat, p, med, sig in (
                ('cash_withdrawals', (0.10 + 0.22 * s) * lowbal, 30, 0.5),
                ('buy_now_pay_later', (0.02 + 0.22 * s) * lowbal, 30, 0.5),
                ('unpaid_transactions', (0.01 + 0.12 * s) * lowbal * np.where(b < 0, 1.8, 1.0), 25, 0.5),
                ('credit_cards', 0.02 + 0.10 * s + 0.04 * older, 45, 0.6),
                ('debt_management', 0.003 + 0.04 * s, 40, 0.5),
                ('other_borrowing_and_loans', 0.002 + 0.02 * s, 40, 0.5)):
            sel = np.flatnonzero(rng.random(m) < p)
            put(sel, K[cat], OUT, gbp(lnorm(rng, med, sig, sel.size)))
            if cat == 'unpaid_transactions':
                unp[sel] = True

        # ---- gambling (a small group of students)
        gam = h["gambler"][idx]
        sel = np.flatnonzero(gam & (rng.random(m) < 0.55))
        put(sel, K['gambling_and_betting'], OUT, gbp(np.minimum(250, lnorm(rng, 15 * (1 + s[sel]), 0.8))))
        sel = np.flatnonzero(gam & (rng.random(m) < 0.07))
        put(sel, K['gambling_and_betting'], IN, gbp(np.minimum(600, lnorm(rng, 60, 0.9, sel.size))))
        sel = np.flatnonzero(gam & (rng.random(m) < 0.10))
        put(sel, K['other_gambling_and_lotteries'], OUT, gbp(lnorm(rng, 8, 0.5, sel.size)))

        # ---- overdraft fees
        sel = np.flatnonzero((b < 0) & (rng.random(m) < 0.5))
        put(sel, K['overdraft_fees'], OUT, gbp(lnorm(rng, 12, 0.4, sel.size)))
        od[sel] = True

        bal[idx] = b
        hist["in"][idx, t], hist["out"][idx, t] = w_in, w_out
        hist["od"][idx, t], hist["unp"][idx, t], hist["bal"][idx, t] = od, unp, b

    return merge_events(ev), hist


def merge_events(ev):
    """Add up repeated (student, week, category, side) events; return arrays sorted by that key."""
    stu, wk, cat, side, amt = (np.concatenate(ev[k]) for k in ("stu", "wk", "cat", "side", "amt"))
    n_cat = len(CAT_NAMES)
    key = ((stu.astype(np.int64) * N_WEEKS + wk) * n_cat + cat) * 2 + side      # students, weeks, categories, side in order
    order = np.argsort(key, kind="stable")
    key, amt = key[order], amt[order].astype(np.int64)
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    amt, key = np.add.reduceat(amt, first), key[first]
    side, key = key % 2, key // 2
    cat, key = key % n_cat, key // n_cat
    return key // N_WEEKS, key % N_WEEKS, cat, side, amt


def transactions_frame(uid, stu, wk, cat, side, amt):
    """Student UUID, Week, Year, Category, Inflow, Outflow -- exactly one of Inflow / Outflow is filled in per row."""
    amt = amt.astype(np.int64)
    return pd.DataFrame({"Student UUID": uid[stu], "Week": WEEK_NO[wk], "Year": WEEK_YEAR[wk],
                         "Category": CAT_NAMES[cat],
                         "Inflow": pd.arrays.IntegerArray(amt, side != IN),
                         "Outflow": pd.arrays.IntegerArray(amt, side != OUT)})


# ------------------------------------------------------------ funding applications
def bisect(f, target, lo, hi, steps=80):
    """x in [lo, hi] with f(x) = target, for an increasing f."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def trailing_sum(x, k):
    """For each week t, the sum of x over the k weeks before it (weeks t-k .. t-1)."""
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)      # c[:, j] = sum of x[:, :j]
    return c[:, :N_WEEKS] - c[:, np.maximum(np.arange(N_WEEKS) - k, 0)]


def hazard_logit(stress, hist, active):
    """Log-odds (before the intercept) of applying in each week, from what happened in the weeks before it.

    Stress, spending more than comes in (last 4 weeks), an overdraft fee or an unpaid transaction (last 2 weeks) and
    the time of year all raise the odds.  Only weeks in which the student is using the app and also used it the
    week before can see an application.
    """
    ratio = np.minimum(trailing_sum(hist["out"], 4) / np.maximum(trailing_sum(hist["in"], 4), 1.0), 3.0)
    x = (2.0 * stress[:, None] + 0.9 * np.clip(ratio - 1.0, -0.8, 1.5)
         + 0.9 * (trailing_sum(hist["od"], 2) > 0) + 0.9 * (trailing_sum(hist["unp"], 2) > 0) + LOG_SEASON)
    can_apply = np.zeros_like(active)
    can_apply[:, 1:] = active[:, 1:] & active[:, :-1]
    return x, can_apply


def week_probs(x, can_apply, a):
    return np.where(can_apply, np.minimum(expit(a + x), 1 - 1e-12), 0.0)


def ever_applies(p):
    """P(a student applies at least once) from their weekly probabilities p."""
    return -np.expm1(np.log1p(-p).sum(axis=1))


def calibrate_intercept(x, can_apply, k):
    """Intercept for which the expected number of students who ever apply is exactly k."""
    possible = int(can_apply.any(axis=1).sum())
    if k > possible:
        raise ValueError(f"{k} applicants requested but only {possible} students have a week in which they could apply")
    return bisect(lambda a: ever_applies(week_probs(x, can_apply, a)).sum(), k, -30.0, 15.0)


def pick_applicants(rng, pi, k, block=256, max_blocks=400):
    """Exactly k distinct students: independent Bernoulli(pi) draws, redrawn until the total is k."""
    for _ in range(max_blocks):
        draws = rng.random((block, pi.size)) < pi
        hit = np.flatnonzero(draws.sum(axis=1) == k)
        if hit.size:
            return np.flatnonzero(draws[hit[0]])
    raise RuntimeError(f"could not draw exactly {k} applicants in {block * max_blocks:,} tries")


def draw_applications(rng, stress, applicants, p):
    """Application weeks: a first one for each applicant, then possibly repeats.  p[j] = applicant j's weekly probs.

    The first week is drawn given that the student applies at all.  A repeat gets likelier with stress, less likely
    each time, and happens at least 6 weeks after the previous application.  Returns (student index, week index).
    """
    none_before = np.cumprod(1 - p, axis=1)
    first_p = p * np.concatenate([np.ones((p.shape[0], 1)), none_before[:, :-1]], axis=1)   # P(first application in week t)
    cdf = np.cumsum(first_p, axis=1)
    u = (1.0 - rng.random(p.shape[0])) * cdf[:, -1]
    first = (cdf < u[:, None]).sum(axis=1)
    stu, wk = list(applicants), [int(w) for w in first]
    for j, i in enumerate(applicants):
        prev, repeats = wk[j], 0
        while rng.random() < (0.08 + 0.24 * stress[i]) * 0.5 ** repeats:
            w = p[j].copy()
            w[:prev + 6] = 0.0
            if w.sum() <= 0.0:
                break
            prev = int(rng.choice(N_WEEKS, p=w / w.sum()))
            stu.append(i)
            wk.append(prev)
            repeats += 1
    return np.array(stu), np.array(wk)


def funding_frame(rng, uid, stress, stu, wk):
    """Funding Applications table: type of fund (60% hardship) and award (55% hardship / 35% other) by stress."""
    order = np.lexsort((stu, wk))                                  # chronological, ties by student
    stu, wk = stu[order], wk[order]
    prior = pd.Series(stu).groupby(stu).cumcount().to_numpy()      # earlier applications by the same student
    s = stress[stu]
    a = bisect(lambda a: np.clip(a + 0.4 * s, 0.05, 0.95).mean(), 0.60, -2.0, 2.0)
    hardship = rng.random(stu.size) < np.clip(a + 0.4 * s, 0.05, 0.95)
    score = 1.6 * (s - s.mean()) - 0.5 * prior                     # stressed students are awarded more; repeats less
    awarded = np.zeros(stu.size, bool)
    for group, target in ((hardship, 0.55), (~hardship, 0.35)):
        if group.any():
            b = bisect(lambda b: expit(b + score[group]).mean(), target, -20.0, 20.0)
            awarded[group] = rng.random(group.sum()) < expit(b + score[group])
    return pd.DataFrame({"Funding Application No.": np.arange(1, stu.size + 1), "Week": WEEK_NO[wk],
                         "Year": WEEK_YEAR[wk], "Type of Fund": np.where(hardship, "Hardship Fund", "Not Hardship Fund"),
                         "Was it Awarded": np.where(awarded, "Yes", "No"), "Student UUID": uid[stu]})


def simulate_applications(rng, uid, stress, active, hist, k):
    x, can_apply = hazard_logit(stress, hist, active)
    a = calibrate_intercept(x, can_apply, k)
    p = week_probs(x, can_apply, a)
    applicants = pick_applicants(rng, ever_applies(p), k)
    stu, wk = draw_applications(rng, stress, applicants, p[applicants])
    return funding_frame(rng, uid, stress, stu, wk)


# ------------------------------------------------------------------ the simulation
def simulate(n_students=N_STUDENTS, n_applicants=N_APPLICANTS, seed=SEED, verbose=True):
    """Simulate everything.  Returns the three tables plus the observed profile and hidden traits behind them (used for checking)."""
    def say(msg):
        if verbose:
            print(f"[{time.time() - tic:6.1f}s] {msg}", flush=True)

    tic = time.time()
    rng = np.random.default_rng(seed)
    profile = draw_profile(rng, n_students)                       # observed traits (written to Student Details)
    uid, uni, course = profile["uid"], profile["uni"], profile["course"]
    hidden = draw_hidden_traits(rng, profile, n_students)         # hidden traits (simulation only)
    h = {**profile, **hidden}                                     # the rest of the simulation reads both from h
    length = course_lengths(rng, np.array(COURSES)[course], h["pt"])
    active, seg_start, kind, start_year = usage_windows(rng, n_students, length)
    P = draw_finances(rng, h, n_students)
    say(f"{n_students:,} students drawn; {int(active.sum()):,} student-weeks of app use")
    (stu, wk, cat, side, amt), hist = simulate_weeks(rng, h, P, active, seg_start)
    transactions = transactions_frame(uid, stu, wk, cat, side, amt)
    say(f"{len(transactions):,} transactions")
    funding = simulate_applications(rng, uid, h["stress"], active, hist, n_applicants)
    say(f"{len(funding):,} funding applications from {funding['Student UUID'].nunique():,} students")
    students = pd.DataFrame({"Student UUID": uid, "University": np.array(UNIS)[uni], "Course": np.array(COURSES)[course],
                             "Course Intensity": np.where(h["pt"], "Part Time", "Full Time"),
                             "Course Start Year": start_year, "Student Type": np.where(h["intl"], "International", "UK")})
    return {"transactions": transactions, "funding": funding, "students": students, "uid": uid, "profile": profile, "hidden": hidden,
            "finances": P, "active": active, "seg_start": seg_start, "usage": kind, "hist": hist}


# --------------------------------------------------------------------- writing
def column_width(name, values):
    """Excel column width: fits the header and, for text columns, the longest value."""
    longest = len(name)
    if values.dtype == object or pd.api.types.is_string_dtype(values):
        lengths = values.dropna().astype(str).str.len()
        if len(lengths):
            longest = max(longest, int(lengths.max()))
    return min(max(longest, 10) + 2, 45)


def write_xlsx(path, tables, money_cols=()):
    """One sheet per table (header row, frozen, filterable); money_cols are shown as GBP amounts."""
    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path), {"constant_memory": True})
    bold, money = wb.add_format({"bold": True}), wb.add_format({"num_format": "£#,##0"})
    for name, df in tables.items():
        ws = wb.add_worksheet(name)
        ws.write_row(0, 0, list(df.columns), bold)
        for j, col in enumerate(df.columns):
            ws.set_column(j, j, column_width(col, df[col]), money if col in money_cols else None)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(df), len(df.columns) - 1)
        cols = [df[c].to_numpy(dtype=object, na_value=None).tolist() for c in df.columns]
        for r, row in enumerate(zip(*cols), start=1):
            ws.write_row(r, 0, row)
    wb.close()


def save(tables, out_dir, stem, fmt="xlsx", money_cols=()):
    """Write the tables as one workbook -- or as CSV files if asked, or if a sheet would not fit in Excel."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    too_long = [name for name, df in tables.items() if len(df) > EXCEL_MAX_ROWS - 1]
    if fmt == "xlsx" and too_long:
        print(f"WARNING: {', '.join(too_long)} would not fit on an Excel sheet (limit {EXCEL_MAX_ROWS - 1:,} data "
              f"rows) -- writing CSV files instead.", flush=True)
        fmt = "csv"
    if fmt == "xlsx":
        path = out_dir / f"{stem}.xlsx"
        write_xlsx(path, tables, money_cols)
        return [path]
    paths = []
    for name, df in tables.items():
        paths.append(out_dir / f"{stem}_{name.lower().replace(' ', '_')}.csv")
        df.to_csv(paths[-1], index=False)
    return paths


def make_parser(description=None):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", type=int, default=N_STUDENTS, help="students to simulate (default %(default)s)")
    ap.add_argument("--applicants", type=int, default=N_APPLICANTS,
                    help="distinct students who apply for funding (default %(default)s)")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed (default %(default)s)")
    ap.add_argument("--out-dir", type=Path, default=Path("."), help="folder for the output (default: here)")
    ap.add_argument("--format", choices=("xlsx", "csv"), default="xlsx", help="output format (default xlsx)")
    return ap


def parse_args(argv=None, description=None):
    return make_parser(description).parse_args(argv)


# ------------------------------------------------------------------- validation
def week_lookup(year, week):
    """Week index (0 = launch week) for ISO year / week columns; NaN when a pair lies outside the data window."""
    return pd.Series(np.arange(N_WEEKS), index=WEEK_YEAR * 100 + WEEK_NO).reindex(
        np.asarray(year) * 100 + np.asarray(week)).to_numpy()


def check_integrity(sim, n_applicants):
    """Hard checks (assertions): IDs link up, values are valid, rows are unique, dates and applications make sense."""
    t, f, s, uid, active = sim["transactions"], sim["funding"], sim["students"], sim["uid"], sim["active"]
    assert s["Student UUID"].is_unique
    assert t["Student UUID"].isin(s["Student UUID"]).all() and f["Student UUID"].isin(s["Student UUID"]).all()
    assert s["University"].isin(UNIS).all() and s["Course"].isin(COURSES).all()
    assert s["Course Intensity"].isin(["Full Time", "Part Time"]).all() and s["Student Type"].isin(["UK", "International"]).all()
    assert t["Category"].isin(CAT_SET).all(), "unknown category"
    assert (t["Inflow"].notna() ^ t["Outflow"].notna()).all(), "every row needs exactly one of Inflow / Outflow"
    assert t[["Inflow", "Outflow"]].min().min() >= 1, "amounts are at least GBP 1"
    assert not t.assign(side=t["Inflow"].isna()).duplicated(["Student UUID", "Year", "Week", "Category", "side"]).any()
    t_wk = week_lookup(t["Year"], t["Week"])
    assert not np.isnan(t_wk).any(), "transaction outside the Sep-2023 .. Oct-2026 window"
    assert active[np.searchsorted(uid, t["Student UUID"].to_numpy()), t_wk.astype(int)].all(), \
        "transaction in a week when the student is not using the app"

    assert f["Type of Fund"].isin(["Hardship Fund", "Not Hardship Fund"]).all() and f["Was it Awarded"].isin(["Yes", "No"]).all()
    assert (f["Funding Application No."] == np.arange(1, len(f) + 1)).all()
    assert f["Student UUID"].nunique() == n_applicants, "wrong number of unique applicants"
    assert len(f) > n_applicants, "no repeat applications"
    f_wk, f_stu = week_lookup(f["Year"], f["Week"]), np.searchsorted(uid, f["Student UUID"].to_numpy())
    assert not np.isnan(f_wk).any() and (np.diff(f_wk) >= 0).all(), "applications must be inside the window, in date order"
    f_wk = f_wk.astype(int)
    assert active[f_stu, f_wk].all() and active[f_stu, f_wk - 1].all(), "application while not using the app"
    gaps = pd.Series(f_wk).groupby(f_stu).diff().dropna()
    assert len(gaps) == len(f) - n_applicants and (gaps >= 6).all(), "repeat applications must be >= 6 weeks apart"
    print("integrity checks passed")


def report(sim):
    """Print the checks that the built-in rules (and the new time model) show up in the data."""
    t, f, s, uid = sim["transactions"], sim["funding"], sim["students"], sim["uid"]
    h = {**sim["profile"], **sim["hidden"]}
    active, hist = sim["active"], sim["hist"]
    band = pd.Series(h["band"], index=uid)
    weeks = pd.Series(active.sum(axis=1), index=uid)
    month = np.array([m.month for m in MONDAYS])
    print(f"\nstudents {len(s):,} | transaction rows {len(t):,} | funding applications {len(f):,} "
          f"from {f['Student UUID'].nunique():,} students")
    t_wk = week_lookup(t["Year"], t["Week"])
    print("data window: %s .. %s (%d weeks) | transactions run from the week of %s to the week of %s" % (
        MONDAYS[0], MONDAYS[-1], N_WEEKS, MONDAYS[int(np.nanmin(t_wk))], MONDAYS[int(np.nanmax(t_wk))]))
    print("intl share %.3f | part-time share %.3f | gambler share %.3f" % (h["intl"].mean(), h["pt"].mean(), h["gambler"].mean()))
    print("stress bands:", band.value_counts(normalize=True).round(3).to_dict())

    print("\n-- when students use the app")
    first = active.argmax(axis=1)
    near_start = (TERM_WK[first] <= 3) & (IN_TERM[first] | IS_TERM_START[first])
    print("first week of use within 3 weeks of a term start: %.2f" % near_start.mean())
    print("first week of use by calendar month:", pd.Series(month[first]).value_counts(normalize=True).sort_index().round(2).to_dict())
    print("first week of use by year:", pd.Series(WEEK_YEAR[first]).value_counts(normalize=True).sort_index().round(2).to_dict())
    print("weeks of app use by usage type:")
    print(weeks.groupby(sim["usage"]).describe()[["count", "mean", "min", "50%", "max"]].round(1).to_string())

    print("\n-- calendar (summer-cliff check: no collapse once the vacation starts)")
    rows = {}
    for mo in range(1, 13):
        a = active[:, month == mo]
        if a.any():
            bal = hist["bal"][:, month == mo][a]
            rows[mo] = {"student-weeks": int(a.sum()), "mean in": hist["in"][:, month == mo][a].mean(),
                        "mean out": hist["out"][:, month == mo][a].mean(), "% overdrawn": 100 * (bal < 0).mean(),
                        "% od fee": 100 * hist["od"][:, month == mo][a].mean(), "median bal": np.median(bal)}
    print(pd.DataFrame(rows).T.round(1).to_string())

    print("\n-- balances by stress band (closing balance in weeks of app use)")
    pct = {b: np.nanpercentile(hist["bal"][(band == b).to_numpy()], [5, 25, 50, 75, 95]).round(0) for b in ("low", "medium", "high")}
    print(pd.DataFrame(pct, index=["p5", "p25", "median", "p75", "p95"]).T.to_string())

    d = t.merge(pd.DataFrame({"Student UUID": uid, "band": band.to_numpy(), "inc": h["income"]}), on="Student UUID")
    d = d.merge(s[["Student UUID", "Course Intensity"]], on="Student UUID")
    emp = d[d.Category == "employment_income"].groupby("Course Intensity")["Inflow"].mean()
    print("\nmean employment_income payment by course intensity:", emp.round(1).to_dict())
    loan = s.assign(has=s["Student UUID"].isin(t.loc[t.Category == "student_loan", "Student UUID"]))
    print("share of students ever getting a student_loan, by type:", loan.groupby("Student Type")["has"].mean().round(2).to_dict())
    tt = d.groupby("band").agg(out=("Outflow", "sum"), inn=("Inflow", "sum"))
    tt["out/in"] = tt.out / tt.inn
    print(tt.round(2).to_string())
    for c in ("overdraft_fees", "buy_now_pay_later", "unpaid_transactions", "cash_withdrawals"):
        rate = d[d.Category == c].groupby("band").size() / weeks.groupby(band).sum()
        print(f"{c} per 100 student-weeks by band:", (100 * rate).round(1).to_dict())
    rent = d[d.Category == "rent"].groupby("inc")["Outflow"].mean()
    print("mean rent payment by income level:", rent.round(0).to_dict())

    print("\n-- funding applications")
    fb = band.reindex(f["Student UUID"]).to_numpy()
    f_wk = week_lookup(f["Year"], f["Week"]).astype(int)
    print("hardship share: %.3f" % (f["Type of Fund"] == "Hardship Fund").mean())
    print("award rate by type:", f.assign(a=f["Was it Awarded"] == "Yes").groupby("Type of Fund")["a"].mean().round(3).to_dict())
    print("applications by stress band:", pd.Series(fb).value_counts().to_dict(), "(population share 70/20/10%)")
    print("intl share of applications: %.3f" % (f["Student UUID"].map(s.set_index("Student UUID")["Student Type"]) == "International").mean())
    print("applications per applicant:", f["Student UUID"].value_counts().value_counts().sort_index().to_dict())
    print("applications by calendar month:", pd.Series(month[f_wk]).value_counts().sort_index().to_dict())


def main(argv=None):
    args = parse_args(argv, __doc__)
    sim = simulate(args.students, args.applicants, args.seed)
    check_integrity(sim, args.applicants)
    report(sim)
    tables = {"Transactions": sim["transactions"], "Funding Applications": sim["funding"],
              "Student Details": sim["students"]}
    tic = time.time()
    for path in save(tables, args.out_dir, OUT_STEM, args.format, money_cols=("Inflow", "Outflow")):
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB, {time.time() - tic:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
