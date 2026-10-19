"""
Simulated student finance data for the Blackbullion statistics project.
Produces Simulated_Student_Data.xlsx with 3 sheets:
  Transactions (20,000 rows), Funding Applications (2,000), Student Details (200,000)
Reproducible: fixed seed. Run: python generate_student_data.py <output_dir>
"""
import sys, math
import numpy as np
import pandas as pd

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
SEED = 20261016
rng = np.random.default_rng(SEED)

N_STUDENTS = 200_000
N_TXN = 20_000
N_FUND = 2_000
TERM_START_WEEK = 38      # transactions window: weeks 38-50 of 2023
N_WEEKS = 13
TXN_YEAR = 2023

def expit(x): return 1 / (1 + math.exp(-x)) if np.isscalar(x) else 1 / (1 + np.exp(-x))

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

# --------------------------------------------------------------- student table
intl = rng.random(N_STUDENTS) < 0.25                       # rule: 25% international
pt = rng.random(N_STUDENTS) < 0.12                         # rule: 12% part-time
older = rng.random(N_STUDENTS) < np.where(pt, 0.70, 0.06)  # part-time students are older

u = rng.random(N_STUDENTS)
income_level = np.where(pt, (u > 0.20).astype(int) + (u > 0.65), (u > 0.30).astype(int) + (u > 0.80))  # 0 low,1 mid,2 high

# hidden financial stress score: 70% low / 20% medium / 10% high
z = -0.7 * income_level + 0.25 * intl + rng.normal(0, 1, N_STUDENTS)
pct = (z.argsort().argsort() + 0.5) / N_STUDENTS
stress = np.where(pct < 0.70, pct / 0.70 * 0.33,
         np.where(pct < 0.90, 0.33 + (pct - 0.70) / 0.20 * 0.33, 0.66 + (pct - 0.90) / 0.10 * 0.34))
stress_band = np.where(pct < 0.70, "low", np.where(pct < 0.90, "medium", "high"))

has_child = rng.random(N_STUDENTS) < np.where(older, 0.35, 0.01)
has_mortgage = rng.random(N_STUDENTS) < np.where(older, 0.22, 0.005)
has_car = rng.random(N_STUDENTS) < np.where(older, 0.35, 0.05)
has_veh_loan = has_car & older & (rng.random(N_STUDENTS) < 0.30)
has_pet = rng.random(N_STUDENTS) < 0.08
smoker = rng.random(N_STUDENTS) < 0.08
gambler = rng.random(N_STUDENTS) < (0.02 + 0.10 * stress)   # ~5% overall, tilted to stress
has_pension = older & pt & (rng.random(N_STUDENTS) < 0.15)
has_rental = older & (rng.random(N_STUDENTS) < 0.05)
has_benefit = rng.random(N_STUDENTS) < np.where(intl, 0.02, 0.15)

UNIS = ["Bristol", "Durham", "Oxford", "Cambridge", "Manchester", "Leeds", "Edinburgh", "Glasgow", "Birmingham",
        "Warwick", "Nottingham", "Sheffield", "Southampton", "Exeter", "Newcastle", "Liverpool",
        "King's College London", "UCL", "Imperial College London", "Cardiff", "York", "Bath", "Lancaster",
        "Loughborough", "Leicester", "Sussex", "Queen Mary", "Kent", "Aberdeen", "Swansea"]
uni_w = np.array([4, 3, 3, 3, 5, 4, 4, 3, 4, 3, 4, 3, 3, 3, 3, 3, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 3, 2, 2, 2], float)
COURSES = ["Maths", "English", "Computer Science", "Physics", "Chemistry", "Biology", "Economics", "Law",
           "Medicine", "Psychology", "History", "Politics", "Engineering", "Business Management", "Architecture",
           "Geography", "Philosophy", "Data Science", "Nursing", "Sociology", "Accounting and Finance",
           "Modern Languages", "Art and Design", "Pharmacy"]
course_w = np.array([3, 3, 5, 2, 2, 3, 4, 4, 3, 4, 2, 2, 5, 5, 1.5, 2, 1.5, 3, 3, 2, 3, 1.5, 1.5, 1.5], float)

start_years = np.arange(2019, 2026)
sy_w = np.array([.10, .11, .13, .15, .17, .17, .17])
student = pd.DataFrame({
    "Student UUID": rng.choice(np.arange(1_000_000, 20_000_000), N_STUDENTS, replace=False),
    "University": rng.choice(UNIS, N_STUDENTS, p=uni_w / uni_w.sum()),
    "Course": rng.choice(COURSES, N_STUDENTS, p=course_w / course_w.sum()),
    "Course Intensity": np.where(pt, "Part Time", "Full Time"),
    "Course Start Year": rng.choice(start_years, N_STUDENTS, p=sy_w),
    "Student Type": np.where(intl, "International", "UK"),
})
uid = student["Student UUID"].to_numpy()
start_year = student["Course Start Year"].to_numpy()

# ------------------------------------------------------------ transactions spec
# (category, who, weekly prob, median £, lognormal sigma, kind)   all outflows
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
# monthly bills: (category, P(have) young, P(have) older, £ per month)
MONTHLY = [
 ('mobile',.85,.9,15), ('tv_streaming_services',.6,.5,10), ('digital_media_and_software',.35,.3,9),
 ('gym_and_fitness',.3,.15,25), ('broadband',.3,.85,26), ('utilities_energy',.25,.9,55),
 ('utilities_water_and_sewage',.1,.8,22), ('tv_licence',.1,.5,14), ('health_and_life_insurance',.05,.3,20),
 ('tv_broadband_and_mobile',.08,.1,40), ('waste_and_recycling',.0,.2,12),
]
RENT_BASE = {0: 430, 1: 600, 2: 850}     # rule: rent depends on income level
LOAN_BASE = {0: 4400, 1: 3800, 2: 3100}  # maintenance-loan style instalment by income level
BAL_BASE = {0: 120, 1: 350, 2: 800}
IM = {0: .85, 1: 1.0, 2: 1.2}            # income-level spending scale

def lnorm(med, sig): return med * math.exp(rng.normal(0, sig))
def gbp(x): return max(1, int(round(x)))

def applies(who, i, ctx):
    return {'all': True, 'car': ctx['car'], 'pet': ctx['pet'], 'smoker': ctx['smoker'],
            'child': ctx['child'], 'young': not ctx['older']}[who]

def simulate_student(i):
    s = stress[i]; inc = income_level[i]; is_intl = bool(intl[i]); is_pt = bool(pt[i]); old = bool(older[i])
    ctx = dict(car=bool(has_car[i]), pet=bool(has_pet[i]), smoker=bool(smoker[i]),
               child=bool(has_child[i]), older=old)
    rows = []
    def add(cat, week, inflow=None, outflow=None):
        assert cat in CAT_SET, cat
        rows.append((uid[i], week, TXN_YEAR, cat, inflow, outflow))

    # --- per-student fixed traits
    job = rng.random() < (0.85 if is_pt else 0.55)
    job_base = 150 if is_pt else 60                          # rule: part-time earn more
    loan_flag = (rng.random() < 0.90) if not is_intl else (rng.random() < 0.10)   # rule: domestic more likely
    loan_amt = gbp(LOAN_BASE[inc] + rng.normal(0, 150))
    funded = is_intl and (rng.random() < 0.90 - 0.5 * s)
    tuition_amt = gbp(min(6000, max(1500, lnorm(3200, .25))))
    pays_tuition = is_intl and (funded or rng.random() < 0.30)
    tuition_t = int(rng.integers(0, 3))
    rent_off = int(rng.integers(0, 4))
    rent_amt = gbp(RENT_BASE[inc] * lnorm(1, .08))
    mort_amt = gbp(lnorm(RENT_BASE[inc] * 1.3, .1))
    benefit_amt = gbp(lnorm(55, .15))
    bal = BAL_BASE[inc] * lnorm(1, .4)
    monthly = {}
    for cat, py, po, amt in MONTHLY:
        if rng.random() < (po if old else py):
            monthly[cat] = (gbp(amt * lnorm(1, .15)), int(rng.integers(0, 4)))
    if has_mortgage[i]:
        monthly['council_tax'] = (gbp(lnorm(130, .1)), int(rng.integers(0, 4)))
        monthly['home_insurance'] = (gbp(lnorm(22, .15)), int(rng.integers(0, 4)))
    if has_pet[i] and rng.random() < .4: monthly['pet_insurance'] = (gbp(lnorm(12, .15)), int(rng.integers(0, 4)))
    if has_car[i]: monthly['vehicle_insurance'] = (gbp(lnorm(60, .2)), int(rng.integers(0, 4)))
    if has_veh_loan[i]: monthly['vehicle_loan'] = (gbp(lnorm(190, .2)), int(rng.integers(0, 4)))
    if old and rng.random() < .15: monthly['loan_repayment'] = (gbp(lnorm(70, .3)), int(rng.integers(0, 4)))
    if old and job and rng.random() < .3: monthly['pensions'] = (gbp(lnorm(85, .3)), int(rng.integers(0, 4)))
    monthly_in = {}
    if has_pension[i]: monthly_in['pension_income'] = (gbp(lnorm(220, .2)), int(rng.integers(0, 4)))
    if has_rental[i]: monthly_in['rental_income'] = (gbp(lnorm(380, .2)), int(rng.integers(0, 4)))

    in_hist, out_hist, od_hist, unp_hist = [], [], [], []
    apps = []
    for t in range(N_WEEKS):
        wk = TERM_START_WEEK + t
        w_in = w_out = 0.0
        od_flag = unp_flag = 0
        def inflow(cat, amt):
            nonlocal bal, w_in
            amt = gbp(amt); add(cat, wk, inflow=amt); bal += amt; w_in += amt
        def outflow(cat, amt):
            nonlocal bal, w_out
            amt = gbp(amt); add(cat, wk, outflow=amt); bal -= amt; w_out += amt

        # ---- inflows
        if t == 0 and loan_flag: inflow('student_loan', loan_amt)
        if job and rng.random() < 0.9:
            inflow('employment_income', lnorm(job_base * (1 + 0.5 * s), .3))   # stressed work more
        if has_benefit[i]: inflow('benefits', benefit_amt)
        if is_intl:
            if funded and t == 0: inflow('transfers_in', tuition_amt + abs(rng.normal(1800, 500)))
            elif funded and t % 4 == 1 and rng.random() < .75: inflow('transfers_in', lnorm(420, .3))
            elif rng.random() < 0.04: inflow('transfers_in', lnorm(80, .5))
        elif rng.random() < 0.12: inflow('transfers_in', lnorm(60, .5))
        for cat, (amt, off) in monthly_in.items():
            if t % 4 == off: inflow(cat, amt)
        for cat, who, p, med, sig in INFLOW_VAR:
            if applies(who, i, ctx) and rng.random() < p: inflow(cat, lnorm(med, sig))
        if rng.random() < 0.012: inflow('savings', lnorm(40, .6))
        if rng.random() < (0.003 + 0.03 * s): inflow('loan_incoming', lnorm(150, .6))
        if rng.random() < 0.15:
            if rng.random() < 0.5: inflow('internal_transfers', lnorm(60, .8))
            else: outflow('internal_transfers', lnorm(60, .8))
        if rng.random() < 0.06:
            if rng.random() < 0.5: inflow('other_transfers', lnorm(30, .8))
            else: outflow('other_transfers', lnorm(30, .8))

        # ---- fixed outflows
        if t % 4 == rent_off:
            if has_mortgage[i]: outflow('mortgage', mort_amt)
            else: outflow('rent', rent_amt)
        if is_intl and pays_tuition and t == tuition_t: outflow('university_and_tuition', tuition_amt)
        elif not is_intl and rng.random() < 0.02: outflow('university_and_tuition', lnorm(120, .5))
        for cat, (amt, off) in monthly.items():
            if t % 4 == off: outflow(cat, amt)

        # ---- variable spending
        thr = min(1.0, max(0.3, (bal + 150) / 350))          # broke students cut back
        m = 0.85 + 0.45 * s                                   # stressed students: higher outflow share
        spike = 1 + 0.35 * (1 - t / 3) if t < 3 else 1.0      # loan-day spike
        for cat, who, p, med, sig, kind in VAR:
            if not applies(who, i, ctx): continue
            pp = p
            if cat == 'books_and_reading' and t < 3: pp *= 3
            if kind == 'disc': pp = min(.98, pp * (0.6 + 0.4 * thr))
            if rng.random() < pp:
                amt = lnorm(med, sig)
                amt *= IM[inc] if kind == 'ess' else IM[inc] * m * thr * spike
                outflow(cat, amt)
        # saving (stressed students save less)
        if rng.random() < 0.07 * (1 - s): outflow('savings', lnorm(40, .6) * thr)

        # international-specific outflows
        if is_intl:
            if rng.random() < 0.25: outflow('bank_fees_and_currency_exchange', lnorm(8, .8))
            if rng.random() < 0.04: outflow('flights_and_airport_expenses', lnorm(320, .5))
        else:
            if rng.random() < 0.015: outflow('bank_fees_and_currency_exchange', lnorm(5, .6))
            if rng.random() < 0.012: outflow('flights_and_airport_expenses', lnorm(90, .5))

        # ---- stress-driven behaviours (higher when stress high AND balance low)
        lowbal = 2.0 if bal < 100 else 1.0
        if rng.random() < (0.10 + 0.22 * s) * lowbal: outflow('cash_withdrawals', lnorm(30, .5))
        if rng.random() < (0.02 + 0.22 * s) * lowbal: outflow('buy_now_pay_later', lnorm(30, .5))
        if rng.random() < (0.01 + 0.12 * s) * lowbal * (1.8 if bal < 0 else 1.0):
            outflow('unpaid_transactions', lnorm(25, .5)); unp_flag = 1
        if rng.random() < (0.02 + 0.10 * s + (0.04 if old else 0)): outflow('credit_cards', lnorm(45, .6))
        if rng.random() < (0.003 + 0.04 * s): outflow('debt_management', lnorm(40, .5))
        if rng.random() < (0.002 + 0.02 * s): outflow('other_borrowing_and_loans', lnorm(40, .5))

        # ---- gambling (5% of students)
        if gambler[i]:
            if rng.random() < 0.55: outflow('gambling_and_betting', min(250, lnorm(15 * (1 + s), .8)))
            if rng.random() < 0.07: inflow('gambling_and_betting', min(600, lnorm(60, .9)))
            if rng.random() < 0.10: outflow('other_gambling_and_lotteries', lnorm(8, .5))

        # ---- overdraft fees
        if bal < 0 and rng.random() < 0.65:
            outflow('overdraft_fees', lnorm(12, .4)); od_flag = 1

        in_hist.append(w_in); out_hist.append(w_out); od_hist.append(od_flag); unp_hist.append(unp_flag)

        # ---- funding application hazard (rule: outflow relative to inflow, stress, overdrafts, unpaid)
        if t >= 1 and t + 1 < N_WEEKS and len(apps) < 2:
            lo = max(0, t - 3)
            ratio4 = sum(out_hist[lo:t + 1]) / max(sum(in_hist[lo:t + 1]), 1.0)
            ratio4 = min(ratio4, 3.0)
            lg = (HAZ_INTERCEPT + 2.0 * s + 0.9 * min(1.5, max(-0.8, ratio4 - 1))
                  + 0.9 * max(od_hist[-2:]) + 0.9 * max(unp_hist[-2:]))
            if rng.random() < expit(lg): apps.append((uid[i], TXN_YEAR, wk + 1, s))
    return rows, apps

HAZ_INTERCEPT = -5.6

# choose tracked students: started 2021-2023, enough rows to reach 20,000
elig = np.where((start_year >= 2021) & (start_year <= 2023))[0]
order = rng.permutation(elig)
txn_rows, tracked_apps, tracked_idx = [], [], []
for i in order:
    r, a = simulate_student(i)
    txn_rows.extend(r); tracked_apps.extend(a); tracked_idx.append(i)
    if len(txn_rows) >= N_TXN: break

txn = pd.DataFrame(txn_rows, columns=["Student UUID", "Week", "Year", "Category", "Inflow", "Outflow"])
txn = txn.sort_values(["Student UUID", "Week", "Category"], kind="stable").reset_index(drop=True)
txn = txn.iloc[:N_TXN].copy()
last_week = txn.groupby("Student UUID")["Week"].max()
tracked_apps = [a for a in tracked_apps if a[0] in last_week.index and a[2] <= last_week[a[0]] + 1 and a[2] <= 50]
txn["Inflow"] = txn["Inflow"].astype("Int64"); txn["Outflow"] = txn["Outflow"].astype("Int64")

# ------------------------------------------------------------ funding applications
idx_of = pd.Series(np.arange(N_STUDENTS), index=uid)
n_pop = N_FUND - len(tracked_apps)
w_all = np.exp(2.4 * stress)                           # applicants skew to stressed students
years = np.arange(2019, 2026); y_w = np.array([.08, .10, .13, .15, .17, .18, .19]); y_w /= y_w.sum()
wk_w = np.ones(52)
wk_w[24:37] = 0.15                                      # summer
for w in (10, 11, 12, 22, 23, 24, 48, 49, 50, 51): wk_w[w - 1] *= 2.0   # end-of-term squeeze
wk_w /= wk_w.sum()
pop = []
yr_draw = rng.choice(years, n_pop, p=y_w)
for y in years:
    n = int((yr_draw == y).sum())
    if n == 0: continue
    mask = (start_year <= y) & (y <= start_year + 3)
    p = w_all * mask; p /= p.sum()
    pick = rng.choice(N_STUDENTS, n, p=p)
    rep = rng.random(n) < 0.10                          # some repeat applicants within the year
    if rep.sum() and n > 1:
        pick[rep] = rng.choice(pick, rep.sum())
    wks = rng.choice(np.arange(1, 53), n, p=wk_w)
    for ix, wk in zip(pick, wks): pop.append((uid[ix], int(y), int(wk), stress[ix]))
apps = pd.DataFrame(tracked_apps + pop, columns=["Student UUID", "Year", "Week", "stress"])
apps = apps.sort_values(["Year", "Week"], kind="stable").reset_index(drop=True)
apps["prior"] = apps.groupby("Student UUID").cumcount()
sbar = apps["stress"].mean()

def solve(fn, target):
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if fn(mid).mean() > target: hi = mid
        else: lo = mid
    return (lo + hi) / 2

# hardship share: 60% overall, rising with stress
lo, hi = 0.0, 1.0
for _ in range(60):
    mid = (lo + hi) / 2
    if np.clip(mid + 0.4 * apps["stress"], 0.05, 0.95).mean() > 0.60: hi = mid
    else: lo = mid
p_h = np.clip((lo + hi) / 2 + 0.4 * apps["stress"], 0.05, 0.95)
is_h = rng.random(len(apps)) < p_h.to_numpy()
apps["Type of Fund"] = np.where(is_h, "Hardship Fund", "Not Hardship Fund")
score = 1.6 * (apps["stress"] - sbar) - 0.5 * apps["prior"]
aw = np.zeros(len(apps), bool)
for flag, target in ((True, 0.55), (False, 0.35)):
    sel = (is_h == flag)
    b = solve(lambda b: expit(b + score[sel].to_numpy()), target)
    aw[sel] = rng.random(sel.sum()) < expit(b + score[sel].to_numpy())
apps["Was it Awarded"] = np.where(aw, "Yes", "No")
apps["Funding Application No."] = np.arange(1, len(apps) + 1)
funding = apps[["Funding Application No.", "Week", "Year", "Type of Fund", "Was it Awarded", "Student UUID"]].copy()

# ------------------------------------------------------------------ write xlsx
path = f"{OUT_DIR}/Simulated_Student_Data.xlsx"
with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
    for name, df in (("Transactions", txn), ("Funding Applications", funding), ("Student Details", student)):
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]; wb = xw.book
        ws.freeze_panes(1, 0); ws.autofilter(0, 0, len(df), len(df.columns) - 1)
        for j, col in enumerate(df.columns):
            width = max(len(col), 12) + 2
            if col in ("Category", "University", "Course", "Type of Fund"): width = 34 if col == "Category" else 24
            ws.set_column(j, j, width, wb.add_format({"num_format": "£#,##0"}) if col in ("Inflow", "Outflow") else None)

# ------------------------------------------------------------------ checks
print("rows:", len(txn), len(funding), len(student))
print("student ids unique:", student["Student UUID"].is_unique)
print("txn ids in student:", txn["Student UUID"].isin(student["Student UUID"]).all(),
      "| fund ids in student:", funding["Student UUID"].isin(student["Student UUID"]).all())
print("txn cats valid:", txn["Category"].isin(CAT_SET).all(), "| distinct cats used:", txn["Category"].nunique(), "of", len(CAT_SET))
print("one side only:", (txn["Inflow"].notna() ^ txn["Outflow"].notna()).all())
print("tracked students:", txn["Student UUID"].nunique(), "| tracked apps:", len(tracked_apps))
print("intl share %.3f | pt share %.3f | gambler share %.3f" % (intl.mean(), pt.mean(), gambler.mean()))
print("stress bands:", pd.Series(stress_band).value_counts(normalize=True).round(3).to_dict())
t = txn.merge(student.assign(stress=stress, band=stress_band), on="Student UUID")
emp = t[t.Category == "employment_income"].groupby("Course Intensity")["Inflow"].mean()
print("mean weekly employment_income by intensity:", emp.round(1).to_dict())
ls = student.assign(has_loan=student["Student UUID"].isin(txn.loc[txn.Category == "student_loan", "Student UUID"]))
tl = ls[ls["Student UUID"].isin(txn["Student UUID"])].groupby("Student Type")["has_loan"].mean()
print("share with student_loan (tracked) by type:", tl.round(2).to_dict())
tt = t.groupby("band").agg(out=("Outflow", "sum"), inn=("Inflow", "sum"), n=("Student UUID", "nunique"))
tt["out/in"] = tt.out / tt.inn; print(tt.round(2))
for c in ("overdraft_fees", "buy_now_pay_later", "unpaid_transactions", "cash_withdrawals"):
    x = t[t.Category == c].groupby("band").size() / tt.n
    print(c, "rows per student by band:", x.round(2).to_dict())
print("rent by income level (mean):", pd.Series({k: v for k, v in zip(*np.unique(income_level, return_counts=True))}).to_dict())
rr = t[t.Category == "rent"].merge(pd.DataFrame({"Student UUID": uid, "inc": income_level}), on="Student UUID").groupby("inc")["Outflow"].mean()
print("mean rent payment by income level:", rr.round(0).to_dict())
fi = funding.merge(student[["Student UUID", "Student Type"]], on="Student UUID")
fb = funding.assign(band=pd.Series(stress, index=uid).reindex(funding["Student UUID"]).pipe(
    lambda s: np.where(s.values < .33, "low", np.where(s.values < .66, "medium", "high"))))
print("hardship share: %.3f" % (funding["Type of Fund"] == "Hardship Fund").mean())
print("award rate by type:", funding.assign(a=funding["Was it Awarded"] == "Yes").groupby("Type of Fund")["a"].mean().round(3).to_dict())
print("applications by stress band:", fb["band"].value_counts().to_dict(), "(population share 70/20/10%)")
print("intl share of applications: %.3f" % (fi["Student Type"] == "International").mean())
print("saved", path)
