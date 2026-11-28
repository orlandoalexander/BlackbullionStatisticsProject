"""
Simulated student finance data for the Blackbullion statistics project -- RANGE ("sanitised") version.

Runs the exact-amount simulation in simulate_unsanitised_data.py (same seed, so the same students, weeks and
transactions underneath) and then coarsens it, so that no exact amount, university or course is left:

  Transactions          Inflow / Outflow hold a range such as "£25.00 - £49.99" instead of a whole-pound amount;
                        only the categories on the allowed list below are kept
  Funding Applications  unchanged
  Student Details       University -> University Type (Russell Group / Non-Russell Group)
                        Course     -> Course Type (STEM, Health and Medicine, Social Sciences, Business and Law,
                                      Arts and Humanities)

How a Transactions row is built
  1. Each original category is mapped to one allowed category: it is on the list itself (bars_and_pubs ...) or it
     belongs to a group on the list (coffee -> food_and_drink, rent -> mortgage_and_rent ...).  Original categories
     that are neither (cash_withdrawals, benefits, childcare ...) are dropped.
  2. The exact amounts of one student in one week, one allowed category and one side (inflow / outflow) are added up.
  3. That total is replaced by the range it falls in.  Every allowed category has a range class, CRC1 .. CRC4, which
     fixes the ranges open to it: everyday spending gets fine ranges, rent, loans and tuition get wide ones.
  As before, exactly one of Inflow / Outflow holds a range in each row.  The other cell is blank -- or "£0" with
  --zero-fill (the "£0" range exists in every class but is otherwise never needed).

Run:  python generate_sanitised_data.py [--students 2000] [--applicants 200] [--seed 20261016]
                                      [--out-dir .] [--format xlsx|csv] [--zero-fill]
"""
import re
import sys
import time

import numpy as np
import pandas as pd

import simulate_unsanitised_data as su

OUT_STEM = "sanitised_simulated_data_v2"

# ------------------------------------------------------------ university / course types
RUSSELL_GROUP = {"Bristol", "Durham", "Oxford", "Cambridge", "Manchester", "Leeds", "Edinburgh", "Glasgow",
                 "Birmingham", "Warwick", "Nottingham", "Sheffield", "Southampton", "Exeter", "Newcastle",
                 "Liverpool", "King's College London", "UCL", "Imperial College London", "Cardiff", "York",
                 "Queen Mary"}                                   # every other simulated university is Non-Russell Group
UNI_TYPE = {u: "Russell Group" if u in RUSSELL_GROUP else "Non-Russell Group" for u in su.UNIS}

COURSE_GROUPS = {
    "STEM": ["Maths", "Computer Science", "Physics", "Chemistry", "Biology", "Engineering", "Data Science",
             "Architecture"],
    "Health and Medicine": ["Medicine", "Nursing", "Pharmacy"],
    "Social Sciences": ["Economics", "Psychology", "Politics", "Sociology", "Geography"],
    "Business and Law": ["Law", "Business Management", "Accounting and Finance"],
    "Arts and Humanities": ["English", "History", "Philosophy", "Modern Languages", "Art and Design"],
}
COURSE_TYPE = {course: group for group, courses in COURSE_GROUPS.items() for course in courses}
assert RUSSELL_GROUP <= set(su.UNIS) and set(COURSE_TYPE) == set(su.COURSES), "unknown or missing university / course"
assert len(COURSE_TYPE) == sum(len(c) for c in COURSE_GROUPS.values()), "a course is listed under two types"

# ------------------------------------------------------------------- allowed categories
# The only categories the range version may contain, by range class (the ranges themselves are further down).
CRC_CLASSES = {
    1: "bars_and_pubs beauty charity entertainment food_and_drink groceries laundry lotteries_and_sweepstakes "
       "media_and_telecoms overdraft_fees public_transport smoking_and_vaping taxes taxi",
    2: "bank_fees_and_currency_exchange buy_now_pay_later credit_cards debt_management gambling_and_betting "
       "health_and_personal_care insurance other_education shopping transport travel unpaid_transactions utilities",
    3: "crypto_platform_incoming crypto_platform_outgoing employment_income internal_transfers investment_income "
       "investments other_income savings transfers_in transfers_out",
    4: "loan_incoming loan_repayment mortgage_and_rent student_loan university_and_tuition",
}
CLASS_OF = {cat: k for k, names in CRC_CLASSES.items() for cat in names.split()}
assert len(CLASS_OF) == sum(len(n.split()) for n in CRC_CLASSES.values()), "a category is in two range classes"

# Allowed categories that are groups of original ones: group -> the original categories it absorbs.  Original
# categories that carry the name of an allowed category are kept as they are; the rest are dropped (see DROPPED).
ROLLUP = {
    "entertainment": "books_and_reading cinema gaming leisure_and_amusement_activities other_entertainment "
                     "other_events sport_events theatre_concerts_and_tickets",
    "food_and_drink": "coffee eating_out_and_takeaways other_eating_out other_food_and_drink "
                      "speciality_food_and_drink",
    "health_and_personal_care": "dental gym_and_fitness healthcare optical other_health_and_personal_care "
                                "pharmacies_and_health_products sport_accessories_and_equipment",
    "insurance": "business_insurance health_and_life_insurance home_insurance other_insurance pet_insurance "
                 "travel_insurance vehicle_insurance",
    "media_and_telecoms": "broadband digital_media_and_software mobile other_media_and_telecoms "
                          "tv_broadband_and_mobile tv_licence tv_streaming_services",
    "mortgage_and_rent": "housing_deposits mortgage other_mortgage_and_rent rent",
    "shopping": "clothing_and_accessories department_stores electronics_appliances_and_technology flowers_and_gifts "
                "general_online_shopping hobbies other_shopping",
    "taxes": "council_tax other_taxes",
    "transport": "other_transport parking_and_tolls petrol_and_vehicle_charging service_stations vehicle "
                 "vehicle_rental",
    "travel": "flights_and_airport_expenses holiday_and_travel_expenses other_travel",
    "utilities": "other_utilities utilities_energy utilities_water_and_sewage waste_and_recycling",
}
CATEGORY_MAP = {c: c for c in CLASS_OF if c in su.CAT_SET}               # original category -> allowed category
for _group, _leaves in ROLLUP.items():
    assert _group in CLASS_OF and _group not in su.CAT_SET, _group
    for _leaf in _leaves.split():
        assert _leaf in su.CAT_SET and _leaf not in CATEGORY_MAP, f"{_leaf}: unknown, or in two groups"
        CATEGORY_MAP[_leaf] = _group
assert set(CATEGORY_MAP.values()) == set(CLASS_OF), "an allowed category has no original category behind it"
DROPPED = sorted(su.CAT_SET - set(CATEGORY_MAP))                          # original categories with no allowed home

# ------------------------------------------------------------------------------- ranges
# Range class -> the ranges a weekly total can fall in: "£0", then ascending, the last one open-ended.
CRC_LABELS = {
    1: ["£0", "£0.01 - £9.99", "£10.00 - £24.99", "£25.00 - £49.99", "£50.00 - £99.99", "£100.00+"],
    2: ["£0", "£0.01 - £24.99", "£25.00 - £49.99", "£50.00 - £99.99", "£100.00 - £249.99", "£250.00+"],
    3: ["£0", "£0.01 - £49.99", "£50.00 - £149.99", "£150.00 - £299.99", "£300.00 - £599.99", "£600.00+"],
    4: ["£0", "£0.01 - £249.99", "£250.00 - £499.99", "£500.00 - £999.99", "£1,000.00 - £1,999.99", "£2,000.00+"],
}
ZERO = "£0"


def parse_range(label):
    """(low, high) in pounds of a range label; high is infinity for the open-ended top range."""
    nums = [float(x.replace(",", "")) for x in re.findall(r"£([\d,]+(?:\.\d+)?)", label)]
    return (nums[0], np.inf) if label.endswith("+") else (nums[0], nums[-1])


LOWER = {k: np.array([parse_range(label)[0] for label in labels]) for k, labels in CRC_LABELS.items()}
for _k, _labels in CRC_LABELS.items():          # the ranges must tile the pound line with no gap or overlap
    _b = [parse_range(label) for label in _labels]
    assert _b[0] == (0, 0) and _b[1][0] == 0.01 and np.isinf(_b[-1][1]), _k
    assert all(round(hi + 0.01, 2) == lo for (_, hi), (lo, _) in zip(_b[1:-1], _b[2:])), _k
assert set(CRC_LABELS) == set(CRC_CLASSES)


# ------------------------------------------------------------------- building the tables
def sanitised_students(students):
    """Student Details with University -> University Type and Course -> Course Type."""
    return pd.DataFrame({"Student UUID": students["Student UUID"],
                         "University Type": students["University"].map(UNI_TYPE),
                         "Course Type": students["Course"].map(COURSE_TYPE),
                         "Course Intensity": students["Course Intensity"],
                         "Course Start Year": students["Course Start Year"],
                         "Student Type": students["Student Type"]})


def sanitised_transactions(t, zero_fill=False):
    """Weekly totals per student, allowed category and side, each replaced by the range it falls in."""
    cat = t["Category"].map(CATEGORY_MAP)
    keep = cat.notna().to_numpy()                                       # drop categories that are not allowed
    d = pd.DataFrame({"Student UUID": t["Student UUID"].to_numpy()[keep], "Year": t["Year"].to_numpy()[keep],
                      "Week": t["Week"].to_numpy()[keep], "Category": cat.to_numpy()[keep],
                      "side": np.where(t["Inflow"].notna().to_numpy(), su.IN, su.OUT)[keep],
                      "amt": t["Inflow"].fillna(t["Outflow"]).to_numpy(dtype=np.int64)[keep]})
    d = d.groupby(["Student UUID", "Year", "Week", "Category", "side"], sort=True)["amt"].sum().reset_index()
    cls, amt = d["Category"].map(CLASS_OF).to_numpy(), d["amt"].to_numpy()
    label = np.empty(len(d), dtype=object)
    for k, labels in CRC_LABELS.items():                                # range = last lower edge at or below the total
        m = cls == k
        label[m] = np.array(labels, dtype=object)[np.searchsorted(LOWER[k], amt[m], side="right") - 1]
    inflow = d["side"].to_numpy() == su.IN
    blank = ZERO if zero_fill else None
    return pd.DataFrame({"Student UUID": d["Student UUID"], "Week": d["Week"], "Year": d["Year"],
                         "Category": d["Category"], "Inflow": np.where(inflow, label, blank),
                         "Outflow": np.where(inflow, blank, label)})


def sanitised_tables(sim, zero_fill=False):
    return {"Transactions": sanitised_transactions(sim["transactions"], zero_fill),
            "Funding Applications": sim["funding"], "Student Details": sanitised_students(sim["students"])}


# ------------------------------------------------------------------------- validation
def check_sanitised(sim, tables, zero_fill=False):
    """Hard checks (assertions): the range tables are a faithful, allowed-categories-only coarsening of the exact ones."""
    t, f, s = sim["transactions"], sim["funding"], sim["students"]
    et, ef, es = tables["Transactions"], tables["Funding Applications"], tables["Student Details"]

    assert list(es.columns) == ["Student UUID", "University Type", "Course Type", "Course Intensity",
                                "Course Start Year", "Student Type"]
    same = ["Student UUID", "Course Intensity", "Course Start Year", "Student Type"]
    assert es[same].equals(s[same]), "student details changed apart from university / course"
    assert es["University Type"].isin(set(UNI_TYPE.values())).all() and es["Course Type"].isin(set(COURSE_GROUPS)).all()
    assert ef.equals(f), "funding applications must match the exact-amount version"

    assert list(et.columns) == ["Student UUID", "Week", "Year", "Category", "Inflow", "Outflow"]
    assert et["Student UUID"].isin(s["Student UUID"]).all() and et["Category"].isin(set(CLASS_OF)).all()
    inflow, outflow = et["Inflow"], et["Outflow"]
    has_in = (inflow.notna() & (inflow != ZERO)).to_numpy()
    has_out = (outflow.notna() & (outflow != ZERO)).to_numpy()
    assert (has_in ^ has_out).all(), "every row needs exactly one of Inflow / Outflow"
    unused = pd.Series(np.where(has_in, outflow, inflow))
    assert ((unused == ZERO).all() if zero_fill else unused.isna().all()), "the other side must be blank (or £0)"
    lab = np.where(has_in, inflow, outflow)                             # the range of whichever side is filled
    legal = pd.MultiIndex.from_tuples([(k, label) for k, labels in CRC_LABELS.items() for label in labels[1:]])
    cls = et["Category"].map(CLASS_OF).to_numpy()
    assert pd.MultiIndex.from_arrays([cls, lab]).isin(legal).all(), "a range that is not open to its category's class"

    # re-derive the exact weekly totals a different way and check every one sits inside its range
    key = ["Student UUID", "Year", "Week", "Category"]
    exact = (t.assign(Category=t["Category"].map(CATEGORY_MAP)).dropna(subset=["Category"])
             .groupby(key)[["Inflow", "Outflow"]].sum(min_count=1))
    cells = int(exact["Inflow"].notna().sum() + exact["Outflow"].notna().sum())
    assert len(et) == cells, "range rows != distinct (student, week, category, side) combinations"
    assert not et.assign(side=has_in).duplicated(key + ["side"]).any(), "duplicate rows"
    m = et[key].join(exact, on=key)
    total = np.where(has_in, m["Inflow"].astype("float64"), m["Outflow"].astype("float64"))
    assert not np.isnan(total).any(), "a range with no exact amount behind it"
    bounds = {label: parse_range(label) for labels in CRC_LABELS.values() for label in labels}
    low = pd.Series(lab).map({label: b[0] for label, b in bounds.items()}).to_numpy()
    high = pd.Series(lab).map({label: b[1] for label, b in bounds.items()}).to_numpy()
    assert ((low <= total) & (total <= high)).all(), "an exact weekly total lies outside its range"
    print("sanitised checks passed")


def report(sim, tables):
    """Print what the coarsening kept and dropped, and how the rows spread over the ranges."""
    t, et, es = sim["transactions"], tables["Transactions"], tables["Student Details"]
    amt = t["Inflow"].fillna(t["Outflow"]).astype("int64")
    is_in = t["Inflow"].notna()
    dropped = t["Category"].map(CATEGORY_MAP).isna()
    print(f"\nstudents {len(es):,} | exact-amount rows {len(t):,} -> range rows {len(et):,} | "
          f"funding applications {len(tables['Funding Applications']):,}")
    print(f"allowed categories: {len(CLASS_OF)} ({sum(k == v for k, v in CATEGORY_MAP.items())} used as they are, "
          f"{len(ROLLUP)} groups absorbing {sum(k != v for k, v in CATEGORY_MAP.items())} original categories)")
    print(f"dropped: {len(DROPPED)} of {len(su.CAT_SET)} original categories = {dropped.mean():.1%} of rows, "
          f"{amt[dropped & is_in].sum() / amt[is_in].sum():.1%} of inflow, "
          f"{amt[dropped & ~is_in].sum() / amt[~is_in].sum():.1%} of outflow (GBP)")
    biggest = (t[dropped].groupby("Category").size().sort_values(ascending=False).head(8) / len(t)).round(3)
    print("largest dropped categories (share of exact-amount rows):", biggest.to_dict())

    cls = et["Category"].map(CLASS_OF)
    held = et["Inflow"].where(et["Inflow"].notna() & (et["Inflow"] != ZERO), et["Outflow"])
    print("\n-- share of rows in each range, by range class")
    for k, labels in CRC_LABELS.items():
        sel = cls == k
        shares = held[sel].value_counts(normalize=True).reindex(labels[1:]).fillna(0)
        print(f"CRC{k}: {et.loc[sel, 'Category'].nunique()} of {len(CRC_CLASSES[k].split())} categories in use, "
              f"{int(sel.sum()):,} rows ({sel.mean():.1%})")
        print("      " + " | ".join(f"{label}  {share:.1%}" for label, share in shares.items()))
    print("\nUniversity Type:", es["University Type"].value_counts().to_dict())
    print("Course Type:", es["Course Type"].value_counts().to_dict())


def main(argv=None):
    ap = su.make_parser(__doc__)
    ap.add_argument("--zero-fill", action="store_true",
                    help='write "£0" in the empty Inflow / Outflow cell of each row instead of leaving it blank')
    args = ap.parse_args(argv)
    sim = su.simulate(args.students, args.applicants, args.seed)
    su.check_integrity(sim, args.applicants)
    tables = sanitised_tables(sim, args.zero_fill)
    check_sanitised(sim, tables, args.zero_fill)
    report(sim, tables)
    tic = time.time()
    for path in su.save(tables, args.out_dir, OUT_STEM, args.format):
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB, {time.time() - tic:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
