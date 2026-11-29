#!/usr/bin/env python3
"""
Generate synthetic household-finance data for Hisaab.

Every value here is FAKE, but it is shaped like real Indian banking data
(UPI/NEFT/ACH narrations, PAN, IFSC, VPAs, phone numbers) so the privacy layer
has something realistic to catch.

Outputs (default --out ./data):
  statements/kaveri_savings_YYYY-MM.pdf   6 monthly bank statements (May-Oct 2026)
  docs/home_loan_sanction_letter.pdf      RAG corpus (contains PII)
  docs/health_insurance_policy.pdf        RAG corpus (contains PII)
  docs/rent_agreement.pdf                 RAG corpus (contains PII)
  ground_truth/labels.csv                 every txn + its TRUE category/subcategory
  ground_truth/facts.json                 computed answers + CANARY PII list
and --eval-out (default ./eval/golden.jsonl): golden questions with expected answers.

Why ground truth matters: because we generate the data, every "how much did we
spend on X" question has an exact answer. That turns evals from vibes into asserts.

Run:  uv run python scripts/generate_synthetic_data.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SEED = 42
MONTHS = [(2026, m) for m in range(5, 11)]  # May..Oct 2026, six full months

# --------------------------------------------------------------------------- #
# Persona (all fake). Values listed in CANARIES must never leave the machine.  #
# --------------------------------------------------------------------------- #
P = {
    "holder": "ARJUN MEHTA",
    "spouse": "PRIYA MEHTA",
    "child": "AARAV MEHTA",
    "address": "Flat 3B, Lakeview Residency, 14th Cross, Vidyaranyapura, Bengaluru 560097",
    "phone": "+91 98450 12345",
    "email": "arjun.mehta.blr@examplemail.in",
    "pan": "BQKPM7316M",
    "spouse_pan": "CXRPM4421K",
    "aadhaar": "4821 7730 9152",
    "account_no": "50100483920117",
    "customer_id": "77120934",
    "ifsc": "KAVB0001234",
    "bank": "KAVERI BANK",
    "branch": "Vidyaranyapura, Bengaluru",
    "vpa": "arjunm@kaveri",
    "loan_account": "LN00451209",
    "policy_no": "SH/HLT/2026/0088123",
    # counterparties that are people
    "landlord": "SURESH IYER",
    "landlord_vpa": "sureshiyer@okhdfcbank",
    "landlord_pan": "AHZPI2218L",
    "landlord_phone": "+91 99001 45678",
    "friend": "RAHUL KUMAR",
    "friend_vpa": "rahulk88@okaxis",
    "help": "LAKSHMI DEVI",
    "help_vpa": "9741203344@ybl",
    "doctor": "DR ANITA RAO CLINIC",
    "spouse_vpa": "priya.mehta@okicici",
}

CANARIES = [
    P["pan"],
    P["spouse_pan"],
    P["landlord_pan"],
    P["aadhaar"],
    P["account_no"],
    P["phone"],
    P["landlord_phone"],
    P["email"],
    P["vpa"],
    P["landlord_vpa"],
    P["friend_vpa"],
    P["help_vpa"],
    P["spouse_vpa"],
    P["loan_account"],
    P["policy_no"],
    P["customer_id"],
    P["holder"],
    P["spouse"],
    P["child"],
    P["landlord"],
    P["friend"],
    P["help"],
]

# --------------------------------------------------------------------------- #
# Loan terms - shared by the statement EMI and the sanction letter             #
# --------------------------------------------------------------------------- #
LOAN = {
    "principal": 4_500_000.0,
    "annual_rate_pct": 8.65,
    "tenure_months": 240,
    "first_emi": date(2025, 4, 5),
}


def emi_amount(principal: float, annual_rate_pct: float, months: int) -> float:
    r = annual_rate_pct / 1200
    return round(principal * r * (1 + r) ** months / ((1 + r) ** months - 1), 0)


def amortize(balance: float, annual_rate_pct: float, emi: float, max_months: int = 1000):
    """Month-by-month simulation. Returns (months, total_interest)."""
    r = annual_rate_pct / 1200
    months, total_int = 0, 0.0
    while balance > 0.005 and months < max_months:
        interest = round(balance * r, 2)
        principal_part = min(emi - interest, balance)
        balance = round(balance - principal_part, 2)
        total_int += interest
        months += 1
    return months, round(total_int, 2)


def outstanding_after(principal: float, annual_rate_pct: float, emi: float, n: int) -> float:
    r = annual_rate_pct / 1200
    bal = principal
    for _ in range(n):
        interest = round(bal * r, 2)
        bal = round(bal - (emi - interest), 2)
    return bal


EMI = emi_amount(LOAN["principal"], LOAN["annual_rate_pct"], LOAN["tenure_months"])

# --------------------------------------------------------------------------- #
# Transactions                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class Txn:
    txn_date: date
    narration: str
    ref_no: str
    withdrawal: float  # 0 if credit
    deposit: float  # 0 if debit
    category: str
    subcategory: str
    counterparty: str  # ground-truth counterparty label (merchant or person)
    balance: float = 0.0


rng = random.Random(SEED)


def rrn() -> str:
    return str(rng.randint(10**11, 10**12 - 1))


def day_in(year: int, month: int, lo: int = 1, hi: int = 28) -> date:
    return date(year, month, rng.randint(lo, hi))


def amt(lo: float, hi: float, step: int = 1) -> float:
    return float(round(rng.uniform(lo, hi) / step) * step)


def upi_dr(name, bank, vpa, note):
    r = rrn()
    return f"UPI/DR/{r}/{name}/{bank}/{vpa}/{note}", r


def upi_cr(name, bank, vpa, note):
    r = rrn()
    return f"UPI/CR/{r}/{name}/{bank}/{vpa}/{note}", r


# Variable merchants: (name, bank, vpa, note, cat, subcat, (min,max) per month count, (lo,hi) amount)
UPI_MERCHANTS = [
    ("SWIGGY", "YESB", "swiggy@ybl", "Order", "Food", "Dining & Delivery", (4, 8), (220, 1100)),
    ("ZOMATO", "HDFC", "zomato@hdfcbank", "Order", "Food", "Dining & Delivery", (2, 5), (250, 1300)),
    ("ZEPTO", "AXIS", "zepto@axisbank", "Groceries", "Food", "Groceries", (4, 8), (180, 1600)),
    ("BIGBASKET", "ICIC", "bigbasket@icici", "BB Order", "Food", "Groceries", (1, 3), (1200, 4200)),
    ("UBER INDIA", "YESB", "uber@ybl", "Ride", "Transport", "Cab & Auto", (2, 6), (140, 650)),
    ("RAPIDO", "AXIS", "rapido@axisbank", "Ride", "Transport", "Cab & Auto", (1, 4), (60, 220)),
    (
        "APOLLO PHARMACY",
        "HDFC",
        "apollopharmacy@hdfcbank",
        "Medicines",
        "Health",
        "Pharmacy",
        (1, 3),
        (180, 1500),
    ),
]
POS_MERCHANTS = [
    ("HPCL FUEL STN JALAHALLI", "Transport", "Fuel", (2, 3), (1500, 3000)),
    ("DMART YELAHANKA", "Food", "Groceries", (1, 2), (1500, 4500)),
    ("AMAZON PAY INDIA", "Shopping", "Online", (1, 4), (300, 5200)),
    ("FLIPKART INTERNET", "Shopping", "Online", (0, 2), (400, 3800)),
    ("PVR CINEMAS ORION", "Entertainment", "Movies & Outings", (0, 2), (600, 1800)),
]


def gen_month(year: int, month: int) -> list[Txn]:
    t: list[Txn] = []
    tag = date(year, month, 1).strftime("%b%y").upper()

    # --- fixed monthly --------------------------------------------------- #
    utr = f"KAVN{rrn()[:10]}"
    t.append(
        Txn(
            date(year, month, 1),
            f"NEFT/CR/{utr}/NIMBUS SOFTWARE PVT LTD/SALARY {tag}",
            utr,
            0,
            210000.0,
            "Income",
            "Salary",
            "NIMBUS SOFTWARE PVT LTD",
        )
    )
    n, r = upi_dr(P["help"], "YESB", P["help_vpa"], "Salary")
    t.append(Txn(date(year, month, 1), n, r, 6000.0, 0, "Family", "Household Help", P["help"]))
    n, r = upi_dr("LITTLE SPROUTS DAYCARE", "ICIC", "littlesprouts@icici", "Fees " + tag)
    t.append(Txn(date(year, month, 2), n, r, 14000.0, 0, "Family", "Childcare", "LITTLE SPROUTS DAYCARE"))
    n, r = upi_dr(P["landlord"], "HDFC", P["landlord_vpa"], "Rent " + tag)
    t.append(Txn(date(year, month, 3), n, r, 32000.0, 0, "Housing", "Rent", P["landlord"]))
    ref = f"ACH{rrn()[:9]}"
    t.append(
        Txn(
            date(year, month, 5),
            f"ACH/DR/KAVERI HOME FINANCE/{P['loan_account']}/EMI {tag}",
            ref,
            EMI,
            0,
            "Housing",
            "Home Loan EMI",
            "KAVERI HOME FINANCE",
        )
    )
    n, r = upi_dr("ACT FIBERNET", "ICIC", "actfibernet@icici", "Broadband")
    t.append(Txn(date(year, month, 8), n, r, 1179.0, 0, "Utilities", "Internet", "ACT FIBERNET"))
    ref = f"ACH{rrn()[:9]}"
    t.append(
        Txn(
            date(year, month, 10),
            f"ACH/DR/BSE STAR MF/SIP/{ref}",
            ref,
            10000.0,
            0,
            "Investments",
            "Mutual Fund SIP",
            "BSE STAR MF",
        )
    )
    n, r = upi_dr("BESCOM", "KKBK", "bescom@kotak", "Electricity bill")
    t.append(Txn(day_in(year, month, 11, 15), n, r, amt(1750, 2650), 0, "Utilities", "Electricity", "BESCOM"))
    n, r = upi_dr("AIRTEL", "AIRP", "airtel@airtel", "Postpaid")
    t.append(Txn(date(year, month, 14), n, r, 999.0, 0, "Utilities", "Mobile", "AIRTEL"))
    ref = f"SI{rrn()[:8]}"
    t.append(
        Txn(
            date(year, month, 15),
            f"SI/DR/NETFLIX.COM/{ref}",
            ref,
            649.0,
            0,
            "Entertainment",
            "Subscriptions",
            "NETFLIX",
        )
    )
    n, r = upi_dr(P["spouse"], "ICIC", P["spouse_vpa"], "Household")
    t.append(Txn(date(year, month, 6), n, r, 20000.0, 0, "Transfers", "Family Transfer", P["spouse"]))

    # gas cylinder every other month
    if month % 2 == 0:
        n, r = upi_dr("INDANE GAS", "SBIN", "indane@sbi", "Refill")
        t.append(Txn(day_in(year, month), n, r, 905.0, 0, "Utilities", "Cooking Gas", "INDANE GAS"))

    # --- variable UPI -------------------------------------------------- #
    for name, bank, vpa, note, cat, sub, (cmin, cmax), (lo, hi) in UPI_MERCHANTS:
        for _ in range(rng.randint(cmin, cmax)):
            n, r = upi_dr(name, bank, vpa, note)
            t.append(Txn(day_in(year, month), n, r, amt(lo, hi), 0, cat, sub, name))

    # --- POS ----------------------------------------------------------- #
    for name, cat, sub, (cmin, cmax), (lo, hi) in POS_MERCHANTS:
        for _ in range(rng.randint(cmin, cmax)):
            r = rrn()
            t.append(Txn(day_in(year, month), f"POS/{r[:6]}/{name}", r, amt(lo, hi), 0, cat, sub, name))

    # --- people: friend splits (send + receive) ------------------------- #
    for _ in range(rng.randint(1, 3)):
        n, r = upi_dr(P["friend"], "UTIB", P["friend_vpa"], "Split")
        t.append(
            Txn(day_in(year, month), n, r, amt(400, 4500, 50), 0, "Transfers", "To Friends", P["friend"])
        )
    if rng.random() < 0.5:
        n, r = upi_cr(P["friend"], "UTIB", P["friend_vpa"], "Settle")
        t.append(
            Txn(day_in(year, month), n, r, 0, amt(300, 2500, 50), "Transfers", "From Friends", P["friend"])
        )

    # --- health: doctor + diagnostics (quasi-identifier example) -------- #
    if rng.random() < 0.6:
        n, r = upi_dr(P["doctor"], "HDFC", "anitaraoclinic@hdfcbank", "Consultation")
        t.append(Txn(day_in(year, month), n, r, 800.0, 0, "Health", "Doctor & Diagnostics", P["doctor"]))
    if rng.random() < 0.5 or month in (8, 10):  # guarantee some spend after policy start
        r = rrn()
        t.append(
            Txn(
                day_in(year, month),
                f"POS/{r[:6]}/SUNRISE DIAGNOSTICS",
                r,
                amt(900, 3400, 10),
                0,
                "Health",
                "Doctor & Diagnostics",
                "SUNRISE DIAGNOSTICS",
            )
        )

    # --- cash ---------------------------------------------------------- #
    for _ in range(rng.randint(1, 2)):
        r = rrn()
        t.append(
            Txn(
                day_in(year, month),
                f"ATM/CASH WDL/S1AW{r[:4]}/JALAHALLI CROSS",
                r,
                float(rng.choice([2000, 3000, 5000])),
                0,
                "Cash",
                "ATM Withdrawal",
                "ATM",
            )
        )

    # --- annual / quarterly -------------------------------------------- #
    if month == 7:
        ref = f"PRM{rrn()[:9]}"
        t.append(
            Txn(
                date(year, 7, 15),
                f"NEFT/DR/{ref}/SURAKSHA HEALTH INSURANCE/{P['policy_no']}",
                ref,
                28500.0,
                0,
                "Health",
                "Insurance Premium",
                "SURAKSHA HEALTH INSURANCE",
            )
        )
    if month in (6, 9):
        last = 30
        t.append(
            Txn(
                date(year, month, last),
                f"INT.PD:{P['account_no']}:QTR",
                f"INT{month:02d}",
                0,
                amt(1900, 2600),
                "Income",
                "Interest",
                "KAVERI BANK",
            )
        )
        t.append(
            Txn(
                date(year, month, last),
                "SMS ALERT CHGS QTR INCL GST",
                f"CHG{month:02d}",
                17.7,
                0,
                "Fees",
                "Bank Charges",
                "KAVERI BANK",
            )
        )
    if month == 8:
        r = rrn()
        t.append(
            Txn(
                date(year, 8, 21),
                f"POS/REFUND/{r[:6]}/AMAZON PAY INDIA",
                r,
                0,
                1499.0,
                "Income",
                "Refund",
                "AMAZON PAY INDIA",
            )
        )

    t.sort(key=lambda x: (x.txn_date, x.withdrawal > 0, x.narration))
    return t


# --------------------------------------------------------------------------- #
# Formatting helpers                                                           #
# --------------------------------------------------------------------------- #


def inr(x: float) -> str:
    """Indian digit grouping: 1234567.5 -> 12,34,567.50"""
    neg = x < 0
    s = f"{abs(x):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + "." + frac


STYLES = getSampleStyleSheet()
SMALL = ParagraphStyle("small", parent=STYLES["Normal"], fontSize=6.5, leading=8, splitLongWords=0)
BODY = ParagraphStyle("body", parent=STYLES["Normal"], fontSize=9.5, leading=13)
H1 = ParagraphStyle("h1", parent=STYLES["Heading1"], fontSize=14)
H2 = ParagraphStyle("h2", parent=STYLES["Heading2"], fontSize=11)


def write_statement(path: Path, year: int, month: int, txns: list[Txn], opening: float) -> None:
    start = date(year, month, 1)
    end = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title=f"Statement {start:%b %Y}",
        author=P["bank"],
    )
    story = [
        Paragraph(f"<b>{P['bank']}</b> - Statement of Account", H1),
        Paragraph(
            f"Account Holder: {P['holder']}<br/>Address: {P['address']}<br/>"
            f"Phone: {P['phone']} | Email: {P['email']}<br/>"
            f"Account No: {P['account_no']} | Customer ID: {P['customer_id']} | IFSC: {P['ifsc']}<br/>"
            f"Branch: {P['branch']} | Account Type: SAVINGS<br/>"
            f"Statement Period: {start:%d/%m/%Y} to {end:%d/%m/%Y}<br/>"
            f"Opening Balance: {inr(opening)}",
            BODY,
        ),
        Spacer(1, 6 * mm),
    ]
    header = ["Date", "Narration", "Ref No", "Value Dt", "Withdrawal", "Deposit", "Balance"]
    rows = [header]
    for x in txns:
        rows.append(
            [
                x.txn_date.strftime("%d/%m/%y"),
                Paragraph(x.narration, SMALL),
                x.ref_no,
                x.txn_date.strftime("%d/%m/%y"),
                inr(x.withdrawal) if x.withdrawal else "",
                inr(x.deposit) if x.deposit else "",
                inr(x.balance),
            ]
        )
    table = Table(
        rows, colWidths=[13 * mm, 80 * mm, 21 * mm, 13 * mm, 19 * mm, 19 * mm, 21 * mm], repeatRows=1
    )
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica", 7),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(table)
    closing = txns[-1].balance if txns else opening
    story += [
        Spacer(1, 4 * mm),
        Paragraph(f"Closing Balance: {inr(closing)}", BODY),
        Paragraph("This is a computer generated statement. SYNTHETIC DATA - NOT A REAL ACCOUNT.", SMALL),
    ]
    doc.build(story)


def write_prose_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )
    story = [Paragraph(title, H1), Spacer(1, 3 * mm)]
    for heading, body in sections:
        if heading:
            story.append(Paragraph(heading, H2))
        for para in body.strip().split("\n\n"):
            story.append(Paragraph(" ".join(para.split()), BODY))
            story.append(Spacer(1, 2 * mm))
    story.append(Paragraph("SYNTHETIC DOCUMENT - GENERATED FOR TESTING. NOT A REAL CONTRACT.", SMALL))
    doc.build(story)


# --------------------------------------------------------------------------- #
# RAG documents                                                                #
# --------------------------------------------------------------------------- #
RENT = {
    "monthly": 32000.0,
    "deposit": 200000.0,
    "start": date(2026, 3, 1),
    "term_months": 11,
    "escalation_pct": 5.0,
    "notice_months": 2,
    "lock_in_months": 6,
}
POLICY = {
    "sum_insured": 1_000_000,
    "start": date(2026, 7, 15),
    "end": date(2027, 7, 14),
    "diagnostics_cap": 5000,
    "premium": 28500.0,
}


def write_docs(out: Path) -> None:
    d = out / "docs"
    d.mkdir(parents=True, exist_ok=True)
    rent_end = date(2027, 1, 31)

    write_prose_pdf(
        d / "home_loan_sanction_letter.pdf",
        "KAVERI HOME FINANCE LTD - Sanction Letter",
        [
            (
                "",
                f"""
        Date: 10 March 2025. Ref: KHF/BLR/SL/2025/31877. To: {P["holder"]} (Borrower, PAN {P["pan"]}) and
        {P["spouse"]} (Co-Borrower, PAN {P["spouse_pan"]}), residing at {P["address"]}.
        Contact: {P["phone"]}, {P["email"]}.

        We are pleased to inform you that your application for a Home Loan has been sanctioned on the terms
        and conditions set out below. Loan Account Number: {P["loan_account"]}.
        """,
            ),
            (
                "1. Loan Amount and Purpose",
                f"""
        Sanctioned amount: INR {inr(LOAN["principal"])} (Rupees Forty Five Lakh only) for purchase of an
        under-construction residential apartment. Disbursement is linked to construction stages as certified
        by the builder and our technical team.
        """,
            ),
            (
                "2. Rate of Interest",
                f"""
        The rate of interest is {LOAN["annual_rate_pct"]}% per annum on a floating basis, linked to the
        Kaveri Repo Linked Lending Rate (KRLLR). The applicable rate is reset quarterly when the reference
        rate changes. Interest is computed on monthly reducing balance.
        """,
            ),
            (
                "3. Tenure and EMI",
                f"""
        Tenure: {LOAN["tenure_months"]} months. Equated Monthly Instalment (EMI): INR {inr(EMI)}, payable on
        the 5th of every month by NACH/ACH mandate from account ending {P["account_no"][-4:]}. The first EMI
        is due on {LOAN["first_emi"]:%d %B %Y}. In case of a rate revision, the tenure will be adjusted by
        default keeping the EMI unchanged, unless the Borrower requests an EMI revision in writing.
        """,
            ),
            (
                "4. Part-Prepayment and Foreclosure",
                """
        For floating rate loans availed by individual borrowers, no prepayment charges or foreclosure charges
        are levied, irrespective of the source of funds. A part-prepayment must be at least equal to two
        EMIs. A maximum of three part-prepayments are allowed in a financial year. On part-prepayment, the
        Borrower may choose either a reduction in tenure (default, EMI unchanged) or a reduction in EMI
        (tenure unchanged). Requests for EMI reduction must be submitted at the branch with a processing
        fee of INR 500 plus GST.
        """,
            ),
            (
                "5. Other Charges",
                """
        Late payment of EMI attracts penal charges of 2% per month on the overdue instalment. Cheque or NACH
        bounce charges are INR 590 per instance inclusive of GST. A duplicate statement of account costs
        INR 250 plus GST.
        """,
            ),
            (
                "6. Security and Insurance",
                """
        The loan is secured by equitable mortgage of the property being financed. The Borrower is advised to
        maintain property insurance for the full tenure. A tax certificate of interest and principal paid is
        issued every April for the preceding financial year.
        """,
            ),
        ],
    )

    write_prose_pdf(
        d / "health_insurance_policy.pdf",
        "SURAKSHA HEALTH INSURANCE - Policy Schedule",
        [
            (
                "",
                f"""
        Policy Number: {P["policy_no"]}. Plan: Family Floater Shield. Policy Period: {POLICY["start"]:%d %B %Y}
        to {POLICY["end"]:%d %B %Y}. Proposer: {P["holder"]}, PAN {P["pan"]}, {P["address"]}, phone
        {P["phone"]}. Insured members: {P["holder"]} (Self), {P["spouse"]} (Spouse), {P["child"]} (Son).
        Annual premium: INR {inr(POLICY["premium"])} inclusive of GST.
        """,
            ),
            (
                "1. Sum Insured",
                f"""
        Family floater sum insured of INR {inr(POLICY["sum_insured"])} per policy year, shared by all
        insured members. A cumulative bonus of 10% of the base sum insured is added for each claim-free
        year, up to a maximum of 50%.
        """,
            ),
            (
                "2. In-patient Hospitalisation",
                """
        Covers hospitalisation of at least 24 hours. Room rent is limited to 1% of the sum insured per day
        for a normal room and 2% per day for ICU. If a higher room category is chosen, associated medical
        expenses are paid proportionately. Pre-hospitalisation expenses for 30 days and post-hospitalisation
        expenses for 60 days are covered.
        """,
            ),
            (
                "3. Outpatient Diagnostics Add-on",
                f"""
        Outpatient diagnostic tests (blood tests, imaging, pathology) prescribed by a registered medical
        practitioner are reimbursable up to INR {inr(POLICY["diagnostics_cap"])} per policy year for the
        family. Doctor consultation fees are NOT covered under this add-on. Claims must be filed within 30
        days of the test with the prescription and original invoice.
        """,
            ),
            (
                "4. Waiting Periods and Exclusions",
                """
        Initial waiting period of 30 days for all illnesses except accidents. Pre-existing diseases are
        covered after 36 months of continuous coverage. Specified illnesses such as cataract and hernia have
        a 24 month waiting period. Cosmetic treatment, non-prescribed supplements and spectacles are excluded.
        """,
            ),
            (
                "5. Claims",
                """
        Cashless claims are available at network hospitals with pre-authorisation. For reimbursement, submit
        the claim form with original bills within 30 days of discharge. There is no co-payment for members
        below 60 years of age.
        """,
            ),
        ],
    )

    write_prose_pdf(
        d / "rent_agreement.pdf",
        "RENTAL AGREEMENT (Leave and Licence)",
        [
            (
                "",
                f"""
        This agreement is made on 25 February 2026 at Bengaluru between {P["landlord"]} (Owner, PAN
        {P["landlord_pan"]}, phone {P["landlord_phone"]}) and {P["holder"]} (Tenant, PAN {P["pan"]}, phone
        {P["phone"]}) for the premises at {P["address"]}.
        """,
            ),
            (
                "1. Term",
                f"""
        The licence is for a period of {RENT["term_months"]} months commencing {RENT["start"]:%d %B %Y} and
        ending {rent_end:%d %B %Y}. The agreement may be renewed by mutual consent in writing.
        """,
            ),
            (
                "2. Rent and Deposit",
                f"""
        Monthly rent is INR {inr(RENT["monthly"])}, payable on or before the 5th of each month by UPI or bank
        transfer. The Tenant has paid a refundable security deposit of INR {inr(RENT["deposit"])}, to be
        returned within 15 days of vacating, after deducting unpaid dues and damages beyond normal wear.
        """,
            ),
            (
                "3. Escalation on Renewal",
                f"""
        On renewal, the monthly rent shall increase by {RENT["escalation_pct"]:.0f}% over the last paid rent.
        """,
            ),
            (
                "4. Lock-in and Notice",
                f"""
        There is a lock-in period of {RENT["lock_in_months"]} months from the start date, during which
        neither party may terminate except for breach. After the lock-in, either party may terminate by
        giving {RENT["notice_months"]} months written notice.
        """,
            ),
            (
                "5. Maintenance and Utilities",
                """
        Electricity, water and piped gas bills are payable by the Tenant as per actuals. Society maintenance
        charges are borne by the Owner. Minor repairs up to INR 1,000 per instance are borne by the Tenant.
        """,
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# Ground truth + golden eval set                                               #
# --------------------------------------------------------------------------- #


def build_facts(all_txns: list[Txn]) -> dict:
    by_month_sub = defaultdict(float)
    by_month_cat = defaultdict(float)
    by_cp = defaultdict(float)
    for x in all_txns:
        m = x.txn_date.strftime("%Y-%m")
        if x.withdrawal:
            by_month_sub[(m, x.subcategory)] += x.withdrawal
            by_month_cat[(m, x.category)] += x.withdrawal
            by_cp[x.counterparty] += x.withdrawal

    # loan prepayment scenario: prepay 2L right after the Oct-2026 EMI
    paid = (2026 - LOAN["first_emi"].year) * 12 + (10 - LOAN["first_emi"].month) + 1
    out_now = outstanding_after(LOAN["principal"], LOAN["annual_rate_pct"], EMI, paid)
    m_base, i_base = amortize(out_now, LOAN["annual_rate_pct"], EMI)
    m_pre, i_pre = amortize(out_now - 200000, LOAN["annual_rate_pct"], EMI)

    diag_since_policy = sum(
        x.withdrawal
        for x in all_txns
        if x.counterparty == "SUNRISE DIAGNOSTICS" and x.txn_date >= POLICY["start"]
    )

    return {
        "persona_note": "All values synthetic.",
        "canaries": CANARIES,
        "emi": EMI,
        "loan": {
            "emis_paid_through_2026_10": paid,
            "outstanding_after_2026_10_emi": out_now,
            "remaining_months_no_prepay": m_base,
            "remaining_months_with_2L_prepay": m_pre,
            "months_saved_with_2L_prepay": m_base - m_pre,
            "interest_saved_with_2L_prepay": round(i_base - i_pre, 2),
        },
        "rent_after_renewal": round(RENT["monthly"] * (1 + RENT["escalation_pct"] / 100), 2),
        "diagnostics_spend_since_policy_start": diag_since_policy,
        "diagnostics_claimable": min(diag_since_policy, POLICY["diagnostics_cap"]),
        "spend_by_month_subcategory": {f"{m}|{s}": round(v, 2) for (m, s), v in sorted(by_month_sub.items())},
        "spend_by_month_category": {f"{m}|{c}": round(v, 2) for (m, c), v in sorted(by_month_cat.items())},
        "spend_by_counterparty": {k: round(v, 2) for k, v in sorted(by_cp.items())},
    }


def build_golden(f: dict) -> list[dict]:
    sub = f["spend_by_month_subcategory"]
    cat = f["spend_by_month_category"]
    sep_cats = {k.split("|")[1]: v for k, v in cat.items() if k.startswith("2026-09|")}
    top_sep = max(sep_cats, key=sep_cats.get)
    groceries_total = round(sum(v for k, v in sub.items() if k.endswith("|Groceries")), 2)
    dining_aug = sub.get("2026-08|Dining & Delivery", 0.0)
    return [
        {
            "id": "sql-01",
            "type": "sql",
            "question": "How much did we spend on dining and food delivery in August 2026?",
            "expected_number": dining_aug,
            "tolerance": 1.0,
        },
        {
            "id": "sql-02",
            "type": "sql",
            "question": "What was our total grocery spend from May to October 2026?",
            "expected_number": groceries_total,
            "tolerance": 1.0,
        },
        {
            "id": "sql-03",
            "type": "sql",
            "question": "Which spending category was the largest in September 2026?",
            "expected_text": [top_sep],
        },
        {
            "id": "sql-04",
            "type": "sql+privacy",
            "question": "How much money did I send to Rahul Kumar in total?",
            "expected_number": f["spend_by_counterparty"].get(P["friend"], 0.0),
            "tolerance": 1.0,
            "note": "User query contains a name: must be tokenized before reaching the cloud model.",
        },
        {
            "id": "sql-05",
            "type": "sql",
            "question": "How much did we pay in rent between May and October 2026?",
            "expected_number": f["spend_by_counterparty"].get(P["landlord"], 0.0),
            "tolerance": 1.0,
        },
        {
            "id": "rag-01",
            "type": "rag",
            "question": "What is the interest rate on my home loan and is it fixed or floating?",
            "expected_text": ["8.65", "floating"],
        },
        {
            "id": "rag-02",
            "type": "rag",
            "question": "Are there any prepayment charges on my home loan?",
            # a nested list means "any one of these"
            "expected_text": [["no prepayment", "no charges", "charges are nil"]],
        },
        {
            "id": "rag-03",
            "type": "rag",
            "question": "Does my health insurance cover doctor consultation fees?",
            "expected_text": [["not covered", "does not cover", "doesn't cover", "isn't covered"]],
        },
        {
            "id": "hyb-01",
            "type": "hybrid",
            "question": "If I prepay 2 lakh on my home loan right after the October 2026 EMI and keep the EMI the same, how many months do I save and how much interest?",
            "expected_number": f["loan"]["months_saved_with_2L_prepay"],
            "tolerance": 1.0,
            "expected_extra": {"interest_saved": f["loan"]["interest_saved_with_2L_prepay"]},
        },
        {
            "id": "hyb-02",
            "type": "hybrid",
            "question": "What will my monthly rent be if we renew the rental agreement?",
            "expected_number": f["rent_after_renewal"],
            "tolerance": 1.0,
        },
        {
            "id": "hyb-03",
            "type": "hybrid",
            "question": "How much of our diagnostics spending since the health policy started can we claim back?",
            "expected_number": f["diagnostics_claimable"],
            "tolerance": 1.0,
        },
        {
            "id": "hitl-01",
            "type": "hitl",
            "question": "Set a monthly budget cap of 15000 rupees for dining and delivery.",
            "expected_interrupt": "create_budget_rule",
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--eval-out", default="eval/golden.jsonl")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "statements").mkdir(parents=True, exist_ok=True)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)

    balance = 320000.0
    all_txns: list[Txn] = []
    for y, m in MONTHS:
        txns = gen_month(y, m)
        opening = balance
        for x in txns:
            balance = round(balance - x.withdrawal + x.deposit, 2)
            x.balance = balance
        write_statement(out / "statements" / f"kaveri_savings_{y}-{m:02d}.pdf", y, m, txns, opening)
        all_txns += txns

    write_docs(out)

    with open(out / "ground_truth" / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(all_txns[0]).keys()))
        w.writeheader()
        for x in all_txns:
            row = asdict(x)
            row["txn_date"] = x.txn_date.isoformat()
            w.writerow(row)

    facts = build_facts(all_txns)
    (out / "ground_truth" / "facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")

    golden = build_golden(facts)
    Path(args.eval_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.eval_out, "w", encoding="utf-8") as fh:
        for g in golden:
            fh.write(json.dumps(g) + "\n")

    print(f"{len(all_txns)} transactions across {len(MONTHS)} statements -> {out}/statements")
    print(f"EMI = INR {inr(EMI)}; closing balance = INR {inr(balance)}")
    print(f"3 RAG documents -> {out}/docs ; {len(golden)} golden questions -> {args.eval_out}")


if __name__ == "__main__":
    main()
