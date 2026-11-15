"""
Stage 7 — one verdict the person can act on.

`needs_review` is a list of field keys.  That is the right output for the
Angular form, which uses it to put a warning badge on the right input, and
the wrong output for the person holding the receipt, who wants to know one
thing: can I submit this, or do I have to fix something first?

This module turns everything the pipeline already computed — field
confidences, the arithmetic checks, unparsed lines, image quality — into a
score out of 100, one of three verdicts, and a list of reasons written in
the words a small-business owner would use.

The weights express a deliberate order of severity for an LHDN submission:

  a failed arithmetic check is the worst thing here.  A document whose
  totals do not add up will be rejected by MyInvois, and unlike a missing
  TIN the user cannot fix it by typing — something was misread.

  a missing MANDATORY field is next: the submission cannot be made at all.

  a missing OPTIONAL field (no TIN printed on a petty-cash receipt, say) is
  normal and costs almost nothing.

  low confidence on a field that WAS found is a prompt to check, not a
  defect — the value may well be right.

Nothing here invents a judgement the pipeline did not already make; it only
aggregates and translates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Fields LHDN requires on every e-invoice.  A receipt that does not print one
# (most do not print a TIN) still needs the user to supply it before the
# document can be submitted, so a miss is reported rather than excused.
MANDATORY = ("supplier_name", "issue_date", "total_payable", "total_excluding_tax")
# Nice to have: their absence usually means the receipt simply does not carry
# them, which is not the user's problem to solve.
OPTIONAL = ("tin", "registration_no", "sst", "supplier_phone", "buyer_name", "buyer_phone",
            "supplier_address", "buyer_address", "shipping_name", "shipping_address",
            "issue_time", "tax_rate", "discount_amount", "charge_amount")

# Sources that mean "this was READ off the page". A value the pipeline
# DERIVED or DEFAULTED (currency MYR, tax type 02, rounding 0.00) scores low
# by nature, not because the reading was shaky, so asking the user to check it
# on every single receipt trains them to ignore the prompt.
READ_SOURCES = {"printed", "summed", "anchor", "pattern", "pattern+repair", "position", "memory", "llm"}

W_FAILED_CHECK = 25
W_MISSING_MANDATORY = 20
W_MISSING_OPTIONAL = 5          # flat, not per field — see below
W_LOW_CONFIDENCE = 4
W_UNPARSED_LINE = 8
W_NO_ITEMS = 15
W_QUALITY_WARNING = 5
W_UNREADABLE = 60

READY, MINOR, REVIEW = "ready_to_submit", "needs_minor_fixes", "needs_review"

# Field keys as a person would say them.
LABELS = {
    "supplier_name": "supplier name", "tin": "supplier TIN", "registration_no": "registration number",
    "sst": "SST number", "invoice_number": "invoice number", "issue_date": "invoice date",
    "issue_time": "invoice time", "buyer_name": "buyer name", "supplier_phone": "supplier phone",
    "buyer_phone": "buyer phone", "supplier_address": "supplier address", "buyer_address": "buyer address",
    "shipping_name": "shipping recipient", "shipping_address": "shipping address",
    "currency": "currency", "payment_mode": "payment method", "tax_type_code": "tax type",
    "subtotal": "subtotal", "discount_amount": "discount", "charge_amount": "charges",
    "total_excluding_tax": "total before tax", "total_tax_amount": "tax amount",
    "total_including_tax": "total including tax", "rounding_amount": "rounding",
    "total_payable": "total payable", "tax_rate": "tax rate",
}

CHECK_REASONS = {
    "items_sum_equals_subtotal": "The line items do not add up to the printed subtotal",
    "model_agrees_total_payable": "The AI layout model reads a different amount payable — check the total",
    "llm_agrees_total_payable": "The local AI model reads a different amount payable — check the total",
    "excl_plus_tax_plus_rounding_equals_payable": "The totals do not add up to the amount payable",
    "paid_minus_change_equals_payable": "The amount paid minus change does not match the total",
    "item_count_matches": "The number of items found differs from the count printed on the receipt",
    "unexplained_gap": "There is an unexplained gap between the items and the total — a line may be missing",
    "items_sum_mismatch_unresolved": "The items still do not add up to the total after repair — an item was probably missed",
    "line_tax_equals_bill_tax": "The tax on the individual lines does not match the tax printed at the bottom",
    "repaired_line_amount": "One line's amount was corrected to make the totals balance — please confirm it",
    "tax_derived_from_gap": "The tax amount was inferred from the difference between the total and the items",
    "tax_inside_printed_total": "The line amounts were read as already including tax",
}


def _label(key: str) -> str:
    return LABELS.get(key, key.replace("_", " "))


@dataclass
class Readiness:
    score: int
    verdict: str
    headline: str
    reasons: list[str] = field(default_factory=list)
    fix_first: list[str] = field(default_factory=list)   # field keys for the UI to focus

    def dict(self) -> dict:
        return {"score": self.score, "verdict": self.verdict, "headline": self.headline,
                "reasons": self.reasons, "fix_first": self.fix_first}


def assess(payload: dict, quality: dict | None = None,
           low_confidence: float = 75.0) -> Readiness:
    """
    payload: the dict returned by extract_all() (plus classification).
    quality: the dict from quality.QualityReport, if the upload was an image.
    """
    fields = payload.get("fields", {})
    items = payload.get("items", [])
    checks = payload.get("checks", [])
    unparsed = payload.get("unparsed_items", [])

    score = 100
    reasons: list[str] = []
    fix_first: list[str] = []

    # 1. Arithmetic that does not reconcile — the most serious signal.
    for c in checks:
        if c.get("ok"):
            continue
        score -= W_FAILED_CHECK
        reasons.append(CHECK_REASONS.get(c["name"], f"Check failed: {c['name']}"))

    # 2. Mandatory fields.
    for key in MANDATORY:
        f = fields.get(key)
        if f is None or f.get("value") in (None, ""):
            score -= W_MISSING_MANDATORY
            reasons.append(f"The {_label(key)} could not be read — LHDN requires it")
            fix_first.append(key)

    # 3. Optional fields: mention them once, together, not one reason each.
    missing_optional = [k for k in OPTIONAL
                        if (fields.get(k) or {}).get("value") in (None, "")]
    if missing_optional:
        # A flat, small penalty however many are missing. A thermal receipt
        # legitimately prints none of these; listing six things the paper never
        # carried should inform the user, not condemn the document.
        score -= W_MISSING_OPTIONAL
        names = ", ".join(_label(k) for k in missing_optional[:4])
        more = f" and {len(missing_optional) - 4} more" if len(missing_optional) > 4 else ""
        reasons.append(f"Not printed on this receipt: {names}{more}")

    # 4. Found, but not confidently.
    shaky = [k for k, f in fields.items()
             if f.get("value") not in (None, "")
             and f.get("confidence", 0) < low_confidence
             and f.get("source") in READ_SOURCES]
    if shaky:
        score -= W_LOW_CONFIDENCE * min(len(shaky), 3)
        names = ", ".join(_label(k) for k in shaky[:4])
        reasons.append(f"Please double-check: {names}")
        fix_first.extend(shaky[:4])

    # 5. Line items.
    if not items:
        score -= W_NO_ITEMS
        reasons.append("No line items were found")
    if unparsed:
        score -= W_UNPARSED_LINE * min(len(unparsed), 3)
        reasons.append(f"{len(unparsed)} line(s) on the receipt could not be read as items")
    weak_items = [i for i in items if i.get("confidence", 100) < low_confidence]
    if weak_items:
        reasons.append(f"{len(weak_items)} item(s) need checking")

    # 6. The photograph itself.
    if quality:
        if not quality.get("usable", True):
            score -= W_UNREADABLE
            reasons.insert(0, "The photo is too blurred to read reliably — please take another")
        elif quality.get("warnings"):
            score -= W_QUALITY_WARNING * min(len(quality["warnings"]), 3)
            reasons.append("Photo quality: " + "; ".join(quality["warnings"]))

    score = max(0, min(100, score))
    if score >= 85:
        verdict, headline = READY, "Ready to submit"
    elif score >= 55:
        verdict, headline = MINOR, "Nearly there — a few things to check"
    else:
        verdict, headline = REVIEW, "Needs review before submitting"

    # Keep the order the UI should walk, without duplicates.
    seen: set[str] = set()
    ordered = [k for k in fix_first if not (k in seen or seen.add(k))]
    return Readiness(score=score, verdict=verdict, headline=headline,
                     reasons=reasons, fix_first=ordered)
