# evaluate/data/

Real receipts and their correct values, used by `python -m evaluate.evaluate_fields`.

**This folder is not committed** (see `.gitignore`). Real receipts carry
personal data, and so do their correct values and OCR text: customer names,
addresses, membership and order numbers.

For each receipt, add:

| File | Content |
|---|---|
| `receipt_NN.png` / `.jpg` / `.jpeg` | The image |
| `receipt_NN.json` | The correct values. Leave out any field the receipt does not print. |
| `receipt_NN.txt` | Optional: the OCR text, kept for reference |

Example `receipt_NN.json`:

```json
{
  "supplier_name": "KEDAI MAJU SDN BHD",
  "registration_no": "201901000001",
  "invoice_number": "INV-1001",
  "issue_date": "2025-01-03",
  "subtotal": "30.00",
  "total_payable": "32.00",
  "items": [
    {"description": "MILO 1KG", "quantity": 1, "unit_price": 25.00,
     "total_excluding_tax": 25.00, "classification_code": "022"}
  ]
}
```

Keep a few receipts with NEW layouts that the rules were never tuned on.
Their score is the honest accuracy figure for the report.
