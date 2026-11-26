# Review screen API: click-to-correct

This is what an InvoSmart review screen (Angular, through Node) needs in order
to let users correct a document by **pointing at it**, so that the AI service
learns the layout. `app/static/review.html` (`/debug/review`) is a complete
working example in plain JavaScript; copy its behaviour.

When the service is deployed with `AI_SERVICE_TOKEN` set, every call below must
carry the same value in the `X-AI-Token` header (the InvoSmart backend adds it).

## 1. Read the document with its page

```
POST /extract?page=true        (multipart: file)
```

The response is the normal `/extract` response plus `page`:

```json
{
  "extraction_id": "9d750176e9934fd2bfee4533cae82bc4",
  "fields": { "invoice_number": {"value": "800-123-4567", "confidence": 60, "source": "position", ...}, ... },
  "items":  [ {"description": "Tier Letter Tray", "quantity": 3, ...}, ... ],
  "learning": {"template": "", "template_fields": [], "labels_applied": [], ...},
  "page": {
    "width": 800, "height": 1128,
    "image": "data:image/jpeg;base64,...",
    "image_scale": 1.0,
    "words": [["PLANERGY", 72, 40, 380, 92], ["PO", 470, 170, 492, 190], ...],
    "field_words": {"supplier_name": [12, 13], "total_payable": [160], ...},
    "item_words":  [{"description": [101, 102], "quantity": [104], "unit_price": [105],
                     "total_excluding_tax": [107], "item_code": [103]}, ...]
  }
}
```

| Key | Meaning |
|---|---|
| `page.image` | The page the words were read from (cleaned photo, screenshot, or rendered PDF) |
| `page.words[i]` | Word **i**: `[text, x0, y0, x1, y1]` in page coordinates. **i is the word id** used everywhere below. |
| `page.image_scale` | Multiply a word box by this to get image pixels |
| `page.field_words` | The words each field was read from: highlight these |
| `page.item_words[n]` | The same for item **n**, per part |
| `learning.template` | `"id"`, `"name"` or `"layout"` when a learned layout was used, `""` when not |
| `learning.template_fields` | Fields whose value came from the learned layout |

Store `extraction_id` with the draft invoice. The snapshot behind it is kept
for 30 days.

## 2. Let the user point

- **Draw the image**, with a clickable rectangle over every word.
- **Select a field:** the user selects a field (or an item cell), then clicks
  words or drags a box around them.
- **Fill the value:** the field's value becomes those words joined with a
  space, and you keep their ids.
- **Typing:** still allowed for a value that is not printed. Send no `words`
  for it.

## 3. Save

```
POST /corrections
```

```json
{
  "extraction_id": "9d750176e9934fd2bfee4533cae82bc4",
  "supplier_name": "Taylor Dickens",
  "fields": {
    "supplier_name":  {"extracted": "Purchase Order", "corrected": "Taylor Dickens", "words": [31, 32]},
    "invoice_number": {"extracted": "800-123-4567",   "corrected": "PO00495",        "words": [7]},
    "total_payable":  {"extracted": "228.47",          "corrected": null,             "words": [160]}
  },
  "items": [
    {"description": "Tier Letter Tray", "corrected_description": "3 Tier Letter Tray",
     "extracted_code": "022", "corrected_code": "022",
     "words": {"description": [100, 101, 102, 103], "quantity": [105], "unit_price": [106],
               "total_excluding_tax": [108], "item_code": [104]}}
  ]
}
```

Rules:

- **`corrected`:** the new value, or `null` when the user confirmed the
  extracted one.
- **`words`:** the ids the user pointed at. For a confirmed field, send the
  ids from `page.field_words`. If you leave `words` out, the service uses them
  itself, as long as the value is unchanged.
- **Send every field the document has**, not only the changed ones.
  Confirmations teach too.
- **Leave out** rows the user marked "not an item".

The response says what was learned:

```json
{
  "layout_learning": "ok",
  "layout_learned": {
    "fields":  [{"field": "invoice_number", "rel": "left", "anchor": "po no", "pointed": true}, ...],
    "labels":  [{"label": "order total", "family": "total"}],
    "columns": [{"part": "quantity", "column": "qty"}],
    "template": {"keys": ["name:taylor dickens"], "fixed_words": 23},
    "training_record": "own_corr_9d750176e9934fd2bfee4533cae82bc4"
  }
}
```

| `rel` | Learned as |
|---|---|
| `left` | The value follows a label on the same line (`anchor`, e.g. "po no") |
| `above` | The value is under a heading, in its column (`anchor`, e.g. "supplier") |
| `pos` | No label: the value's position on the page |

## 4. What happens next time

The next document with that layout is recognised in one of two ways:

- **By printed ID or name:** its registration no., SST, TIN or supplier name.
- **By its fixed words** (labels, headings, table header), even when the
  supplier name is misread or the supplier is a different one.

Learned values come back with source `template`, at confidence 86 after one
correction and 92 after two or more. The rules' own reading is kept as a
candidate. A newer correction of the same field replaces the old rule. Money
still has to pass the arithmetic checks.

## 5. Admin

| Call | Does |
|---|---|
| `GET /learning/labels` | Everything learned: per layout, its fields, labels, columns and fixed words |
| `POST /learning/forget` `{"label": "grand sum"}` | Remove one bill label everywhere |
| `POST /learning/forget-template` `{"key": "name:taylor dickens"}` | Remove a whole learned layout |

Learning is shared by all companies using the service. Expose these admin
calls only to administrators, never to company users.
