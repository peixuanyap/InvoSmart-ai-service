# samples/

Receipt and invoice images used by the end-to-end tests in `tests/test_api.py`
and by `debug_single.py`.

**These files are not committed.** They are real documents and carry personal
data — names, masked card numbers, membership IDs. `.gitignore` excludes
everything in this folder.

The tests that use them are guarded with `pytest.mark.skipif(...exists())`, so
`python -m pytest -q` passes on a fresh clone; those three end-to-end tests
simply skip.

Expected filenames:

| file | document |
|---|---|
| `caring_receipt.jpeg` | Caring Pharmacy thermal receipt |
| `watsons.png`         | Watsons thermal receipt |
| `invoice_testing.png` | SQL Accounting formal tax invoice |
| `receipt_photo.png`   | synthetic receipt used by the field evaluator |
