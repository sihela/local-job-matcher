# Supported Job Sources

This document lists each supported job source, how to find and configure company slugs for it, how its fields are normalized, and its known limitations. Legal and acceptable-use notes live in each adapter's own `TERMS.md` (linked under each source below).

**Adding a source:** See [CONTRIBUTING.md](../CONTRIBUTING.md) for the adapter interface, compliance rules, and PR checklist.

---

## Greenhouse

- **How to find a company's slug:** Look at the company's Greenhouse careers page URL and take the path segment after `boards.greenhouse.io/` or `job-boards.greenhouse.io/` (preserving case).
- **Endpoint host:** `boards-api.greenhouse.io`
- **Dates:** Uses `first_published` (labelled `"published"` in reports), falling back to `updated_at` (labelled `"updated"`). If neither is present, the date is omitted and shown as `"date unknown"`.
- **Location and remote:** Reads free text from `location.name`, falling back to the first non-empty `offices[].location` and then `offices[].name`. The API has no remote field, so `remote` is inferred from the job title and location using word-boundary matching (`hybrid` maps to unknown, `remote` maps to true, and explicit on-site/in-office/in-person wording maps to false).
- **Descriptions:** HTML that arrives entity-escaped once (decoded before stripping tags via `clean_html(..., escaped=True)`). A board's shared intro and conclusion text may be included by the employer in every job description.
- **Known limitations:** A single request returns a company's entire job board, so large boards produce large responses; there is no server-side date or keyword filtering. Some companies embed or host the board on their own domain, so the Greenhouse slug may not appear in public job URLs.
- **Terms notes:** [src/adapters/greenhouse/TERMS.md](../src/adapters/greenhouse/TERMS.md)

---

## Lever

- **How to find a company's slug:** Look at the company's Lever careers page URL and take the path segment after `jobs.lever.co/` (preserving case).
- **Endpoint host:** `api.lever.co` (global instance only; the EU instance is not supported yet).
- **Dates:** Uses `createdAt` (epoch milliseconds, labelled `"created"` in reports). This field is undocumented in the official Lever Postings API docs, so some postings may lack it and show `"date unknown"`.
- **Location and remote:** Reads `categories.location`, falling back to the first non-empty entry in `categories.allLocations`. Reads the top-level `workplaceType` field (`remote` maps to true, `on-site` maps to false, and `hybrid` maps to unknown). When `workplaceType` is `unspecified` or missing, falls back to word-boundary matching on the title and location (`hybrid` maps to unknown, `remote` to true, explicit on-site wording to false, otherwise unknown).
- **Descriptions:** Prefers `descriptionPlain` (falling back to HTML `description`), then appends `lists` (section header plus cleaned HTML content) and `additionalPlain` (falling back to HTML `additional`), deduplicating parts that already appear in the description. Real HTML is cleaned with `clean_html(..., escaped=False)` so literal entities such as `&lt;` survive as text.
- **Known limitations:** Paginated with `skip` and `limit` (capped per company in code, with an early stop if a page repeats IDs); no server-side date filter or full-text search. Only the global instance is supported (EU-hosted Lever boards use a different base URL and are not supported yet).
- **Terms notes:** [src/adapters/lever/TERMS.md](../src/adapters/lever/TERMS.md)
