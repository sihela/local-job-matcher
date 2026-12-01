# Lever: Terms Notes

- **Endpoint used:** `GET https://api.lever.co/v0/postings/{site}?mode=json&skip=X&limit=Y` (global instance only; EU instance uses a different base URL, see README)
- **Official docs:** https://github.com/lever/postings-api
- **Terms reviewed:** Lever Terms of Service (last updated Aug 25, 2023) https://www.lever.co/legal/terms-of-service
- **Last checked:** 2026-11-29
- **Auth/API key required:** No for reading published postings. This adapter never uses the application POST endpoint or the authenticated Data API (`api.lever.co/v1`).
- **Rate limits:** The docs state no limit for reading postings. The documented limits (2 POSTs/second for applications; 10 requests/second per key for the Data API) do not apply to this adapter. Adapter throttles requests (1.0s default delay before network requests), honors HTTP 429 and 5xx errors with exponential backoff (max 3 retries, numeric Retry-After, capped at 30s), and caches valid responses locally in SQLite.
- **Automated access / robots.txt:** The docs acknowledge that published postings are publicly viewable and may be scraped by third parties. robots.txt for the API host was not reviewed.
- **Terms that apply to third-party readers of public postings:** None found. The Terms of Service govern customers under an Order Form and do not address this use.
- **Attribution required:** None stated.
- **Commercial use:** Unclear. This tool is for personal, local use only.
- **Redistribution:** Unclear. Job content belongs to the hiring companies. Reports link to the original posting instead of copying descriptions.
- **Caching/storage:** Local SQLite cache (per page URL) on the user's machine only.
- **User-Agent:** `JobMatcher/0.1.0 (+https://github.com/sihela/local-job-matcher)`
- **Notes:** The API is documented as a way to build a company's own job site. This adapter paginates with `skip` and `limit=100` (up to 50 pages per company) against the global instance only. `createdAt` is not in the official docs but is present in observed responses; postings without it are treated as `date_unknown` by the age filter. Re-check if Lever changes its docs or terms.
- **Status:** OK for personal local use (no explicit third-party terms found)
