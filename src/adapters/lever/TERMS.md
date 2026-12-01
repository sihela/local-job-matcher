# Lever: Terms Notes

- **Endpoint used:** `GET https://api.lever.co/v0/postings/{site}?mode=json&skip=X&limit=Y` (global instance; EU instance uses a different base URL, see README)
- **Official docs:** https://github.com/lever/postings-api
- **Terms reviewed:** Lever Terms of Service (last updated Aug 25, 2023) https://www.lever.co/legal/terms-of-service
- **Last checked:** 2026-11-29
- **Auth/API key required:** No for reading published postings. This adapter never uses the application POST endpoint or the authenticated Data API (`api.lever.co/v1`).
- **Rate limits:** The docs state no limit for reading postings. The documented limits (2 POSTs/second for applications; 10 requests/second per key for the Data API) do not apply to this adapter. Adapter throttles requests, honors HTTP 429 with exponential backoff, and caches responses locally.
- **Automated access / robots.txt:** The docs acknowledge that published postings are publicly viewable and may be scraped by third parties. robots.txt for the API host was not reviewed.
- **Terms that apply to third-party readers of public postings:** None found. The Terms of Service govern customers under an Order Form and do not address this use.
- **Attribution required:** None stated.
- **Commercial use:** Unclear. This tool is for personal, local use only.
- **Redistribution:** Unclear. Job content belongs to the hiring companies. Reports link to the original posting instead of copying descriptions.
- **Caching/storage:** Local SQLite cache on the user's machine only.
- **User-Agent:** `JobMatcher/0.1.0 (+https://github.com/sihela/local-job-matcher)`
- **Notes:** The API is documented as a way to build a company's own job site. Documented fields include no posting date; the age filter treats missing dates as `date_unknown`. Re-check if Lever changes its docs or terms.
- **Status:** OK for personal local use (no explicit third-party terms found)
