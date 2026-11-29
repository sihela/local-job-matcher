# Greenhouse: Terms Notes

- **Endpoint used:** `GET https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true`
- **Official docs:** https://developers.greenhouse.io/job-board.html
- **Legal documents reviewed:** https://www.greenhouse.com/legal (Master Subscription Agreement, dated Feb 1, 2026, and the legal hub list)
- **Last checked:** 2026-11-29
- **Auth/API key required:** No. Per the docs, only the application-submission POST requires authentication; this adapter never uses it.
- **Rate limits:** The docs say requests may be rate limited but publish no numbers. Adapter throttles requests, honors HTTP 429 and 5xx errors with exponential backoff and numeric Retry-After, and caches responses locally in SQLite.
- **Automated access / robots.txt:** Not addressed in the docs; robots.txt for the API host was not reviewed.
- **Terms that apply to third-party readers of public boards:** None found. The MSA is a contract with paying customers and does not address this use. Its API fair-use clause (4(d)) is followed voluntarily as a guideline (no excessive or degrading usage).
- **Attribution required:** None stated.
- **Commercial use:** Unclear. This tool is for personal, local use only.
- **Redistribution:** Unclear. Job content belongs to the hiring companies. The tool does not redistribute descriptions; reports link to the original posting instead.
- **Caching/storage:** Local SQLite cache on the user's machine only, for deduplication and ranking.
- **User-Agent:** `JobMatcher/0.1.0 (+https://github.com/<your-username>/jobmatcher)`
- **Notes:** The docs describe this API as intended for building a company's own careers page. Use by third parties is not explicitly addressed either way, so this adapter is limited to personal, low-volume use. Re-check if Greenhouse changes its terms or API docs.
- **Status:** OK for personal local use (no explicit third-party terms found)
