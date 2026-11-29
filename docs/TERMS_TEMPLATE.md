# Job Source Adapter Terms & Compliance Template

This template must be used when adding or updating any job source adapter in `src/adapters/<source>/TERMS.md`.

> **Note on Verification:**
> Any field, policy, or constraint that cannot be directly confirmed through official vendor documentation or explicit statements must be marked as `"unclear"`. Do not guess or make assumptions.

---

# [Source Name] - Terms & API Guidelines

## 1. Official Documentation & Policies
- **API Documentation**: [URL to official API documentation or Developer portal]
- **Terms of Service**: [URL to official Terms of Service / Master Services Agreement]
- **Acceptable Use Policy (AUP)**: [URL to AUP or Privacy Policy, or "unclear"]
- **Robots.txt Policy**: [URL to official robots.txt or "unclear"]

## 2. Endpoint Details
- **Base URL / Endpoint**: `https://...`
- **Method**: `GET`
- **Authentication**: [None / API Key / Token / OAuth]
- **Parameters**: [Document query parameters used by the adapter]

## 3. Rate Limits & Throttling
- **Documented Rate Limit**: [e.g. "10 requests per minute per IP", or "unclear"]
- **Rate Limit Headers**: [e.g. `X-RateLimit-Remaining` or "unclear"]
- **Throttling Handling**: [e.g. "Honor HTTP 429 Retry-After, exponential backoff, local SQLite caching"]

## 4. Automated Access & Robots.txt
- **Permitted Automated Access**: [Explicitly allowed / Not mentioned / "unclear"]
- **Robots.txt Directives**: [Allowed paths, Disallow paths, or "unclear"]

## 5. Permitted Scope & Purpose
- **Personal Job Search**: [Allowed / Not prohibited / "unclear"]
- **Commercial Redistribution**: [Prohibited / Requires partnership / "unclear"]
- **Data Retention & Storage**: [Local caching for matching permitted / "unclear"]

## 6. Client Identification & Headers
- **User-Agent Requirement**: [Descriptive User-Agent header with contact or project info]
- **Custom Headers**: [Any specific headers required, or "None"]

## 7. Verification Status & Audit
- **Verification Summary**: [Brief summary of verified vs. unclear items]
- **Last checked**: YYYY-MM-DD
