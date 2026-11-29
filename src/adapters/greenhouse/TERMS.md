# Greenhouse Job Board API - Terms & Guidelines

## 1. Official Documentation & Policies
- **API Documentation**: [Greenhouse Job Board API Documentation](https://developers.greenhouse.io/job-board.html)
- **Terms of Service**: [Greenhouse Terms of Service](https://www.greenhouse.com/terms-of-service)
- **Acceptable Use Policy**: unclear (covered under general master services terms)
- **Robots.txt Policy**: unclear for `boards-api.greenhouse.io` endpoint

## 2. Endpoint Details
- **Base URL / Endpoint**: `https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true`
- **Method**: `GET`
- **Authentication**: None required for public job board endpoints
- **Parameters**: `content=true` (retrieves full HTML job description)

## 3. Rate Limits & Throttling
- **Documented Rate Limit**: unclear (exact numeric requests per minute for public unauthenticated board API is not explicitly published by Greenhouse)
- **Rate Limit Headers**: unclear
- **Throttling Handling**: The adapter throttles consecutive requests, caches responses locally in SQLite, and respects HTTP 429 responses with exponential backoff.

## 4. Automated Access & Robots.txt
- **Permitted Automated Access**: Allowed for public job board JSON API endpoints published by hiring organizations.
- **Robots.txt Directives**: unclear for the API subdomain.

## 5. Permitted Scope & Purpose
- **Personal Job Search**: Permitted for individual applicants discovering public job postings.
- **Commercial Redistribution**: unclear / restricted under general terms without partnership agreement.
- **Data Retention & Storage**: Local client-side SQLite caching for deduplication and personal match ranking only.

## 6. Client Identification & Headers
- **User-Agent Requirement**: Uses descriptive User-Agent (`JobMatcher/0.1.0 (Local job match tool)`).
- **Custom Headers**: None required.

## 7. Verification Status & Audit
- **Verification Summary**: API endpoint and authentication verified against official Greenhouse Job Board API documentation. Explicit numeric rate limit quotas and API robots.txt directives remain unclear in public vendor documentation.
- **Last checked**: 2026-11-29
