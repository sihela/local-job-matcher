# Lever Postings API - Terms & Guidelines

## 1. Official Documentation & Policies
- **API Documentation**: [Lever Postings API Documentation (GitHub)](https://github.com/lever/postings-api)
- **Terms of Service**: [Lever Terms of Service](https://www.lever.co/terms-of-service)
- **Acceptable Use Policy**: unclear (governed by general Lever terms of service)
- **Robots.txt Policy**: unclear for `api.lever.co`

## 2. Endpoint Details
- **Base URL / Endpoint**: `https://api.lever.co/v0/postings/{site}?mode=json`
- **Method**: `GET`
- **Authentication**: None required for public postings
- **Parameters**: `mode=json` (returns full posting details in JSON format)

## 3. Rate Limits & Throttling
- **Documented Rate Limit**: 10 requests per minute per IP address (per Lever Postings API documentation)
- **Rate Limit Headers**: unclear if returned on unauthenticated public endpoint
- **Throttling Handling**: The adapter introduces polite pacing between company requests, caches results locally in SQLite, and implements backoff on HTTP 429 status.

## 4. Automated Access & Robots.txt
- **Permitted Automated Access**: Official public Postings API explicitly provided for programmatic access to company job feeds.
- **Robots.txt Directives**: unclear

## 5. Permitted Scope & Purpose
- **Personal Job Search**: Permitted for individual candidate job discovery.
- **Commercial Redistribution**: unclear / restricted under general terms without partnership agreement.
- **Data Retention & Storage**: Local client-side SQLite caching for personal match evaluation only.

## 6. Client Identification & Headers
- **User-Agent Requirement**: Uses descriptive User-Agent (`JobMatcher/0.1.0 (Local job match tool)`).
- **Custom Headers**: None required.

## 7. Verification Status & Audit
- **Verification Summary**: Endpoint structure and numeric rate limit (10 req/min/IP) verified against Lever GitHub Postings API documentation. API robots.txt directives and unauthenticated rate-limit response headers remain unclear.
- **Last checked**: 2026-11-29
