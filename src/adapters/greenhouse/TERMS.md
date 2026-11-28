# Greenhouse Job Board API - Terms & Guidelines

## Official Documentation & Terms
- **API Documentation**: [Greenhouse Job Board API Documentation](https://developers.greenhouse.io/job-board.html)
- **Greenhouse Terms of Service**: [Greenhouse Terms of Service](https://www.greenhouse.com/terms-of-service)

## Usage Guidelines & Rate Limits
- **Endpoint**: `https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true`
- **Authentication**: None required for public job board endpoints.
- **Rate Limiting**: Greenhouse enforces IP-level rate limiting on the job board API. To remain compliant and polite:
  - Always identify the client using a descriptive `User-Agent`.
  - Introduce delays between consecutive company board requests.
  - Cache responses locally in SQLite to avoid redundant requests.
- **Scope**: Only access publicly available job listings published by companies using Greenhouse for public recruitment.
