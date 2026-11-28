# Lever Postings API - Terms & Guidelines

## Official Documentation & Terms
- **API Documentation**: [Lever Postings API Documentation (GitHub)](https://github.com/lever/postings-api)
- **Lever Terms of Service**: [Lever Terms of Service](https://www.lever.co/terms-of-service)

## Usage Guidelines & Rate Limits
- **Endpoint**: `https://api.lever.co/v0/postings/{site}?mode=json`
- **Authentication**: None required for public job postings.
- **Rate Limiting**:
  - Lever rate limits public postings API requests (typically 10 requests per minute per IP).
  - Callers must pace requests and handle `429 Too Many Requests` responses.
  - Responses should be cached locally in SQLite.
- **User-Agent**: Use an informative `User-Agent` header with contact/tool info.
- **Compliance**: For personal job search assistance only. Comply with Lever's terms and the hiring company's guidelines.
