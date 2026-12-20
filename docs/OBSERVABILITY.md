# Backend observability

The API writes one JSON object per log line to stdout, which Hugging Face Spaces
captures in its container logs. Every HTTP request gets an `X-Request-ID`
response header; send that same value when reporting a problem so request,
pipeline, and streaming logs can be correlated.

## Request lifecycle fields

- `timestamp`, `level`, `logger`, `message`
- `request_id`
- `method`, `path`, `status_code`
- `duration_ms`, `bytes_sent`, `response_complete`
- `exception` on uncaught request failures

Chat SSE adds stream start/completion entries with selected domain, response
mode, engine/retrieval mode, elapsed time, terminal event, and counts by SSE
event type. Existing pipeline logs provide classifier, retrieval, Qdrant,
provider/fallback, and generation details.

## Privacy and limitations

Question/answer bodies and request headers are not logged by the request
middleware. API-key and token patterns are redacted from formatted messages
and tracebacks. Do not add raw credentials or personal data to new log messages.

Logs are stdout-only and their retention/searchability is controlled by the
hosting platform; this does not provide durable archival or a metrics dashboard.
Use an external log sink if longer retention, alerts, or cross-deployment
analytics are required.
