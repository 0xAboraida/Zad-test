import asyncio
import json
import logging
import unittest

from services.ai_rag_engine.app.observability import JsonLogFormatter, RequestAuditMiddleware


class ObservabilityTests(unittest.TestCase):
    def test_json_formatter_redacts_credentials(self):
        record = logging.LogRecord(
            "test",
            logging.INFO,
            __file__,
            1,
            "request failed api_key=%s",
            ("AIza" + "A" * 35,),
            None,
        )
        payload = json.loads(JsonLogFormatter().format(record))
        self.assertEqual(payload["level"], "INFO")
        self.assertIn("[REDACTED]", payload["message"])
        self.assertNotIn("AIza", payload["message"])

    def test_request_middleware_sets_id_header_and_logs_completion(self):
        messages = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 201, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [],
        }
        asyncio.run(RequestAuditMiddleware(app)(scope, receive, send))

        response_headers = dict(messages[0]["headers"])
        self.assertIn(b"x-request-id", response_headers)
        self.assertEqual(messages[0]["status"], 201)
        self.assertEqual(messages[1]["body"], b"ok")


if __name__ == "__main__":
    unittest.main()
