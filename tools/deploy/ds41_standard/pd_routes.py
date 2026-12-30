"""Native API routes and headers shared by the ingress and the PD proxy."""

RESPONSES_PATH = "/v1/responses"
RETRIEVE_RESPONSE_PATH = RESPONSES_PATH + "/{response_id}"
RESPONSES_ROUTES = (("POST", RESPONSES_PATH), ("GET", RETRIEVE_RESPONSE_PATH))
MESSAGES_PATH = "/v1/messages"
COUNT_TOKENS_PATH = MESSAGES_PATH + "/count_tokens"
MESSAGES_ROUTES = (("POST", MESSAGES_PATH), ("POST", COUNT_TOKENS_PATH))
REQUEST_HEADERS = (
    "Accept", "Content-Type", "Authorization", "X-Request-Id", "X-Session-Id",
    "X-Api-Key", "Anthropic-Version", "Anthropic-Beta", "Last-Event-ID",
)
RESPONSE_HEADERS = ("Content-Type", "X-Request-Id", "Cache-Control", "Retry-After", "WWW-Authenticate")


def selected_headers(headers, allowlist):
    return {name: headers[name] for name in allowlist if name in headers}
