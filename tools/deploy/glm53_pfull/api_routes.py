"""GLM engine routes, matching the public/operator boundary of MR 164."""
SPLIT_PATHS = frozenset({'/v1/responses', '/v1/messages'})
TOKENIZATION_PATHS = frozenset({'/tokenize', '/detokenize', '/v1/messages/count_tokens'})
NATIVE_GENERATION_PATHS = frozenset({
    '/invocations', '/v1/chat/completions/batch', '/v1/systemone',
    '/v1/decisions', '/generative_scoring',
})
OPTIONAL_PATHS = frozenset({
    '/v1/chat/completions/render', '/v1/messages/render', '/v1/completions/render',
    '/v1/responses/render', '/v1/chat/completions/derender', '/v1/completions/derender',
    '/inference/v1/generate', '/inference/v1/abort_requests',
})
NATIVE_ROUTES = (
    ('GET', '/load'), ('GET', '/version'), ('GET', '/metrics'),
    ('POST', '/tokenize'), ('POST', '/detokenize'),
    ('POST', '/v1/systemone'), ('POST', '/v1/decisions'), ('POST', '/invocations'),
    ('POST', '/v1/chat/completions/batch'),
    ('GET', '/v1/responses/{response_id}'), ('POST', '/v1/responses/{response_id}/cancel'),
    ('POST', '/v1/messages/count_tokens'), ('POST', '/generative_scoring'),
    *(('POST', path) for path in sorted(OPTIONAL_PATHS) if not path.startswith('/inference/')),
)
OPERATOR_ROUTES = (
    ('GET', '/kv_event_sources'), ('POST', '/set_metrics_level'),
    ('POST', '/scale_elastic_ep'), ('POST', '/is_scaling_elastic_ep'),
    ('POST', '/inference/v1/generate'), ('POST', '/inference/v1/abort_requests'),
)
DOC_PATHS = ('/openapi.json', '/docs', '/docs/oauth2-redirect', '/redoc')
DOC_ROUTES = tuple((method, path) for path in DOC_PATHS for method in ('GET', 'HEAD'))
REQUEST_HEADERS = (
    'Accept', 'Content-Type', 'Authorization', 'X-Request-Id', 'X-Session-Id',
    'X-Api-Key', 'Anthropic-Version', 'Anthropic-Beta', 'Last-Event-ID',
)
RESPONSE_HEADERS = ('Content-Type', 'X-Request-Id', 'Cache-Control', 'Retry-After', 'WWW-Authenticate')


def selected_headers(headers, names):
    return {name: headers[name] for name in names if name in headers}
