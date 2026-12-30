import argparse
import concurrent.futures
import copy
import json
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import requests
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

MAX_STALL_TIMEOUT_SECONDS = 50.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
METRIC_DECIMAL_PLACES = 2
_THREAD_LOCAL = threading.local()

METRIC_FIELD_NAMES = {
    "prompt_tokens",
    "output_tokens",
    "reasoning_tokens",
    "latency_seconds",
    "first_token_latency_seconds",
    "decode_token_per_seconds",
}


def stringify_text_payload(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            parts.append(stringify_text_payload(item))
        return "".join(parts)
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            text = value.get(key)
            if isinstance(text, (str, list, dict)):
                return stringify_text_payload(text)
    return ""


def extract_message_texts(message: dict[str, Any] | None) -> tuple[str, str]:
    if not isinstance(message, dict):
        return "", ""

    thinking_parts: list[str] = []
    output_parts: list[str] = []

    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                output_parts.append(stringify_text_payload(item))
                continue
            item_type = item.get("type")
            item_text = stringify_text_payload(item)
            if not item_text:
                continue
            if item_type in {"reasoning", "reasoning_content", "thinking"}:
                thinking_parts.append(item_text)
            else:
                output_parts.append(item_text)
    else:
        output_text = stringify_text_payload(content)
        if output_text:
            output_parts.append(output_text)

    for key in ("reasoning_content", "thinking", "reasoning"):
        value = message.get(key)
        text = stringify_text_payload(value)
        if text:
            thinking_parts.append(text)

    return "".join(thinking_parts), "".join(output_parts)


def extract_usage_metrics(usage: Any) -> tuple[int | None, int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None, None

    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = usage.get("input_tokens")

    output_tokens = usage.get("completion_tokens")
    if output_tokens is None:
        output_tokens = usage.get("output_tokens")

    reasoning_tokens = None
    details = (
        usage.get("completion_tokens_details")
        or usage.get("output_tokens_details")
        or usage.get("completion_details")
    )
    if isinstance(details, dict):
        reasoning_tokens = details.get("reasoning_tokens")

    return prompt_tokens, output_tokens, reasoning_tokens


def safe_divide(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def compute_decode_tokens_per_second(
    output_tokens: int | None,
    latency_seconds: float | None,
    first_token_latency_seconds: float | None,
) -> float | None:
    if (
        output_tokens is None
        or output_tokens <= 1
        or latency_seconds is None
        or first_token_latency_seconds is None
    ):
        return None

    decode_duration_seconds = latency_seconds - first_token_latency_seconds
    # The first token is already produced at TTFT, so decode covers the rest.
    return safe_divide(output_tokens - 1, decode_duration_seconds)


def round_metric_value(value: float | int | None) -> float | int | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(value, METRIC_DECIMAL_PLACES)
    return value


def apply_metric_rounding(result: dict[str, Any]) -> dict[str, Any]:
    for metric_name in METRIC_FIELD_NAMES:
        result[metric_name] = round_metric_value(result.get(metric_name))
    return result


def build_request_timeout(total_timeout: float) -> tuple[float, float]:
    connect_timeout = min(DEFAULT_CONNECT_TIMEOUT_SECONDS, total_timeout)
    read_timeout = min(MAX_STALL_TIMEOUT_SECONDS, total_timeout)
    return connect_timeout, read_timeout


def compute_percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]

    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * percentile
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = rank - lower_index

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    return lower_value + (upper_value - lower_value) * fraction


def summarize_metric_values(values: list[float | int]) -> dict[str, float | int] | None:
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return None

    return {
        "count": len(numeric_values),
        "values": [round_metric_value(value) for value in numeric_values],
        "mean": round_metric_value(statistics.mean(numeric_values)),
        "median": round_metric_value(statistics.median(numeric_values)),
        "p80": round_metric_value(compute_percentile(numeric_values, 0.8)),
        "max": round_metric_value(max(numeric_values)),
    }


def summarize_case_attempts(attempt_results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = [
        "prompt_tokens",
        "output_tokens",
        "reasoning_tokens",
        "latency_seconds",
        "first_token_latency_seconds",
        "decode_token_per_seconds",
    ]

    successful_results = [result for result in attempt_results if result.get("success")]
    metrics_summary: dict[str, Any] = {}

    for metric_name in metric_names:
        values = [
            result[metric_name]
            for result in successful_results
            if isinstance(result.get(metric_name), (int, float))
        ]
        metrics_summary[metric_name] = summarize_metric_values(values)

    return {
        "attempt_count": len(attempt_results),
        "success_count": len(successful_results),
        "failure_count": len(attempt_results) - len(successful_results),
        "metrics": metrics_summary,
    }


def summarize_case_level_summary(case_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = [
        "prompt_tokens",
        "output_tokens",
        "reasoning_tokens",
        "latency_seconds",
        "first_token_latency_seconds",
        "decode_token_per_seconds",
    ]

    metrics_summary: dict[str, Any] = {}
    for metric_name in metric_names:
        values: list[float] = []
        for case_summary in case_summaries:
            metric_summary = (case_summary.get("metrics") or {}).get(metric_name)
            if not isinstance(metric_summary, dict):
                continue
            metric_mean = metric_summary.get("mean")
            if isinstance(metric_mean, (int, float)):
                values.append(float(metric_mean))
        metrics_summary[metric_name] = summarize_metric_values(values)

    return {
        "case_count": len(case_summaries),
        "metrics": metrics_summary,
    }


def log_case_summary(case_name: str, summary: dict[str, Any]) -> None:
    logger.info(f"[{case_name}] repeated_run_summary:")
    logger.info(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


def log_overall_summary(summary_name: str, summary: dict[str, Any]) -> None:
    logger.info(f"[{summary_name}] summary:")
    logger.info(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


def log_case_output_details(case_name: str, result: dict[str, Any]) -> None:
    logger.info(f"[{case_name}] thinking:")
    logger.info(result.get("thinking_text") or "<empty>")

    logger.info(f"[{case_name}] output:")
    logger.info(result.get("output_text") or "<empty>")

    prompt_tokens = result.get("prompt_tokens")
    output_tokens = result.get("output_tokens")
    reasoning_tokens = result.get("reasoning_tokens")
    latency = result.get("latency_seconds")
    first_token_latency = result.get("first_token_latency_seconds")
    decode_token_per_seconds = result.get("decode_token_per_seconds")

    logger.info(
        f"[{case_name}] prompt_tokens={prompt_tokens if prompt_tokens is not None else 'N/A'}"
    )
    logger.info(
        f"[{case_name}] output_tokens={output_tokens if output_tokens is not None else 'N/A'}"
    )
    logger.info(
        f"[{case_name}] reasoning_tokens={reasoning_tokens if reasoning_tokens is not None else 'N/A'}"
    )
    logger.info(
        f"[{case_name}] latency_seconds="
        f"{latency:.2f}" if latency is not None else f"[{case_name}] latency_seconds=N/A"
    )
    logger.info(
        f"[{case_name}] first_token_latency_seconds="
        f"{first_token_latency:.2f}"
        if first_token_latency is not None
        else f"[{case_name}] first_token_latency_seconds=N/A"
    )
    logger.info(
        f"[{case_name}] decode_token_per_seconds="
        f"{decode_token_per_seconds:.2f}"
        if decode_token_per_seconds is not None
        else f"[{case_name}] decode_token_per_seconds=N/A"
    )


def log_case_raw_response(case_name: str, result: dict[str, Any]) -> None:
    logger.info(f"[{case_name}] raw_api_response:")
    logger.info(
        json.dumps(
            result.get("raw_api_response"),
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send test cases from JSON/JSONL to a model API using direct HTTP POST."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=r"c:\ryz\Project\DeploymentTestEngine\data\debug2.json",
        help="Path to the input JSON/JSONL test case file.",
    )
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="Full request URL, e.g. http://127.0.0.1:8000/v1/chat/completions",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Default model name to send in the request when test case does not provide one.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional Bearer token for Authorization header.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Overall timeout cap in seconds. Read stall timeout is capped at 50 seconds.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results. Defaults to ./outputs/<input_name>_post_results.json",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Force streaming mode for all requests.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start sending from this test case index (0-based).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of test cases to send.",
    )
    parser.add_argument(
        "--debug-http",
        action="store_true",
        help="Print detailed HTTP request and response logs.",
    )
    parser.add_argument(
        "--repeat-times",
        type=int,
        default=1,
        help="Number of repeated runs for each selected test case.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum number of concurrent in-flight requests.",
    )
    parser.add_argument(
        "--enable-random-perturbation",
        action="store_true",
        help="Inject a random hidden perturbation string into prompt before each request.",
    )
    parser.add_argument(
        "--perturbation-target",
        type=str,
        choices=["auto", "system", "user"],
        default="auto",
        help="Where to inject the perturbation text: prefer system, user, or auto-select.",
    )
    parser.add_argument(
        "--perturbation-template",
        type=str,
        default="[内部追踪标识: {trace_id}]",
        help="Template for the injected perturbation text. Supports {trace_id}.",
    )
    return parser.parse_args()


def ensure_output_path(input_path: Path, output_arg: str | None) -> Path:
    if output_arg:
        return Path(output_arg)
    output_dir = Path.cwd() / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{input_path.stem}_post_results.json"


def load_test_cases(input_path: Path) -> list[dict[str, Any]]:
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            return [data]
        raise ValueError("JSON root must be an object or array of objects.")

    if suffix == ".jsonl":
        test_cases: list[dict[str, Any]] = []
        with input_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(
                        f"JSONL line {line_no} must be an object, got {type(item).__name__}."
                    )
                test_cases.append(item)
        return test_cases

    raise ValueError(f"Unsupported file format: {input_path.suffix}")


def normalize_test_case(item: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    conversation = item.get("conversation", item)
    if not isinstance(conversation, dict):
        raise ValueError("Each test case must contain a conversation object.")

    messages = conversation.get("messages")
    if not isinstance(messages, list):
        raise ValueError("conversation.messages must be a list.")

    return {
        "test_case_id": item.get("test_case_id"),
        "dataset_name": item.get("dataset_name", dataset_name),
        "messages": messages,
        "tools": conversation.get("tools", item.get("tools")),
        "stream": item.get("stream"),
        "model": item.get("model"),
    }


def append_text_to_message_content(message: dict[str, Any], extra_text: str) -> None:
    content = message.get("content")
    if content is None:
        message["content"] = extra_text
        return
    if isinstance(content, str):
        message["content"] = f"{content}\n\n{extra_text}"
        return
    if isinstance(content, list):
        message["content"] = copy.deepcopy(content)
        message["content"].append({"type": "text", "text": extra_text})
        return
    if isinstance(content, dict):
        updated_content = copy.deepcopy(content)
        for key in ("text", "content", "value"):
            if isinstance(updated_content.get(key), str):
                updated_content[key] = f"{updated_content[key]}\n\n{extra_text}"
                message["content"] = updated_content
                return
        message["content"] = [updated_content, {"type": "text", "text": extra_text}]
        return
    message["content"] = f"{stringify_text_payload(content)}\n\n{extra_text}".strip()


def inject_random_perturbation(
    messages: list[dict[str, Any]],
    *,
    enabled: bool,
    target: str,
    template: str,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    copied_messages = copy.deepcopy(messages)
    if not enabled:
        return copied_messages, None

    trace_id = uuid.uuid4().hex
    perturbation_text = template.format(trace_id=trace_id)
    selected_index = None
    selected_role = None

    if target in {"auto", "system"}:
        for index in range(len(copied_messages) - 1, -1, -1):
            if copied_messages[index].get("role") == "system":
                selected_index = index
                selected_role = "system"
                break

    if selected_index is None and target in {"auto", "user"}:
        for index in range(len(copied_messages) - 1, -1, -1):
            if copied_messages[index].get("role") == "user":
                selected_index = index
                selected_role = "user"
                break

    if selected_index is None:
        selected_role = "system" if target != "user" else "user"
        copied_messages.append({"role": selected_role, "content": perturbation_text})
        selected_index = len(copied_messages) - 1
    else:
        append_text_to_message_content(copied_messages[selected_index], perturbation_text)

    return copied_messages, {
        "enabled": True,
        "trace_id": trace_id,
        "target": target,
        "resolved_role": selected_role,
        "message_index": selected_index,
        "injected_text": perturbation_text,
    }


def build_headers(api_key: str | None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def mask_headers(headers: dict[str, str]) -> dict[str, str]:
    masked = dict(headers)
    for key in list(masked.keys()):
        if key.lower() == "authorization":
            masked[key] = "Bearer ***"
    return masked


def get_thread_local_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _THREAD_LOCAL.session = session
    return session


def log_request(url: str, headers: dict[str, str], payload: dict[str, Any]) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("HTTP REQUEST")
    logger.info("=" * 80)
    logger.info(f"POST {url}")
    logger.info("Headers:")
    logger.info(json.dumps(mask_headers(headers), ensure_ascii=False, indent=2))
    logger.info("Body:")
    logger.info(json.dumps(payload, ensure_ascii=False, indent=2)[:20000])


def log_response(response: requests.Response) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("HTTP RESPONSE")
    logger.info("=" * 80)
    logger.info(f"Status: {response.status_code}")
    logger.info("Headers:")
    logger.info(json.dumps(dict(response.headers), ensure_ascii=False, indent=2))
    logger.info("Body:")
    logger.info(response.text[:20000])


def parse_sse_response(
    response: requests.Response, started_perf: float, print_stream: bool = False
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_call_deltas: list[Any] = []
    raw_chunks: list[Any] = []
    finish_reason = None
    usage = None
    first_token = None

    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        if print_stream:
            logger.info(line)
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        raw_chunks.append(chunk)

        now = time.perf_counter()

        if chunk.get("usage") is not None:
            usage = chunk.get("usage")

        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {})

        thinking_delta = None
        for key in ("reasoning_content", "thinking", "reasoning"):
            if delta.get(key):
                thinking_delta = stringify_text_payload(delta.get(key))
                if thinking_delta:
                    break

        content_delta = stringify_text_payload(delta.get("content"))

        if first_token is None and (
            thinking_delta or content_delta or delta.get("tool_calls")
        ):
            first_token = now
            logger.info(f"First token time: {first_token - started_perf:.2f}s")

        if thinking_delta:
            thinking_parts.append(thinking_delta)
        if content_delta:
            content_parts.append(content_delta)

        if delta.get("tool_calls"):
            tool_call_deltas.extend(delta["tool_calls"])
        finish_reason = choices[0].get("finish_reason") or finish_reason

    finished_perf = time.perf_counter()
    thinking_text = "".join(thinking_parts)
    output_text = "".join(content_parts)

    return (
        {
            "message": {
                "role": "assistant",
                "thinking": thinking_text or None,
                "content": output_text,
                "tool_calls": tool_call_deltas or None,
            },
            "finish_reason": finish_reason,
        },
        usage,
        {
            "first_token_latency_seconds": (
                first_token - started_perf if first_token is not None else None
            ),
            "_stream_finished_perf": finished_perf,
            "raw_api_response": {
                "stream": True,
                "chunks": raw_chunks,
                "usage": usage,
            },
        },
    )


def parse_json_response(response: requests.Response) -> tuple[Any, Any, dict[str, Any]]:
    data = response.json()
    choice = (data.get("choices") or [None])[0]
    message = choice.get("message") if choice else None
    thinking_text, output_text = extract_message_texts(message)

    normalized_message = dict(message) if isinstance(message, dict) else message
    if isinstance(normalized_message, dict):
        if thinking_text and "thinking" not in normalized_message:
            normalized_message["thinking"] = thinking_text
        if output_text and "content" not in normalized_message:
            normalized_message["content"] = output_text

    result = {
        "id": data.get("id"),
        "message": normalized_message,
        "finish_reason": choice.get("finish_reason") if choice else None,
    }
    return result, data.get("usage"), {
        "raw_api_response": data,
    }


def send_one_case(
    *,
    url: str,
    headers: dict[str, str],
    model: str | None,
    test_case: dict[str, Any],
    force_stream: bool,
    timeout: float,
    debug_http: bool,
    enable_random_perturbation: bool,
    perturbation_target: str,
    perturbation_template: str,
) -> dict[str, Any]:
    session = get_thread_local_session()
    request_model = test_case.get("model") or model
    if not request_model:
        raise ValueError("A model must be provided via --model or test case model field.")

    stream = force_stream or bool(test_case.get("stream"))
    request_messages, perturbation_info = inject_random_perturbation(
        test_case["messages"],
        enabled=enable_random_perturbation,
        target=perturbation_target,
        template=perturbation_template,
    )
    payload = {
        "model": request_model,
        "messages": request_messages,
        "stream": stream,
        # "temperature": 0,
        # "max_tokens":  3,
        # "thinking_token_budget": 2,
    }
    if stream:
        payload["stream_options"] = {"include_usage": stream}
    if test_case.get("tools") is not None:
        payload["tools"] = test_case["tools"]
    payload["chat_template_kwargs"] = {"enable_thinking": True}

    result: dict[str, Any] = {
        "test_case_id": test_case.get("test_case_id"),
        "dataset_name": test_case.get("dataset_name"),
        "repeat_index": None,
        "repeat_times": None,
        "success": False,
        "request": payload,
        "response": None,
        "usage": None,
        "error": None,
        "latency_seconds": None,
        "thinking_text": None,
        "output_text": None,
        "prompt_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "first_token_latency_seconds": None,
        "decode_token_per_seconds": None,
        "raw_api_response": None,
        "random_perturbation": perturbation_info,
        "timestamp": time.time(),
    }

    # if debug_http:
    #     log_request(url, headers, payload)

    started_perf = time.perf_counter()
    try:
        request_timeout = build_request_timeout(timeout)
        response = session.post(
            url,
            headers=headers,
            json=payload,
            timeout=request_timeout,
            stream=stream
        )

        if debug_http:
            if stream:
                logger.info("\n" + "=" * 80)
                logger.info("HTTP RESPONSE")
                logger.info("=" * 80)
                logger.info(f"Status: {response.status_code}")
                logger.info("Headers:")
                logger.info(json.dumps(dict(response.headers), ensure_ascii=False, indent=2))
                logger.info("Body:")
                logger.info("<streaming response body>")
            else:
                log_response(response)

        response.raise_for_status()

        if stream:
            parsed_response, usage, stream_metrics = parse_sse_response(
                response, started_perf, print_stream=False
            )
            result["response"] = parsed_response
            result["usage"] = usage
            result.update(stream_metrics)
            finished_perf = result.pop("_stream_finished_perf")
            result["latency_seconds"] = finished_perf - started_perf
        else:
            result["latency_seconds"] = time.perf_counter() - started_perf
            parsed_response, usage, response_metrics = parse_json_response(response)
            result["response"] = parsed_response
            result["usage"] = usage
            result.update(response_metrics)

        message = (
            result["response"].get("message")
            if isinstance(result.get("response"), dict)
            else None
        )
        thinking_text, output_text = extract_message_texts(message)
        result["thinking_text"] = thinking_text or None
        result["output_text"] = output_text or None
        (
            result["prompt_tokens"],
            result["output_tokens"],
            result["reasoning_tokens"],
        ) = extract_usage_metrics(result["usage"])
        result["decode_token_per_seconds"] = compute_decode_tokens_per_second(
            result["output_tokens"],
            result["latency_seconds"],
            result["first_token_latency_seconds"],
        )
        result["success"] = True
    except requests.HTTPError as exc:
        logger.info(f"HTTPError: {exc}, {response.text}")
        response = exc.response
        result["error"] = {
            "type": exc.__class__.__name__,
            "message": str(exc),
            "status_code": response.status_code if response is not None else None,
            "response_headers": dict(response.headers) if response is not None else None,
            "response_text": response.text if response is not None else None,
        }
    except requests.RequestException as exc:
        result["error"] = {
            "type": exc.__class__.__name__,
            "message": str(exc),
        }
        logger.info(f"RequestException: {exc}")
    except Exception as exc:
        result["error"] = {
            "type": exc.__class__.__name__,
            "message": str(exc),
        }
        logger.info(f"Exception: {exc}")

    if result["latency_seconds"] is None:
        result["latency_seconds"] = time.perf_counter() - started_perf
    return apply_metric_rounding(result)


def main() -> int:
    args = parse_args()
    input_path = Path(args.data_path)
    if not input_path.exists():
        logger.info(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    output_path = ensure_output_path(input_path, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw_test_cases = load_test_cases(input_path)
        dataset_name = input_path.stem
        test_cases = [
            normalize_test_case(item, dataset_name) for item in raw_test_cases
        ]
    except Exception as exc:
        logger.info(f"Failed to load test cases: {exc}", file=sys.stderr)
        return 1

    if args.start_index < 0 or args.start_index >= len(test_cases):
        logger.info(
            f"Invalid --start-index {args.start_index}, total cases: {len(test_cases)}",
            file=sys.stderr,
        )
        return 1
    if args.repeat_times <= 0:
        logger.info(
            f"Invalid --repeat-times {args.repeat_times}, it must be >= 1",
            file=sys.stderr,
        )
        return 1
    if args.concurrency <= 0:
        logger.info(
            f"Invalid --concurrency {args.concurrency}, it must be >= 1",
            file=sys.stderr,
        )
        return 1

    selected = test_cases[args.start_index :]
    if args.limit is not None:
        selected = selected[: args.limit]

    headers = build_headers(args.api_key)
    all_results: list[dict[str, Any]] = []
    case_summaries: list[dict[str, Any]] = []
    case_attempt_results_map: dict[str, list[dict[str, Any]]] = {}
    task_specs: list[tuple[int, dict[str, Any], int, str]] = []

    logger.info(
        f"Loaded {len(test_cases)} test case(s), selected {len(selected)} case(s), "
        f"repeat_times={args.repeat_times}, concurrency={args.concurrency}, "
        f"total attempts={len(selected) * args.repeat_times}."
    )

    for idx, test_case in enumerate(selected, start=args.start_index):
        case_name = test_case.get("test_case_id") or f"case_{idx}"
        case_attempt_results_map[case_name] = []
        for repeat_index in range(args.repeat_times):
            logger.info(
                f"[{idx}][{repeat_index + 1}/{args.repeat_times}] Queueing {case_name} ..."
            )
            task_specs.append((idx, test_case, repeat_index, case_name))

    def run_one_attempt(
        idx: int,
        test_case: dict[str, Any],
        repeat_index: int,
        case_name: str,
    ) -> tuple[str, dict[str, Any]]:
        logger.info(
            f"[{idx}][{repeat_index + 1}/{args.repeat_times}] Sending {case_name} ..."
        )
        result = send_one_case(
            url=args.url,
            headers=headers,
            model=args.model,
            test_case=test_case,
            force_stream=args.stream,
            timeout=args.timeout,
            debug_http=args.debug_http,
            enable_random_perturbation=args.enable_random_perturbation,
            perturbation_target=args.perturbation_target,
            perturbation_template=args.perturbation_template,
        )
        result["repeat_index"] = repeat_index + 1
        result["repeat_times"] = args.repeat_times
        result["concurrency"] = args.concurrency

        status = "OK" if result["success"] else "FAILED"
        logger.info(
            f"[{idx}][{repeat_index + 1}/{args.repeat_times}] "
            f"{status} ({result['latency_seconds']:.2f}s)"
        )
        if result["success"]:
            log_case_output_details(f"{case_name}#{repeat_index + 1}", result)
            # log_case_raw_response(f"{case_name}#{repeat_index + 1}", result)
        return case_name, result

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        future_to_task = {
            executor.submit(run_one_attempt, idx, test_case, repeat_index, case_name): (
                idx,
                repeat_index,
                case_name,
            )
            for idx, test_case, repeat_index, case_name in task_specs
        }
        for future in concurrent.futures.as_completed(future_to_task):
            case_name, result = future.result()
            all_results.append(result)
            case_attempt_results_map[case_name].append(result)

    all_results.sort(
        key=lambda item: (
            item.get("dataset_name") or "",
            item.get("test_case_id") or "",
            item.get("repeat_index") or 0,
        )
    )

    for idx, test_case in enumerate(selected, start=args.start_index):
        case_name = test_case.get("test_case_id") or f"case_{idx}"
        case_attempt_results = sorted(
            case_attempt_results_map.get(case_name, []),
            key=lambda item: item.get("repeat_index") or 0,
        )
        case_summary = summarize_case_attempts(case_attempt_results)
        case_summary_payload = {
            "test_case_id": test_case.get("test_case_id"),
            "case_name": case_name,
            "repeat_times": args.repeat_times,
            "concurrency": args.concurrency,
            **case_summary,
        }
        case_summaries.append(case_summary_payload)
        log_case_summary(case_name, case_summary_payload)

    overall_summary = {
        "scope": "all_attempts",
        "case_count": len(selected),
        "repeat_times": args.repeat_times,
        "concurrency": args.concurrency,
        **summarize_case_attempts(all_results),
    }
    overall_case_summary = {
        "scope": "all_cases_by_case_mean",
        "repeat_times": args.repeat_times,
        "concurrency": args.concurrency,
        **summarize_case_level_summary(case_summaries),
    }
    log_overall_summary("overall_attempts", overall_summary)
    log_overall_summary("overall_cases", overall_case_summary)

    payload = {
        "input_file": str(input_path),
        "url": args.url,
        "model": args.model,
        "total_loaded": len(test_cases),
        "total_cases_selected": len(selected),
        "repeat_times": args.repeat_times,
        "concurrency": args.concurrency,
        "total_sent": len(all_results),
        "case_summaries": case_summaries,
        "overall_summary": overall_summary,
        "overall_case_summary": overall_case_summary,
        "results": all_results,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Saved results to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
