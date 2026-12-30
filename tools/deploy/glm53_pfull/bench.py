#!/usr/bin/env python3
"""Replay C1/C2/C4/C8: one warmup and three measured rounds, each with a new salt."""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import threading
import time
import tarfile
import uuid

import requests

BUNDLE_DIR = Path(__file__).resolve().parent
DATA = BUNDLE_DIR / 'benchmark_cases_actual.json'
if not DATA.exists():
    DATA = Path('/path/to/benchmark_cases_actual.json')
REFERENCE = BUNDLE_DIR / 'time_test_simple_post.py'
if not REFERENCE.exists():
    REFERENCE = Path('/path/to/time_test_simple_post.py')
DATA_SHA256 = 'b88c9074c4bf5a22c11898e01c9d7f8b19a83f14ebfa1fec7049d3d7ec921616'
BASE = 'http://127.0.0.1:8000'


def build_rounds(run_id, concurrencies, warmup_rounds, repeat_times):
    rounds = []
    for concurrency in concurrencies:
        for phase, count in (('warmup', warmup_rounds), ('measure', repeat_times)):
            for number in range(1, count + 1):
                round_id = f'c{concurrency}_{phase}_{number}'
                rounds.append({'concurrency': concurrency, 'phase': phase,
                               'round_number': number, 'round_id': round_id,
                               'cache_salt': f'pd-business28-{run_id}-{round_id}-{uuid.uuid4().hex}',
                               'status': 'not_run'})
    return rounds


def save_table(root, name, rows):
    (root / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    with (root / f'{name}.csv').open('w', newline='') as output:
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def aggregate_measured(summaries):
    aggregated = []
    for concurrency in sorted({item['concurrency'] for item in summaries}):
        rows = [item for item in summaries if item['concurrency'] == concurrency]
        summary = {'concurrency': concurrency, 'measured_rounds': len(rows)}
        for name in ('requests', 'successful', 'failed', 'output_tokens', 'cached_tokens',
                     'prompt_tokens', 'prompt_usage_requests', 'cached_tokens_reported_requests'):
            summary[name] = sum(item[name] for item in rows)
        fields = ['wall_seconds', 'system_output_tokens_per_second']
        for field in ('first_token_latency_seconds', 'latency_seconds', 'decode_token_per_seconds'):
            fields.extend(field + suffix for suffix in ('_mean', '_p50', '_p95'))
        for field in fields:
            values = [item[field] for item in rows if isinstance(item.get(field), (float, int))]
            summary[field + '_round_mean'] = statistics.mean(values) if len(values) == len(rows) else None
        aggregated.append(summary)
    return aggregated


def metric(value, scale=1):
    return f'{value * scale:.2f}' if isinstance(value, (float, int)) else 'N/A'


def write_report(root, manifest):
    measured = [item['summary'] for item in manifest['rounds']
                if item['phase'] == 'measure' and 'summary' in item]
    warmups = [item['summary'] for item in manifest['rounds']
               if item['phase'] == 'warmup' and 'summary' in item]
    aggregates = {item['concurrency']: item for item in aggregate_measured(measured)}
    lines = ['# 28 条业务数据 PD 压测结果', '',
             f'- 状态：`{manifest["status"]}`',
             f'- 服务：`{manifest["base_url"]}`；模型：`{manifest["model"]}`',
             '- 业务数据：`hdfs://<cluster>/<path>/test_data/glm52_eval_cases_30.json`',
             f'- 数据 SHA256：`{manifest["dataset_sha256"]}`',
             f'- 每档先预热 {manifest["warmup_rounds"]} 轮，再正式测试 {manifest["repeat_times"]} 轮，每轮 28 条。',
             '- 每轮内部共用一个 cache_salt；不同轮及不同执行之间使用新值。',
             '', '## 正式测试汇总', '',
             '| 并发 | 已完成正式轮 | 成功/总数 | 首字均值 ms | 首字 P95 ms | E2E 均值 s | 单请求解码 tok/s | 系统输出 tok/s | 前缀缓存命中率 |',
             '|---|---|---|---|---|---|---|---|---|']
    for concurrency in manifest['concurrencies']:
        item = aggregates.get(concurrency)
        if item is None:
            lines.append(f'| C{concurrency} | 0/{manifest["repeat_times"]} | 未测 | N/A | N/A | N/A | N/A | N/A | N/A |')
            continue
        complete_usage = (item['successful'] > 0 and
                          item['prompt_usage_requests'] == item['successful'] and
                          item['cached_tokens_reported_requests'] == item['successful'])
        cache_rate = (100 * item['cached_tokens'] / item['prompt_tokens']
                      if complete_usage and item['prompt_tokens'] > 0 else None)
        values = [f'C{concurrency}', f'{item["measured_rounds"]}/{manifest["repeat_times"]}',
                  f'{item["successful"]}/{item["requests"]}',
                  metric(item['first_token_latency_seconds_mean_round_mean'], 1000),
                  metric(item['first_token_latency_seconds_p95_round_mean'], 1000),
                  metric(item['latency_seconds_mean_round_mean']),
                  metric(item['decode_token_per_seconds_mean_round_mean']),
                  metric(item['system_output_tokens_per_second_round_mean']),
                  metric(cache_rate) + '%' if cache_rate is not None else 'N/A']
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.extend(['', '汇总中的延迟和速度按已完成正式轮等权平均；P95 为各轮 P95 的平均值。',
                  '延迟与单请求解码指标仅统计成功请求；系统输出吞吐为每轮成功请求输出 token 总数 / 该轮总耗时，再对正式轮取平均。',
                  '缺失指标显示 N/A；缓存命中率仅在成功请求的输入 token 与缓存 token 都完整上报时计算。',
                  '', '## 逐轮正式结果', '',
                  '| 并发 | 正式轮 | 成功/总数 | 首字均值 ms | 首字 P95 ms | E2E 均值 s | 单请求解码 tok/s | 系统输出 tok/s |',
                  '|---|---|---|---|---|---|---|---|'])
    for item in measured:
        values = [f'C{item["concurrency"]}', str(item['round_number']),
                  f'{item["successful"]}/{item["requests"]}',
                  metric(item['first_token_latency_seconds_mean'], 1000),
                  metric(item['first_token_latency_seconds_p95'], 1000),
                  metric(item['latency_seconds_mean']), metric(item['decode_token_per_seconds_mean']),
                  metric(item['system_output_tokens_per_second'])]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.extend(['', '## 预热核验（不计入正式汇总）', '',
                  '| 并发 | 预热轮 | 成功/总数 |', '|---|---|---|'])
    for item in warmups:
        lines.append(f'| C{item["concurrency"]} | {item["round_number"]} | {item["successful"]}/{item["requests"]} |')
    if manifest.get('error'):
        lines.extend(['', f'错误：{manifest["error"]}'])
    lines.extend(['', '## 输出文件', '',
                  '- `summary.json` / `.csv`：逐轮正式结果。',
                  '- `aggregate_summary.json` / `.csv`：各并发档位的正式平均值。',
                  '- `warmup_summary.json` / `.csv`：预热结果。',
                  '- `manifest.json`：轮次、salt、状态及测试口径。',
                  '- `c*_measure_*_requests.jsonl`：逐条正式结果和失败信息。',
                  '- `summary_bundle.tar.gz`：报告、清单和汇总文件，不包含逐条回复正文。',
                  '', '本报告只汇总客户端压测指标，未包含服务端 KV 传输耗时，也不代表长期稳定性结论。', ''])
    (root / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    with tarfile.open(root / 'summary_bundle.tar.gz', 'w:gz') as archive:
        for name in ('report.md', 'manifest.json', 'summary.json', 'summary.csv',
                     'aggregate_summary.json', 'aggregate_summary.csv',
                     'warmup_summary.json', 'warmup_summary.csv'):
            if (root / name).is_file():
                archive.add(root / name, arcname=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=BASE)
    parser.add_argument('--model', default='default_model')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output-root', type=Path, default=Path(__file__).parent)
    parser.add_argument('--read-timeout', type=float, default=600,
                        help='Maximum seconds without receiving response bytes')
    parser.add_argument('--concurrencies', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--warmup-rounds', type=int, default=1,
                        help='Warmup rounds per concurrency; excluded from measured summaries')
    parser.add_argument('--repeat-times', type=int, default=3,
                        help='Measured rounds per concurrency, after warmup')
    args = parser.parse_args()
    if args.read_timeout <= 0:
        parser.error('--read-timeout must be positive')
    if args.warmup_rounds < 1 or args.repeat_times < 1:
        parser.error('--warmup-rounds and --repeat-times must be positive')
    if any(value < 1 for value in args.concurrencies) or len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error('--concurrencies must contain distinct positive integers')
    raw = args.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError('Business data differs from the previously verified 28 cases')
    data = json.loads(raw)
    assert len(data) == 28
    run_id = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = args.output_root / run_id
    root.mkdir(mode=0o700, parents=True)
    rounds = build_rounds(run_id, args.concurrencies, args.warmup_rounds, args.repeat_times)
    manifest = {'request_seed': 123, 'base_url': args.base_url,
                'model': args.model, 'dataset': str(args.data), 'dataset_sha256': DATA_SHA256,
                'cases_per_round': 28, 'rounds': rounds,
                'concurrencies': args.concurrencies, 'warmup_rounds': args.warmup_rounds,
                'repeat_times': args.repeat_times,
                'cache_salt_policy': 'All 28 requests share one salt per round; every round has a new salt',
                'summary_policy': 'summary includes measured rounds only; aggregate is the mean of measured round metrics',
                'request_policy': 'original send_one_case: thinking enabled; no max_tokens/temperature override; stream=True',
                'read_timeout_seconds': args.read_timeout,
                'status': 'preflight', 'created_at_unix': time.time()}

    def save_manifest():
        (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        write_report(root, manifest)

    save_manifest()
    print('RESULT_DIR=' + str(root), flush=True)
    # A /health 200 alone is insufficient; use the actual PD proxy.
    session = requests.Session()
    session.trust_env = False
    try:
        response = session.get(args.base_url.rstrip('/') + '/openapi.json', timeout=(5, 10))
        if response.ok:
            schema = response.json()
            (root / 'openapi.json').write_text(json.dumps(schema, indent=2))
            paths = schema.get('paths', {})
            summaries = [operation.get('summary', '') for entry in paths.values()
                         for operation in entry.values() if isinstance(operation, dict)]
            if any('Fake Health' in summary for summary in summaries):
                raise RuntimeError('This endpoint serves Fake Health only; select the PD proxy port')
            if paths and '/v1/chat/completions' not in paths:
                raise RuntimeError('No /v1/chat/completions route at the specified inference endpoint')
    except (requests.RequestException, ValueError, RuntimeError) as error:
        manifest['status'] = 'blocked_before_inference'
        manifest['error'] = str(error)
        save_manifest()
        raise SystemExit(str(error))
    finally:
        session.close()

    spec = importlib.util.spec_from_file_location('business_reference', REFERENCE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    reference.apply_metric_rounding = lambda result: result
    reference.MAX_STALL_TIMEOUT_SECONDS = args.read_timeout
    cases = [reference.normalize_test_case(item, 'glm52_eval_cases_28') for item in data]
    local = threading.local()
    active_salt = None

    class SaltSession(requests.Session):
        def post(self, url, **kwargs):
            payload = kwargs['json']
            payload['seed'] = 123
            payload['cache_salt'] = active_salt
            assert payload['cache_salt']
            return super().post(url, **kwargs)

    def get_session():
        if not hasattr(local, 'session'):
            local.session = SaltSession()
            local.session.trust_env = False
        return local.session

    reference.get_thread_local_session = get_session
    summaries, warmup_summaries = [], []
    for round_info in rounds:
        concurrency = round_info['concurrency']
        phase, number, round_id = round_info['phase'], round_info['round_number'], round_info['round_id']
        active_salt = round_info['cache_salt']
        round_info['status'] = 'running'
        save_manifest()
        print(f'ROUND_START C{concurrency} phase={phase} round={number} cache_salt={active_salt}', flush=True)
        start = time.perf_counter()
        results = []

        def send(index):
            result = reference.send_one_case(
                url=args.base_url.rstrip('/') + '/v1/chat/completions',
                headers={'Content-Type': 'application/json'}, model=args.model,
                test_case=cases[index], force_stream=True, timeout=1800,
                debug_http=False, enable_random_perturbation=False,
                perturbation_target='auto', perturbation_template='{trace_id}')
            result.update(case_index=index, business_request_id=data[index]['request_id'],
                          concurrency=concurrency, phase=phase, round_number=number,
                          round_id=round_id, cache_salt=active_salt)
            details = (result.get('usage') or {}).get('prompt_tokens_details') or {}
            result['cached_tokens'] = details.get('cached_tokens')
            return result

        with (root / f'{round_id}_requests.jsonl').open('w') as output:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(send, index) for index in range(28)]
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    results.append(result)
                    output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    output.flush()
                    print(f'C{concurrency} {phase}#{number} {len(results)}/28 success={result["success"]}', flush=True)
        elapsed = time.perf_counter() - start
        success = [item for item in results if item['success']]
        summary = {'concurrency': concurrency, 'phase': phase, 'round_number': number,
                   'round_id': round_id, 'cache_salt': active_salt,
                   'requests': 28, 'successful': len(success),
                   'failed': 28 - len(success), 'wall_seconds': elapsed,
                   'output_tokens': sum(item.get('output_tokens') or 0 for item in success)}
        summary['output_usage_requests'] = sum(item.get('output_tokens') is not None for item in success)
        summary['system_output_tokens_per_second'] = (
            summary['output_tokens'] / elapsed
            if success and summary['output_usage_requests'] == len(success) else None)
        summary['cached_tokens_reported_requests'] = sum(item.get('cached_tokens') is not None for item in success)
        summary['cached_tokens'] = sum(item.get('cached_tokens') or 0 for item in success)
        summary['prompt_usage_requests'] = sum(item.get('prompt_tokens') is not None for item in success)
        summary['prompt_tokens'] = sum(item.get('prompt_tokens') or 0 for item in success)
        for field in ('first_token_latency_seconds', 'latency_seconds', 'decode_token_per_seconds'):
            values = [item[field] for item in success if isinstance(item.get(field), (float, int))]
            summary[field + '_mean'] = statistics.mean(values) if values else None
            summary[field + '_p50'] = statistics.median(values) if values else None
            summary[field + '_p95'] = reference.compute_percentile(values, 0.95)
        (warmup_summaries if phase == 'warmup' else summaries).append(summary)
        round_info['status'] = 'completed' if len(success) == 28 else 'completed_with_failures'
        round_info['summary'] = summary
        save_table(root, 'summary', summaries)
        save_table(root, 'warmup_summary', warmup_summaries)
        save_table(root, 'aggregate_summary', aggregate_measured(summaries))
        save_manifest()
        print('ROUND_SUMMARY=' + json.dumps(summary, ensure_ascii=False), flush=True)
        if not success:
            manifest['status'] = 'stopped_after_failed_round'
            save_manifest()
            raise SystemExit('All requests failed; subsequent rounds were not started')
    manifest['status'] = 'completed' if all(item['successful'] == 28 for item in summaries + warmup_summaries) else 'completed_with_failures'
    save_manifest()
    print('SUMMARY_FILE=' + str(root / 'summary.json'), flush=True)
    print('AGGREGATE_SUMMARY_FILE=' + str(root / 'aggregate_summary.json'), flush=True)
    print('REPORT_FILE=' + str(root / 'report.md'), flush=True)
    print('SUMMARY_BUNDLE=' + str(root / 'summary_bundle.tar.gz'), flush=True)
    print(json.dumps(aggregate_measured(summaries), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
