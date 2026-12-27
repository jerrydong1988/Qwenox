"""Isolated, sequential Qwen27 MTP/DFlash2 A/B; never edits a service profile.

Uses the selected engine and tokenizer, cold prompt reuse, fixed greedy output
length and an alternating ABBAAB order. A serial reference checks token parity.
Only owned children are stopped; temporary runtime files stay under --output.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time

from qwen27_live_test import Client
from qwen27_quality import encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, required=True)
    ap.add_argument('--cli', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--context', type=int, default=262144)
    ap.add_argument('--port', type=int, default=18976)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.output = args.output.resolve()
    engine = args.engine.resolve()
    digest = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
    chat = lambda s: '<|im_start|>user\n' + s + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    prompts = {
        'chinese': chat('用中文解释数据库索引的原理、适用场景和维护成本，并给出一个实际例子。'),
        'python': chat('Write a Python LRUCache class with get and put, O(1) operations, and a short usage example.'),
        'english': chat('Explain how a computer translates a website name into an IP address. Describe caching and recursive DNS resolution.'),
        'numeric': chat('Continue the sequence from 1 to 100, one number per line, with no other text.\n1\n2\n3\n4'),
    }
    cases = [(name, encode(args.cli, args.tokenizer, value), 192) for name, value in prompts.items()]
    segment = encode(args.cli, args.tokenizer, '系统配置记录：缓存用于减少重复计算；日志应记录版本、输入长度、处理时间和错误原因。\n')
    suffix = encode(args.cli, args.tokenizer, chat('请根据以上记录，用中文总结缓存和日志对系统可靠性的作用。'))
    long_ids = (segment * (8192 // len(segment) + 1))[:8192 - len(suffix)] + suffix
    assert len(long_ids) == 8192
    cases.append(('chinese_8k', long_ids, 96))
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GDEC_', 'QWENOX_'))}
    env.update(GDEC_QWEN27_PREFILL_MODE='compensated', GDEC_QWEN27_PREFILL_WMMA='1',
               GDEC_QWEN27_FFN_WMMA='1', GDEC_PREFILL_CHUNK='512', GDEC_PARALLEL='1',
               GDEC_KVSNAP='0', GDEC_RETRY_CHECKPOINT='0', GDEC_CKPT_TOKENS='0')
    results, sessions, gold = [], [], {}
    req = 0
    report = {
        'engine': str(engine), 'engine_sha256': digest(engine), 'model': str(args.model.resolve()),
        'model_bytes': args.model.stat().st_size, 'tokenizer_sha256': digest(Path(args.tokenizer) / 'tokenizer.json'),
        'context_capacity': args.context, 'maximum_input_tested': 8192, 'output_eos': 'disabled for fixed-length comparison',
        'sampling': 'greedy', 'dflash_vocabulary': 'full', 'mode_order': ['mtp3', 'dflash4', 'dflash4', 'mtp3', 'mtp3', 'dflash4'],
        'decode_rate_definition': '(generated_tokens - 1) / decode_seconds; first token comes from prefill',
        'environment': {k: v for k, v in env.items() if k.startswith('GDEC_')},
        'prompts': prompts, 'cases': [{'name': n, 'input_tokens': len(ids), 'output_tokens': count, 'ids': ids} for n, ids, count in cases],
        'sessions': sessions, 'results': results, 'finished': False,
    }
    def save():
        (args.output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    def measure(client, name, ids, count, mode, session):
        nonlocal req
        req += 1
        client.gen(req, [100], 1)  # displace the previous prompt before every measurement
        req += 1
        started = time.monotonic()
        tokens, stat = client.gen(req, ids, count)
        elapsed = time.monotonic() - started
        assert stat[2] == 'length' and len(tokens) == count, stat
        assert int(stat[10]) == 0, ('unexpected prompt reuse', stat)
        expected = 0 if mode == 'serial' else 1 if mode == 'mtp3' else 2
        assert int(stat[7]) == expected, ('wrong effective drafter', mode, stat)
        drafted, accepted = int(stat[11]), int(stat[9]) - int(stat[8])
        if mode != 'serial':
            assert drafted > 0 and int(stat[8]) > 0, stat
        if mode == 'serial':
            gold[name] = tokens
        item = {'case': name, 'mode': mode, 'session': session, 'input_tokens': len(ids), 'output_tokens': len(tokens),
                'prefill_ms': float(stat[5]), 'decode_ms': float(stat[6]), 'elapsed_seconds': elapsed,
                'decode_tps': (len(tokens)-1)*1000/float(stat[6]), 'prefill_tps': len(ids)*1000/float(stat[5]),
                'drafted': drafted, 'accepted': accepted, 'acceptance': accepted/drafted if drafted else None,
                'rounds': int(stat[8]), 'cached_tokens': int(stat[10]), 'serial_token_parity': tokens == gold.get(name),
                'output_token_sha256': hashlib.sha256(json.dumps(tokens).encode()).hexdigest(), 'output_ids': tokens}
        results.append(item); save()
        print(json.dumps({k: v for k, v in item.items() if k != 'output_ids'}), flush=True)
    save()
    for session, mode in enumerate(report['mode_order']):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', args.port))
        runenv = env | {'GDEC_QWEN27_MTP': '1' if mode == 'mtp3' else '0',
                        'GDEC_QWEN27_DFLASH': '1' if mode == 'dflash4' else '0',
                        'GDEC_QWEN27_MTP_GAMMA': '3', 'GDEC_QWEN27_DFLASH_GAMMA': '4'}
        cmd = [str(engine), str(args.model.resolve()), '--serve', '--host', '127.0.0.1',
               '--port', str(args.port), '--maxctx', str(args.context)]
        with (args.output / f'{session}-{mode}.log').open('w', encoding='utf8') as log:
            child = subprocess.Popen(cmd, cwd=args.output, env=runenv, stdout=log, stderr=log,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            record = {'session': session, 'mode': mode, 'pid': child.pid, 'command': cmd, 'exited': False}
            sessions.append(record); save(); print('START', session, mode, child.pid, flush=True)
            client = None
            try:
                deadline = time.monotonic()+300
                while client is None:
                    if child.poll() is not None: raise RuntimeError(f'{mode} exited {child.returncode}')
                    try: client = Client(args.port, 1 if mode == 'mtp3' else 2)
                    except OSError:
                        if time.monotonic() > deadline: raise TimeoutError(mode)
                        time.sleep(.25)
                client.socket.settimeout(300)
                client.send('INFO'); record['info'] = client.read()
                assert record['info'].split()[1] == ('1' if mode == 'mtp3' else '2'), record
                client.gen(900000+session, (segment*30)[:512], 32)  # excluded warmup
                for name, ids, count in cases if session % 2 == 0 else reversed(cases):
                    if session == 0:
                        client.drafter = 0; measure(client, name, ids, count, 'serial', session)
                        client.drafter = 1
                    measure(client, name, ids, count, mode, session)
                client.send('MEM'); record['memory'] = client.read()
            finally:
                try:
                    if client is not None: client.close()
                finally:
                    child.terminate()
                    try: child.wait(timeout=30)
                    except subprocess.TimeoutExpired: child.kill(); child.wait(timeout=10)
                    record['exited'] = child.poll() is not None; record['exit_code'] = child.returncode
                    save()
    report['summary'] = []
    for name, _, _ in cases:
        row = {'case': name}
        for mode in ['mtp3', 'dflash4']:
            sample = [r for r in results if r['case'] == name and r['mode'] == mode]
            row[mode] = {'samples': len(sample), 'median_decode_tps': statistics.median(r['decode_tps'] for r in sample),
                         'min_decode_tps': min(r['decode_tps'] for r in sample), 'max_decode_tps': max(r['decode_tps'] for r in sample),
                         'median_prefill_ms': statistics.median(r['prefill_ms'] for r in sample),
                         'median_total_seconds': statistics.median(r['elapsed_seconds'] for r in sample),
                         'acceptance': sum(r['accepted'] for r in sample)/sum(r['drafted'] for r in sample),
                         'serial_token_parity': all(r['serial_token_parity'] for r in sample)}
        row['dflash_vs_mtp_ratio'] = row['dflash4']['median_decode_tps']/row['mtp3']['median_decode_tps']
        report['summary'].append(row)
    report['finished'] = True; save(); print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__': main()
