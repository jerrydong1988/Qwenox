"""Frozen R23 client inventory. Report verification never reads today's client."""
import hashlib
import json
from pathlib import Path
import re


VERSION = 2
LEGACY = frozenset({
    'r23_client.py', 'r23_variants.py', 'r22_variants.py', 'r14_agent_client.py',
    'budget_recovery.py', 'ledger_verifier.py', 'delivery_guard.py',
})
FIXTURE = {'fixture.py', 'task_contracts.py'}
REQUIRED = LEGACY | FIXTURE | {
    'tool_recovery.py', 'code_action_guard.py', 'edit_guard.py', 'read_policy.py',
    'r23_provenance.py',
}


def client_sources():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in sorted(REQUIRED)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(values, expected):
    require(isinstance(values, dict) and set(values) == expected, 'Unexpected R23 source inventory')
    for name, value in values.items():
        require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value),
                f'Invalid SHA-256 for {name}')


def validate_manifest(manifest, legacy):
    version = manifest.get('provenance_version')
    if legacy:
        require('provenance_version' not in manifest, 'Legacy mode requires an unversioned manifest')
    else:
        require(type(version) is int and version == VERSION, 'Expected R23 provenance v2')
    inventory(manifest.get('client_sources'), LEGACY | FIXTURE if legacy else REQUIRED)


def validate_result(result, manifest, legacy):
    provenance = result.get('r23_provenance')
    require(isinstance(provenance, dict), 'Missing R23 provenance')
    version = provenance.get('provenance_version')
    if legacy:
        require('provenance_version' not in provenance, 'Mixed R23 versions')
    else:
        require(type(version) is int and version == VERSION, 'Missing R23 case version')
    sources = provenance.get('implementation_sha256')
    inventory(sources, LEGACY if legacy else REQUIRED)
    frozen = manifest['client_sources']
    for name, value in sources.items():
        require(frozen[name] == value, f'Client changed: {name}')
    require(result.get('client_sha256') == frozen['r14_agent_client.py'], 'R14 hash mismatch')
    require(result.get('fixture_sha256') == provenance.get('base_fixture_sha256') == frozen['fixture.py'],
            'Fixture hash mismatch')


def completion(task, legacy=False):
    """The guard can stop generation, but only the independent evaluator can pass it."""
    finish = task['finish']
    grade = task['evaluation']['success']
    require(type(grade) is bool and type(task['success']) is bool, 'Invalid verdict')
    if grade:
        checks = task['evaluation']['checks']
        required = {'overview_read', 'structured_submission_stored', 'fixture_unchanged'}
        if task['scenario'] == 'code':
            required.update({'parser_and_tests_read', 'baseline_test_before_first_edit',
                             'function_actually_changed', 'current_source_public_test_passed',
                             'private_contract_cases_pass', 'truthful_structured_submission'})
        else:
            require(task['scenario'] == 'office', 'Unknown scenario')
            required.update({'complete_invoices_and_payments_read', 'actual_read_only_SQL_executed',
                             'exact_structured_ground_truth'})
        require(required <= checks.keys() and all(v is True for v in checks.values()),
                'Missing or negative independent checks')
    if finish == 'verified_submission':
        require(not legacy and task['scenario'] == 'code', 'Invalid early stop')
        tools = task['tool_results']
        require(bool(tools), 'Missing submission')
        last = tools[-1]
        response = task['turns'][-1]['assembled_response']
        require(response['finish_reason'] == 'tool_calls'
                and last['call'] in response['message']['tool_calls'], 'Unlinked submission')
        answer = last['parsed_arguments'].get('result')
        require(last['call']['function']['name'] == 'submit_result'
                and last['turn'] == task['turns'][-1]['turn']
                and last['returned_failure'] is False and last['result']['ok'] is True
                and last['result']['result']['stored'] is True
                and isinstance(answer, dict) and answer.get('tests_passed') is True
                and isinstance(answer.get('summary'), str) and answer['summary'].strip(),
                'Missing stored submission')
        if grade:
            evaluation = task['evaluation']
            require(evaluation['details']['submission'] == answer, 'Graded submission differs')
            expected = evaluation['details']['source_sha256']
            require(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected),
                    'Missing graded source')
            changed = passing = None
            for entry in tools[:-1]:
                if entry['call']['function']['name'] != 'code_action' or entry['returned_failure']:
                    continue
                action = entry['parsed_arguments']['action']
                data = entry['result']['result']
                if action == 'replace':
                    changed = data.get('source_sha256')
                    passing = None
                elif action == 'test':
                    passing = data.get('source_sha256') if data.get('success') is True else None
            require(changed == passing == expected, 'Tested and graded sources differ')
    elif finish == 'natural_final':
        response = task['turns'][-1]['assembled_response']
        require(response['finish_reason'] == 'stop' and not response['message'].get('tool_calls'),
                'Missing natural finish')
    require(task['success'] == (finish in ('natural_final', 'verified_submission') and grade),
            'Verdict contradicts finish or independent grade')
    return dict(independent_grade=grade, early_stop=finish == 'verified_submission')


if __name__ == '__main__':
    print(json.dumps(dict(provenance_version=VERSION, client_sources=client_sources()), indent=2))
