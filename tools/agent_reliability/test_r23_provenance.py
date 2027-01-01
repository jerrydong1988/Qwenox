"""Exercise the actual R23 wrapper and independent CPU grading without a server."""
import ast
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fixture
import r23_client as client
import r23_provenance as p
import r23_report as report
from test_code_action_guard import GOOD, SUBMIT, TEST, change
from test_r14_agent_client_cpu import FakeAPI, rec, usage


class API(FakeAPI):
    def get_json(self, path, artifact):
        value = super().get_json(path, artifact)
        if path == '/health':
            value['context'] = 131072
        return value

    def chat(self, body, path, turn):
        self.calls += 1
        self.rows.append(rec(self.calls, mode=1, cached=0))
        turn['http_wall_s'] = .4
        actions = [('read_resource', {'resource': r}) for r in ('overview', 'parser', 'tests')]
        actions += [TEST, change(GOOD), TEST, SUBMIT]
        calls = [dict(id=str(i), type='function', function=dict(name=name, arguments=json.dumps(args)))
                 for i, (name, args) in enumerate(actions)]
        return dict(model='model', message=dict(role='assistant', content='', tool_calls=calls),
                    usage=usage(cached=0), finish_reason='tool_calls', first_nonempty_delta_s=.1,
                    first_output_delta_s=.1)


class Provenance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=fixture.HOME)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root/'case'/'result.json'
        self.manifest = dict(provenance_version=2, client_sources=p.client_sources(), weights=[],
                             api_sha256='api', engine_sha256='engine', records=[
                                 dict(tag='case', arm='hybrid', policy='fixed8192', scenario='code',
                                      variant='r22-a', repeat=1, phase='primary')])

    def run_client(self):
        argv = ['r23_client.py', '--scenario', 'code', '--variant', 'r22-a', '--policy', 'fixed8192',
                '--identity', 'offline', '--output', str(self.output), '--work-dir', str(self.root/'work')]
        with patch.object(sys, 'argv', argv), patch.object(client.client, 'LocalAPI', API):
            client.main()
        return report.read(self.output)

    def test_runtime_import_closure(self):
        root = Path(__file__).parent
        local = {f.stem for f in root.glob('*.py')}
        needed = {'r23_client', 'fixture'}
        visited = set()
        while needed:
            name = needed.pop()
            visited.add(name)
            for node in ast.walk(ast.parse((root/(name+'.py')).read_text(encoding='utf8'))):
                if isinstance(node, ast.Import):
                    needed.update(({a.name for a in node.names} & local) - visited)
                elif isinstance(node, ast.ImportFrom) and node.module in local - visited:
                    needed.add(node.module)
        self.assertEqual({name+'.py' for name in visited}, p.REQUIRED)

    def test_every_source_required_and_frozen(self):
        m = self.manifest
        p.validate_manifest(m, False)
        for name in p.REQUIRED:
            bad = copy.deepcopy(m)
            del bad['client_sources'][name]
            with self.assertRaises(ValueError):
                p.validate_manifest(bad, False)
            for value in (None, 'bad', '0'*64):
                result = self.result_stub()
                sources = result['r23_provenance']['implementation_sha256']
                if value is None:
                    del sources[name]
                else:
                    sources[name] = value
                with self.assertRaises(ValueError):
                    p.validate_result(result, m, False)

    def result_stub(self):
        sources = self.manifest['client_sources']
        return dict(client_sha256=sources['r14_agent_client.py'], fixture_sha256=sources['fixture.py'],
                    r23_provenance=dict(provenance_version=2, implementation_sha256=sources.copy(),
                                        base_fixture_sha256=sources['fixture.py']))

    def test_explicit_legacy_only(self):
        sources = self.manifest['client_sources']
        old = dict(client_sources={k: sources[k] for k in p.LEGACY | p.FIXTURE})
        result = self.result_stub()
        with self.assertRaises(ValueError):
            p.validate_manifest(old, False)
        p.validate_manifest(old, True)
        with self.assertRaises(ValueError):
            p.validate_result(result, old, True)
        result['r23_provenance'].pop('provenance_version')
        result['r23_provenance']['implementation_sha256'] = {k: sources[k] for k in p.LEGACY}
        p.validate_result(result, old, True)
        with self.assertRaises(ValueError):
            p.validate_result(result, self.manifest, False)

    def test_output_not_owned(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b'{}')
        with self.assertRaises(RuntimeError):
            self.run_client()
        self.assertEqual(self.output.read_bytes(), b'{}')

    def test_ambiguous_evidence(self):
        with self.assertRaises(ValueError):
            json.loads('{"success":false,"success":true}', object_pairs_hook=report.unique_fields)
        for version in (2.0, True, 3, None):
            with self.assertRaises(ValueError):
                p.validate_manifest(dict(self.manifest, provenance_version=version), False)
        self.manifest['client_sources']['unexpected.py'] = 'a'*64
        with self.assertRaises(ValueError):
            p.validate_manifest(self.manifest, False)

    def test_finish_is_not_a_grade(self):
        response = dict(finish_reason='stop', message={})
        checks = dict(overview_read=True, structured_submission_stored=True, fixture_unchanged=True,
                      complete_invoices_and_payments_read=True, actual_read_only_SQL_executed=True,
                      exact_structured_ground_truth=True)
        task = dict(finish='natural_final', scenario='office', success=True,
                    evaluation=dict(success=True, checks=checks),
                    turns=[dict(assembled_response=response)])
        self.assertFalse(p.completion(task)['early_stop'])
        for bad in ('max_turns', 'client_fatal'):
            with self.assertRaises(ValueError):
                p.completion(dict(task, finish=bad))
        response['finish_reason'] = 'length'
        with self.assertRaises(ValueError):
            p.completion(task)

    def test_client_and_fixture_must_match_manifest(self):
        for field in ('client_sha256', 'fixture_sha256'):
            result = self.result_stub()
            result[field] = '0'*64
            with self.assertRaises(ValueError):
                p.validate_result(result, self.manifest, False)

    def test_wrapper_to_report(self):
        result = self.run_client()
        task = result['tasks'][0]
        for path, value in [('manifest.json', self.manifest), ('case/api-identity.json', dict(sha256='api')),
                            ('case.identity.json', dict(engine_sha256='engine', env={}, ready_s=1))]:
            (self.root/path).write_text(json.dumps(value), encoding='utf8')
        summary = report.summarize(self.root, allow_partial=True)
        self.assertEqual(summary['successful_finish_counts'], {'verified_submission': 1})
        self.assertEqual(summary['aggregates'][0]['finish_counts'], {'verified_submission': 1})
        self.assertFalse(summary['complete'])
        self.assertEqual(summary['source_coverage'], 'v2')
        for field in ('private_contract_cases_pass', 'current_source_public_test_passed'):
            bad = copy.deepcopy(task)
            bad['evaluation']['checks'][field] = False
            with self.assertRaises(ValueError):
                p.completion(bad)
        bad = copy.deepcopy(task)
        bad['evaluation']['details']['source_sha256'] = '0'*64
        with self.assertRaises(ValueError):
            p.completion(bad)
        bad = copy.deepcopy(task)
        bad['turns'][-1]['assembled_response']['message']['tool_calls'] = []
        with self.assertRaises(ValueError):
            p.completion(bad)
        task['evaluation']['success'] = False
        with self.assertRaises(ValueError):
            p.completion(task)
        task['success'] = False
        self.assertFalse(p.completion(task)['independent_grade'])
        task['tool_results'][-1]['result']['result']['stored'] = False
        with self.assertRaises(ValueError):
            p.completion(task)


if __name__ == '__main__':
    unittest.main()
