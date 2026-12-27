"""Credential synchronization and local probes in disposable synthetic clients."""
import copy
import http.server
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import harness_sync as h
from harness_sync_test import SyncTests, MODEL, SECRET

NEW = 'fixture-new-qwenox-key'


class MemoryCredentials:
    def __init__(self): self.values = {'provider': SECRET}
    def read(self, provider): return self.values.get(provider)
    def write(self, provider, value):
        if value is None: self.values.pop(provider, None)
        else: self.values[provider] = value


class AuthTests(unittest.TestCase):
    def setUp(self):
        SyncTests.setUp(self)
        self.store = MemoryCredentials()
        self.patcher = patch.object(h.credentials, 'STORE', self.store)
        self.patcher.start()
        self.desired.update(sync_api_key=True, api_key_configured=True, credential_revision='fixture:1')
        path=self.home/h.FILES['workbuddy'][1]
        data=json.loads(path.read_text())
        for mid in ['qwen3.8-flash-next','qwen3.8-flash-next-gguf']:
            data.append(dict(data[0],id=mid))
        path.write_text(json.dumps(data))

    def tearDown(self):
        self.patcher.stop()
        SyncTests.tearDown(self)

    def request(self,clients=None,key=NEW):
        p=h.preview(self.desired,self.home,key)
        self.assertNotIn(SECRET,json.dumps(p));self.assertNotIn(key,json.dumps(p)) if key else None
        return {'desired':self.desired,'clients':clients or list(h.FILES),
                'fingerprints':{c['id']:c.get('fingerprint') for c in p['clients']}}

    def test_all_seven_update_all_endpoint_credentials_and_redact(self):
        result=h.apply(self.request(),self.home,self.root,NEW)
        self.assertTrue(result['ok']);self.assertEqual(len(result['results']),7)
        self.assertNotIn(NEW,json.dumps(result));self.assertNotIn(SECRET,json.dumps(result))
        for c in h.FILES:
            connections=h.client_connections(c,self.desired,self.home)
            self.assertTrue(all(headers['Authorization']=='Bearer '+NEW for _,headers in connections))
            self.assertEqual(len(connections),3 if c=='workbuddy' else 1)
        current=h.preview(self.desired,self.home,NEW)
        self.assertTrue(all(c['status']=='current' for c in current['clients'] if c['id']!='cursor'))
        backup=Path(result['backup'])
        self.assertNotIn(NEW,(backup/'manifest.json').read_text())
        self.assertNotIn(NEW.encode(),(backup/'credentials.dpapi').read_bytes())
        wb=json.loads((self.home/h.FILES['workbuddy'][1]).read_text())
        self.assertEqual(wb[1],self.documents['workbuddy'][1])

    def test_optional_capacity_only_preserves_credentials(self):
        self.desired.pop('sync_api_key')
        req=self.request(key=None);result=h.apply(req,self.home,self.root)
        self.assertTrue(result['ok']);self.assertNotIn('credential_backup',json.loads((Path(result['backup'])/'manifest.json').read_text()))
        self.assertEqual(self.store.read('provider'),SECRET)

    def hermes_config_pool(self):
        path=self.home/h.FILES['hermes'][1];document=json.loads(path.read_text())
        provider=document['providers']['gfx1151-engine'];provider['name']='Qwenox'
        path.write_text(json.dumps(document))
        entry={'source':'config:Qwenox','auth_type':'api_key','base_url':self.desired['base_url'],
               'secret_fingerprint':'sha256:'+h.hashlib.sha256(provider['api_key'].encode()).hexdigest()[:16]}
        auth=path.with_name('auth.json');auth.write_text(json.dumps({'credential_pool':{'custom:qwenox':[entry]}}))
        return auth,entry

    def test_hermes_config_pool_can_verify_without_writing_pool(self):
        auth,entry=self.hermes_config_pool();before=auth.read_bytes()
        connections=h.client_connections('hermes',self.desired,self.home)
        self.assertEqual(connections[0][1]['Authorization'],'Bearer '+SECRET)
        self.assertEqual(auth.read_bytes(),before)
        # A read-only probe does not grant permission to rotate pool credentials.
        item=next(c for c in h.preview(self.desired,self.home,NEW)['clients'] if c['id']=='hermes')
        self.assertFalse(item['available'])

    def test_hermes_pool_verification_rejects_independent_or_stale_credentials(self):
        auth,entry=self.hermes_config_pool()
        for change in ({'source':'manual'},{'secret_fingerprint':'sha256:stale'},
                       {'access_token':'independent-key'},{'last_status':'dead'},
                       {'base_url':'http://127.0.0.1:9999/v1'}):
            with self.subTest(change=change):
                auth.write_text(json.dumps({'credential_pool':{'custom:qwenox':[{**entry,**change}]}}))
                with self.assertRaises(h.SyncError):h.client_connections('hermes',self.desired,self.home)
        auth.write_text(json.dumps({'credential_pool':{'custom:qwenox':[entry,{'source':'manual'}]}}))
        with self.assertRaises(h.SyncError):h.client_connections('hermes',self.desired,self.home)

    def test_no_auth_uses_compatible_placeholder(self):
        result=h.apply(self.request(key=''),self.home,self.root,'');self.assertTrue(result['ok'])
        for c in h.FILES:
            self.assertTrue(all(headers['Authorization']=='Bearer sk-local' for _,headers in h.client_connections(c,self.desired,self.home)))

    def test_key_rollback_is_scoped_and_does_not_remove_new_sessions(self):
        result=h.apply(self.request(),self.home,self.root,NEW)
        for c in h.FILES:
            h.restore(Path(result['backup']),c,self.home)
            self.assertTrue(all(headers['Authorization']==('Bearer '+SECRET if c!='deepseek' else SECRET) for _,headers in h.client_connections(c,self.desired,self.home)))
        for c,table in [('octop','conversations'),('copilot','sessions')]:
            with h.database(self.home/h.FILES[c][1]) as db:self.assertEqual(db.execute('SELECT count(*) FROM '+table).fetchone()[0],1)

    def test_restore_preserves_later_credential_rotation(self):
        result=h.apply(self.request(['copilot']),self.home,self.root,NEW)
        self.store.write('provider','later-key')
        with self.assertRaises(h.SyncError):h.restore(Path(result['backup']),'copilot',self.home)
        self.assertEqual(self.store.read('provider'),'later-key')

    def test_copilot_credential_change_invalidates_preview(self):
        req=self.request(['copilot']);self.store.write('provider','other-key')
        with self.assertRaises(h.SyncError):h.apply(req,self.home,self.root,NEW)
        self.assertEqual(self.store.read('provider'),'other-key')

    def test_database_failure_rolls_back_credential(self):
        req=self.request(['copilot'])
        with h.database(self.home/h.FILES['copilot'][1]) as db:
            db.execute("CREATE TRIGGER fail_auth_update BEFORE UPDATE ON provider_models BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
        result=h.apply(req,self.home,self.root,NEW)
        self.assertFalse(result['ok']);self.assertEqual(self.store.read('provider'),SECRET)

    def test_hermes_missing_key_added_and_removed_on_rollback(self):
        path=self.home/h.FILES['hermes'][1];data=json.loads(path.read_text());del data['providers']['gfx1151-engine']['api_key'];path.write_text(json.dumps(data))
        result=h.apply(self.request(['hermes']),self.home,self.root,NEW);self.assertTrue(result['ok'])
        h.restore(Path(result['backup']),'hermes',self.home)
        from ruamel.yaml import YAML
        self.assertNotIn('api_key',YAML().load(path.read_text())['providers']['gfx1151-engine'])

    def test_missing_private_key_never_changes_any_client(self):
        with self.assertRaises(h.SyncError):h.preview(self.desired,self.home)

    def test_auth_only_rollback_preserves_later_capacity_edit(self):
        h.apply(self.request(),self.home,self.root,NEW)
        rotated='fixture-rotated-key'
        result=h.apply(self.request(['opencode','octop','copilot'],key=rotated),self.home,self.root,rotated)
        path=self.home/h.FILES['opencode'][1];data=json.loads(path.read_text())
        data['providers']['gfx1151-engine']['models'][MODEL]['limit']['context']=65536;path.write_text(json.dumps(data))
        with h.database(self.home/h.FILES['octop'][1]) as db:
            models=json.loads(db.execute('SELECT models_json FROM providers').fetchone()[0]);models[0]['context_window']=65536
            db.execute('UPDATE providers SET models_json=?',(json.dumps(models),))
        with h.database(self.home/h.FILES['copilot'][1]) as db:db.execute('UPDATE provider_models SET max_prompt_tokens=65536')
        for client in ['opencode','octop','copilot']:h.restore(Path(result['backup']),client,self.home)
        self.assertEqual(json.loads(path.read_text())['providers']['gfx1151-engine']['models'][MODEL]['limit']['context'],65536)
        with h.database(self.home/h.FILES['octop'][1]) as db:self.assertEqual(json.loads(db.execute('SELECT models_json FROM providers').fetchone()[0])[0]['context_window'],65536)
        with h.database(self.home/h.FILES['copilot'][1]) as db:self.assertEqual(db.execute('SELECT max_prompt_tokens FROM provider_models').fetchone()[0],65536)
        self.assertEqual(self.store.read('provider'),NEW)

    def test_verify_uses_each_saved_credential_and_refuses_bad_key(self):
        seen=[]
        class API(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def answer(self,body):
                data=json.dumps(body).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            def authorized(self):
                seen.append((self.command,self.path,self.headers.get('Authorization')))
                if self.headers.get('Authorization')=='Bearer '+NEW:return True
                self.send_error(401);return False
            def do_GET(self):
                if self.authorized():self.answer({'data':[{'id':MODEL}]})
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                if self.authorized():self.answer({'choices':[{'message':{'content':'QWENOX_OK'}}]})
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),API);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            old=self.desired['base_url'];new=f'http://127.0.0.1:{server.server_port}/v1'
            for c in self.documents:
                path=self.home/h.FILES[c][1];path.write_text(path.read_text().replace(old,new))
            with h.database(self.home/h.FILES['octop'][1]) as db:db.execute('UPDATE providers SET base_url=?',(new,))
            with h.database(self.home/h.FILES['copilot'][1]) as db:db.execute('UPDATE model_providers SET settings_json=?',(json.dumps({'baseUrl':new,'authKind':'api_key'}),))
            self.desired['base_url']=new
            self.assertTrue(h.apply(self.request(),self.home,self.root,NEW)['ok'])
            result=h.verify({'desired':self.desired,'clients':list(h.FILES)},self.home)
            self.assertTrue(result['ok']);self.assertEqual(len(seen),16)
            self.assertNotIn(NEW,json.dumps(result))
            self.store.write('provider','wrong-key')
            result=h.verify({'desired':self.desired,'clients':['copilot']},self.home)
            self.assertFalse(result['ok']);self.assertEqual(result['results'][0]['http_status'],401)
        finally:server.shutdown();server.server_close();thread.join(timeout=3)


if __name__=='__main__':unittest.main()
