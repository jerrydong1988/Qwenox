"""Synchronization contracts against synthetic homes; never reads live clients."""
import copy,json,sqlite3,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
import harness_sync as h

MODEL='qwen3.8-27b-hgn';URL='http://127.0.0.1:18861/v1';SECRET='DO-NOT-EXPOSE-TEST-CREDENTIAL'
class SyncTests(unittest.TestCase):
    def test_one_million_token_launcher_context(self):
        params={'model': 'qwen4-35b-a3b-uncensored-hgn-ht4', 'context': 1048576, 'base_url': URL}
        h.check_desired(params)
        self.assertEqual(h.title('Qwenox · 1M',1048576),'Qwenox · 1M')
        with self.assertRaises(h.SyncError):
            h.check_desired({**params, 'context': 1048577})

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="qwenox-sync-test-");self.home=Path(self.tmp.name)/'home';self.root=Path(self.tmp.name)/'deployment';self.root.mkdir()
        self.desired={'model':MODEL,'context':262144,'base_url':URL}
        self.documents={
          'deepseek':[{'id':'llm-pi-ai','config':{'providers':{'gfx1151-engine':{'baseURL':URL,'headers':{'Authorization':SECRET},'models':[{'id':MODEL,'name':'Qwenox · 8K','contextWindow':8192,'maxTokens':2048}]}}}},{'id':'defaults','config':{'provider':'keep','model':'keep'}}],
          'opencode':{'providers':{'gfx1151-engine':{'settings':{'baseURL':URL,'apiKey':SECRET},'models':{MODEL:{'name':'Qwenox · 8K','limit':{'context':8192,'output':2048},'capabilities':{'tools':True}}}},'other':{'keep':True}}},
          'hermes':{'providers':{'gfx1151-engine':{'base_url':URL,'model':'another-model','context_length':131072,'api_key':SECRET,'models':{MODEL:{'context_length':8192,'supports_vision':False}}}}},
          'zcode':{'config':{'providerConfigRules':{'providerRules':[{'providerId':'gfx1151-engine','config':{'api':{'baseUrl':URL},'access':{'apiKey':SECRET}}}]},'modelConfigRules':{'providerModelRules':[{'providerId':'gfx1151-engine','modelId':MODEL,'config':{'properties':{'contextWindow':8192,'supportsToolCall':True},'optionSpecs':{'maxOutputTokens':{'max':2048,'map':'unchanged'}}}}]}}},
          'workbuddy':[{'id':MODEL,'url':URL,'apiKey':SECRET,'name':'Qwenox · 8K','maxInputTokens':6144,'maxOutputTokens':2048},{'id':MODEL,'url':'http://127.0.0.1:8080/v1','keep':True}],
        }
        for key,value in self.documents.items():
            p=self.home/h.FILES[key][1];p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value),encoding='utf8')
        p=self.home/h.FILES['octop'][1];p.parent.mkdir(parents=True)
        with h.database(p) as db:
            db.execute('CREATE TABLE providers(id INTEGER PRIMARY KEY,name TEXT,base_url TEXT,api_key TEXT,models_json TEXT)')
            model={'id':MODEL,'name':'Qwenox · 8K','context_window':8192,'max_input_tokens':6144,'max_output_tokens':2048,'max_tokens':2048,'input':['text']}
            db.execute('INSERT INTO providers VALUES(4,?,?,?,?)',('Qwenox',URL,SECRET,json.dumps([model,{'id':'other','keep':True}])))
            db.execute('CREATE TABLE conversations(id INTEGER PRIMARY KEY,content TEXT)');db.execute("INSERT INTO conversations VALUES(1,'preserve')")
        p=self.home/h.FILES['copilot'][1];p.parent.mkdir(parents=True)
        with h.database(p) as db:
            db.execute('CREATE TABLE model_providers(id TEXT PRIMARY KEY,name TEXT,settings_json TEXT)')
            db.execute('CREATE TABLE provider_models(id TEXT PRIMARY KEY,provider_id TEXT,model_id TEXT,display_name TEXT,max_prompt_tokens INTEGER,max_output_tokens INTEGER,supports_vision INTEGER)')
            db.execute('INSERT INTO model_providers VALUES(?,?,?)',('provider','Qwenox',json.dumps({'baseUrl':URL,'authKind':'api_key'})))
            db.execute('INSERT INTO provider_models VALUES(?,?,?,?,?,?,?)',('model','provider',MODEL,'Qwenox · 8K',6144,2048,0))
            db.execute('CREATE TABLE sessions(id INTEGER PRIMARY KEY,content TEXT)');db.execute("INSERT INTO sessions VALUES(1,'preserve')")
    def tearDown(self):self.tmp.cleanup()
    def request(self,clients=None):
        preview=h.preview(self.desired,self.home)
        self.assertNotIn(SECRET,json.dumps(preview))
        return {'desired':self.desired,'clients':clients or list(h.FILES),'fingerprints':{c['id']:c.get('fingerprint') for c in preview['clients']}}
    def test_preview_apply_preserves_other_data(self):
        before={k:(self.home/h.FILES[k][1]).read_bytes() for k in self.documents}
        req=self.request();self.assertTrue(all((self.home/h.FILES[k][1]).read_bytes()==v for k,v in before.items()))
        result=h.apply(req,self.home,self.root);self.assertTrue(result['ok']);self.assertNotIn(SECRET,json.dumps(result))
        after=h.preview(self.desired,self.home);self.assertTrue(all(c['status']=='current' for c in after['clients'] if c['id']!='cursor'))
        self.assertEqual(json.loads((self.home/h.FILES['opencode'][1]).read_text())['providers']['other'],{'keep':True})
        self.assertEqual(json.loads((self.home/h.FILES['workbuddy'][1]).read_text())[1],self.documents['workbuddy'][1])
        from ruamel.yaml import YAML
        d=YAML().load((self.home/h.FILES['deepseek'][1]).read_text());self.assertEqual(d[1],self.documents['deepseek'][1]);self.assertEqual(d[0]['config']['providers']['gfx1151-engine']['headers']['Authorization'],SECRET)
        d=YAML().load((self.home/h.FILES['hermes'][1]).read_text());self.assertEqual(d['providers']['gfx1151-engine']['context_length'],131072)
        for key,table in [('octop','conversations'),('copilot','sessions')]:
            with h.database(self.home/h.FILES[key][1]) as db:self.assertEqual(db.execute('SELECT * FROM '+table).fetchall(),[(1,'preserve')])
        manifest=json.loads((Path(result['backup'])/'manifest.json').read_text());self.assertEqual(len(manifest['clients']),7)
        for c in manifest['clients']:self.assertEqual(h.digest((Path(result['backup'])/c['backup']).read_bytes()),c['sha256'])
    def test_deepseek_dedicated_group_owns_model_and_credentials(self):
        import io
        from ruamel.yaml import YAML
        yaml=YAML()
        path=self.home/h.FILES['deepseek'][1]
        doc=yaml.load(path.read_text(encoding='utf8'))
        providers=doc[0]['config']['providers']
        old=providers['gfx1151-engine']
        mid='qwen4-35b-a3b-uncensored-hgn-ht4'
        new=providers['qwenox-35b']=copy.deepcopy(old)
        new['models'][0]['id']=mid
        new['headers']['Authorization']='Bearer group-key'
        old_copy=copy.deepcopy(old)
        buf=io.StringIO();yaml.dump(doc,buf);path.write_text(buf.getvalue(),encoding='utf8')
        self.desired.update(model=mid)
        self.assertEqual(h.client_connections('deepseek',self.desired,self.home)[0][1]['Authorization'],'Bearer group-key')
        result=h.apply(self.request(['deepseek']),self.home,self.root)
        self.assertTrue(result['ok'])
        saved=yaml.load(path.read_text(encoding='utf8'))[0]['config']['providers']
        self.assertEqual(saved['qwenox-35b']['models'][0]['contextWindow'],self.desired['context'])
        self.assertEqual(saved['gfx1151-engine'],old_copy)
        h.restore(Path(result['backup']),'deepseek',self.home)
        self.assertEqual(yaml.load(path.read_text(encoding='utf8')),doc)
        old['models'].append(copy.deepcopy(new['models'][0]))
        with self.assertRaises(h.SyncError):h.deepseek_model(doc,self.desired)

    def test_stale_preview_never_writes(self):
        request=self.request();p=self.home/h.FILES['opencode'][1];p.write_text(p.read_text()+'\n')
        before={k:(self.home/h.FILES[k][1]).read_bytes() for k in h.FILES}
        with self.assertRaises(h.SyncError):h.apply(request,self.home,self.root)
        self.assertTrue(all((self.home/h.FILES[k][1]).read_bytes()==v for k,v in before.items()))
    def test_malformed_yaml_does_not_hide_other_clients(self):
        (self.home/h.FILES['deepseek'][1]).write_text('secret: ['+SECRET)
        p=h.preview(self.desired,self.home);self.assertNotIn(SECRET,json.dumps(p));self.assertFalse(p['clients'][0]['available']);self.assertTrue(p['clients'][1]['available'])
    def test_budget_reduction(self):
        self.desired['context']=1024;r=h.apply(self.request(['workbuddy']),self.home,self.root);self.assertTrue(r['ok'])
        m=json.loads((self.home/h.FILES['workbuddy'][1]).read_text())[0];self.assertEqual((m['maxInputTokens'],m['maxOutputTokens']),(768,256))
    def test_wrong_endpoint_does_not_modify_provider(self):
        self.desired['base_url']='http://127.0.0.1:18871/v1';p=h.preview(self.desired,self.home);self.assertFalse(any(c['available'] for c in p['clients']))
    def test_atomic_file_failure_preserves_original(self):
        req=self.request(['workbuddy']);p=self.home/h.FILES['workbuddy'][1];old=p.read_bytes()
        replace=os.replace
        def fail_target(source,target):
            if Path(target)==p:raise PermissionError
            return replace(source,target)
        with patch('harness_sync.os.replace',side_effect=fail_target):result=h.apply(req,self.home,self.root)
        self.assertFalse(result['ok']);self.assertEqual(p.read_bytes(),old);self.assertFalse(list(p.parent.glob('*.qwenox-*')))
    def test_locked_sqlite_reports_partial_success(self):
        request=self.request(['octop','opencode']);p=self.home/h.FILES['octop'][1]
        with h.database(p) as lock:
            lock.execute('BEGIN IMMEDIATE')
            result=h.apply(request,self.home,self.root)
        self.assertFalse(result['ok']);self.assertEqual([r['status'] for r in result['results']],['failed','updated'])
    def test_duplicate_model_is_not_updated(self):
        p=self.home/h.FILES['workbuddy'][1];x=json.loads(p.read_text());x.append(copy.deepcopy(x[0]));p.write_text(json.dumps(x));before=p.read_bytes()
        public,_=h.inspect('workbuddy',self.desired,self.home);self.assertFalse(public['available']);self.assertEqual(p.read_bytes(),before)
    def test_restore_retains_new_database_sessions(self):
        result=h.apply(self.request(['octop','copilot']),self.home,self.root)
        for client,table in [('octop','conversations'),('copilot','sessions')]:
            with h.database(self.home/h.FILES[client][1]) as db:db.execute('INSERT INTO '+table+" VALUES(2,'new after backup')")
            h.restore(Path(result['backup']),client,self.home)
            with h.database(self.home/h.FILES[client][1]) as db:self.assertEqual(db.execute('SELECT count(*) FROM '+table).fetchone()[0],2)
            pub,_=h.inspect(client,self.desired,self.home);self.assertEqual(pub['status'],'ready')
    def test_restore_retains_new_credentials_and_settings(self):
        result=h.apply(self.request(['opencode']),self.home,self.root);p=self.home/h.FILES['opencode'][1];x=json.loads(p.read_text())
        x['providers']['other']['new_setting']='keep new setting';x['providers']['gfx1151-engine']['settings']['apiKey']='ROTATED-KEEP-NEW';p.write_text(json.dumps(x))
        h.restore(Path(result['backup']),'opencode',self.home);x=json.loads(p.read_text())
        self.assertEqual(x['providers']['other']['new_setting'],'keep new setting');self.assertEqual(x['providers']['gfx1151-engine']['settings']['apiKey'],'ROTATED-KEEP-NEW')
        self.assertEqual(x['providers']['gfx1151-engine']['models'][MODEL]['limit'],{'context':8192,'output':2048})
if __name__=='__main__':unittest.main()
