"""Local, preview-first capacity and optional API credential synchronization.

Build with tools/build_harness_sync.py for a self-contained Windows helper.
The launcher supplies a fixed deployment root; paths cannot be supplied by HTTP.
"""
from __future__ import annotations
import argparse
import copy
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
import urllib.request
import urllib.error
from contextlib import contextmanager
from ruamel.yaml import YAML
import harness_credentials as credentials

FILES = {
    'deepseek': ('DeepSeek Harness', '.dsh/profiles/desktop/cordis.patch.yml'),
    'opencode': ('OpenCode', '.config/opencode/opencode.json'),
    'hermes': ('Hermes', 'AppData/Local/hermes/config.yaml'),
    'zcode': ('ZCode', '.zcode/v2/provider_config.json'),
    'workbuddy': ('WorkBuddy AI', '.workbuddy-ai/models.json'),
    'octop': ('Octop', '.octop/octop.db'),
    'copilot': ('GitHub Copilot', '.copilot/data.db'),
}
class SyncError(Exception): pass
@contextmanager
def database(*args,**kwargs):
    db=sqlite3.connect(*args,**kwargs)
    try:
        with db:yield db
    finally:db.close()
def digest(value):
    data=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')
    return hashlib.sha256(data).hexdigest()
def budget(context, previous):
    if not isinstance(previous,int) or isinstance(previous,bool) or previous<=0:raise SyncError('Unknown output budget; configure the client first')
    return min(previous,max(1,context//4)) if previous>=context else previous
def title(name,ctx):
    if not isinstance(name,str):return name
    suffix=re.search(r' · (\d+)([KM])$',name)
    if not suffix:return name
    scale=1048576 if suffix[2]=='M' else 1024
    if int(suffix[1])*scale==ctx:return name
    return name[:suffix.start()]+' · '+str(ctx//1024)+'K'
def rowchange(changes,path,before,after):
    if before!=after:changes.append({'field':path,'before':before,'after':after})
def update(obj,key,value,changes,path=''):
    if key not in obj:raise SyncError('Missing client field: '+key)
    rowchange(changes,path+key,obj[key],value);obj[key]=value
def model_budget(obj,ctx,changes,context_key=None,output_key=None,input_key=None):
    out=budget(ctx,obj[output_key]) if output_key else None
    if context_key:update(obj,context_key,ctx,changes)
    if output_key:update(obj,output_key,out,changes)
    if input_key:update(obj,input_key,ctx-out,changes)
def require_url(url,desired):
    if str(url).rstrip('/')!=desired['base_url'].rstrip('/'):raise SyncError('API address differs; this provider is not selected')
def one(items):
    if len(items)!=1:raise SyncError('Model is missing or ambiguous in this client')
    return items[0]

def deepseek_model(document, desired):
    plugin=one([v for v in document if v.get('name')=='@deepseek-ai/dsh-llm-pi-ai' or v.get('id')=='llm-pi-ai'])
    providers=plugin['config']['providers']
    matches=[]
    for group in ('gfx1151-engine','qwenox-35b'):
        if group in providers:
            provider=providers[group]
            matches.extend((provider,m) for m in provider['models'] if m['id']==desired['model'])
    provider,model=one(matches)
    require_url(provider['baseURL'],desired)
    return provider,model

def check_desired(d):
    if not isinstance(d,dict) or not isinstance(d.get('model'),str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,128}',d['model']):raise SyncError('Invalid model ID')
    if type(d.get('context')) is not int or not 1024<=d['context']<=1048576:raise SyncError('Invalid context capacity')
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):\d{1,5}/v1',d.get('base_url','')):raise SyncError('Only a local API can be synchronized')
    if 'sync_api_key' in d and type(d['sync_api_key']) is not bool:raise SyncError('Invalid credential synchronization option')

def credential_value(d,key):
    if not d.get('sync_api_key'):return None
    if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9._~+/=-]{0,256}',key):raise SyncError('Saved API key is unavailable or invalid; save it in the launcher first')
    # Some clients require a nonempty SDK credential even for an open local API.
    return key or 'sk-local'

def auth_targets(client,x,d):
    """Exact fields actually read by the installed clients; no broad secret search."""
    if client=='deepseek':
        p,_=deepseek_model(x,d)
        headers=p.setdefault('headers',{});names=[k for k in headers if k.lower()=='authorization']
        if len(names)>1:raise SyncError('Ambiguous authorization headers')
        return [(headers,names[0] if names else 'Authorization','Bearer ','provider')]
    if client=='opencode':
        p=x['providers']['gfx1151-engine']['settings'];require_url(p['baseURL'],d);return [(p,'apiKey','','provider')]
    if client=='hermes':
        p=x['providers']['gfx1151-engine'];require_url(p['base_url'],d)
        if p.get('key_cmd') or p.get('key_env'):raise SyncError('Hermes uses an external credential source; configure it in Hermes')
        return [(p,'api_key','','provider')]
    if client=='zcode':
        p=one([v for v in x['config']['providerConfigRules']['providerRules'] if v['providerId']=='gfx1151-engine'])['config'];require_url(p['api']['baseUrl'],d)
        if p['access'].get('type') not in (None,'apiKey','api-key','api_key'):raise SyncError('Unsupported ZCode credential mode')
        return [(p['access'],'apiKey','','provider')]
    if client=='workbuddy':
        matches=[m for m in x if m.get('url','').rstrip('/')==d['base_url'].rstrip('/')]
        if not matches:raise SyncError('Model is missing or ambiguous in this client')
        return [(m,'apiKey','',m['id']) for m in matches]
    if client=='octop':return [(x['row'],'api_key','','provider')]
    return [(x,'credential','','provider')]

def edit_auth(client,x,d,key,changes):
    value=credential_value(d,key)
    if value is None:return
    for obj,field,prefix,label in auth_targets(client,x,d):
        before=obj.get(field);after=prefix+value
        if before!=after:
            changes.append({'field':'api_key','scope':label,'secret':True,'before':'configured' if before else 'empty','after':'replace' if key else 'no_auth'})
            obj[field]=after

def check_hermes_pool(home,d,provider=None):
    path=home/'AppData/Local/hermes/auth.json'
    if not path.exists():return
    pools=json.loads(path.read_text(encoding='utf-8-sig')).get('credential_pool',{})
    # Verification may read a sanitized config-backed pool mirror. Credential
    # writes still reject pools, whose rotation state belongs to Hermes.
    name=str(provider.get('name','')).strip() if provider else ''
    key=provider.get('api_key') if provider else None
    fingerprint='sha256:'+hashlib.sha256(key.encode('utf-8',errors='surrogatepass')).hexdigest()[:16] if isinstance(key,str) and key else None
    known_pools={'gfx1151-engine','custom:'+name.lower()} if name else set()
    metadata={'id','label','auth_type','priority','source','last_status','last_status_at',
              'last_error_code','last_error_reason','last_error_message','last_error_reset_at',
              'base_url','request_count','secret_fingerprint'}
    for pool_name,entries in pools.items():
        if not isinstance(entries,list):continue
        relevant=pool_name in known_pools or any(isinstance(e,dict) and str(e.get('base_url','')).rstrip('/')==d['base_url'].rstrip('/') for e in entries)
        if not relevant:continue
        for entry in entries:
            mirror=(provider is not None and pool_name in known_pools and isinstance(entry,dict)
                    and not set(entry).difference(metadata)
                    and str(entry.get('base_url','')).rstrip('/')==d['base_url'].rstrip('/')
                    and entry.get('source')=='config:'+name and entry.get('auth_type')=='api_key'
                    and fingerprint is not None and entry.get('secret_fingerprint')==fingerprint
                    and entry.get('last_status') in (None,''))
            if not mirror:raise SyncError('Hermes uses a credential pool for this address; configure it in Hermes')

def edit_text(client,x,d):
    changes=[];mid=d['model'];ctx=d['context']
    if client=='deepseek':
        _,model=deepseek_model(x,d)
        model_budget(model,ctx,changes,'contextWindow','maxTokens')
        if 'name' in model:update(model,'name',title(model['name'],ctx),changes)
    elif client=='opencode':
        provider=x['providers']['gfx1151-engine'];require_url(provider['settings']['baseURL'],d);model=provider['models'][mid]
        model_budget(model['limit'],ctx,changes,'context','output');update(model,'name',title(model['name'],ctx),changes)
    elif client=='hermes':
        provider=x['providers']['gfx1151-engine'];require_url(provider['base_url'],d);model=provider['models'][mid]
        model_budget(model,ctx,changes,'context_length')
        if provider.get('model')==mid and 'context_length' in provider:update(provider,'context_length',ctx,changes,'provider.')
    elif client=='zcode':
        provider=one([v for v in x['config']['providerConfigRules']['providerRules'] if v['providerId']=='gfx1151-engine']);require_url(provider['config']['api']['baseUrl'],d)
        model=one([v for v in x['config']['modelConfigRules']['providerModelRules'] if v['providerId']=='gfx1151-engine' and v['modelId']==mid])['config']
        update(model['properties'],'contextWindow',ctx,changes)
        out=model['optionSpecs']['maxOutputTokens'];update(out,'max',budget(ctx,out['max']),changes,'maxOutputTokens.')
    elif client=='workbuddy':
        model=one([m for m in x if m['id']==mid and m.get('url','').rstrip('/')==d['base_url'].rstrip('/')])
        model_budget(model,ctx,changes,output_key='maxOutputTokens',input_key='maxInputTokens');update(model,'name',title(model['name'],ctx),changes)
    return changes

def snapshot_db(client,db,d):
    db.row_factory=sqlite3.Row
    if client=='octop':
        providers=[dict(r) for r in db.execute('SELECT * FROM providers') if r['name']=='Qwenox' and str(r['base_url']).rstrip('/')==d['base_url'].rstrip('/')]
        row=one(providers);models=json.loads(row['models_json']);model=one([m for m in models if m['id']==d['model']])
        return {'row':row,'model':model,'models':models}
    provider=one([dict(r) for r in db.execute('SELECT * FROM model_providers') if r['name']=='Qwenox' and json.loads(r['settings_json']).get('baseUrl','').rstrip('/')==d['base_url'].rstrip('/')])
    row=one([dict(r) for r in db.execute('SELECT * FROM provider_models WHERE provider_id=? AND model_id=?',(provider['id'],d['model']))])
    snapshot={'provider':provider,'row':row}
    if d.get('sync_api_key'):
        if json.loads(provider['settings_json']).get('authKind')!='api_key':raise SyncError('Unsupported Copilot credential mode')
        snapshot['credential']=credentials.STORE.read(provider['id'])
    return snapshot

def edit_db(client,snap,d):
    changes=[];ctx=d['context']
    if client=='octop':
        m=snap['model'];model_budget(m,ctx,changes,'context_window','max_output_tokens','max_input_tokens')
        update(m,'max_tokens',m['max_output_tokens'],changes);update(m,'name',title(m['name'],ctx),changes)
    else:
        m=snap['row'];model_budget(m,ctx,changes,output_key='max_output_tokens',input_key='max_prompt_tokens');update(m,'display_name',title(m['display_name'],ctx),changes)
    return changes

def inspect(client,d,home,key=None):
    name,relative=FILES[client];path=home/relative
    public={'id':client,'name':name,'path':str(path),'changes':[],'available':False}
    try:
        if not path.is_file():raise SyncError('Client configuration not found')
        if path.is_symlink() or not path.resolve().is_relative_to(home.resolve()):raise SyncError('Configuration redirects outside the user profile')
        if client=='hermes' and d.get('sync_api_key'):check_hermes_pool(home,d)
        if path.suffix=='.db':
            with database('file:'+path.as_posix()+'?mode=ro',uri=True,timeout=3) as db:snap=snapshot_db(client,db,d)
            token=digest(snap);updated=copy.deepcopy(snap);changes=edit_db(client,updated,d);edit_auth(client,updated,d,key,changes)
            private={'original':snap,'updated':updated}
        else:
            raw=path.read_bytes();yaml=YAML();yaml.preserve_quotes=True;yaml.width=200
            data=yaml.load(raw.decode('utf-8-sig')) if path.suffix in ['.yaml','.yml'] else json.loads(raw.decode('utf-8-sig'))
            changes=edit_text(client,data,d);edit_auth(client,data,d,key,changes);token=digest(raw)
            if path.suffix in ['.yaml','.yml']:
                out=io.StringIO();yaml.dump(data,out);serialized=out.getvalue();assert yaml.load(serialized)==data
            else:serialized=json.dumps(data,ensure_ascii=False,indent=2)+'\n';assert json.loads(serialized)==data
            private={'raw':raw,'serialized':serialized}
        public.update(available=True,changes=changes,fingerprint=token,status='ready' if changes else 'current')
        return public,private
    except Exception as e:
        # Do not expose parser excerpts, row values, or credentials.
        public.update(status='unavailable',reason=str(e) if isinstance(e,SyncError) else 'Client schema could not be read safely; no changes made')
        return public,None

def preview(d,home,key=None):
    check_desired(d)
    credential_value(d,key)
    return {'desired':d,'clients':[inspect(client,d,home,key)[0] for client in FILES]+[{'id':'cursor','name':'Cursor','available':False,'status':'unsupported','changes':[],'reason':'No supported local configuration adapter; configure it inside Cursor'}]}

def apply(request,home,root,key=None):
    d=request['desired'];check_desired(d);selected=request.get('clients',[]);expected=request.get('fingerprints',{})
    credential_value(d,key)
    if not isinstance(selected,list) or not selected or len(selected)!=len(set(selected)) or any(c not in FILES for c in selected):raise SyncError('Select supported clients')
    prepared=[]
    for c in selected:
        pub,private=inspect(c,d,home,key)
        if not pub['available'] or expected.get(c)!=pub.get('fingerprint'):raise SyncError('Client configuration changed; preview again: '+FILES[c][0])
        prepared.append((c,pub,private))
    if not any(pub['changes'] for _,pub,_ in prepared):
        return {'ok':True,'results':[{'id':c,'name':pub['name'],'status':'current','changes':[]} for c,pub,_ in prepared],'backup':None}
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    backup=root/'backups'/('harness-sync-'+stamp);backup.mkdir(parents=True)
    results=[];manifest={'desired':d,'clients':[]}
    if d.get('sync_api_key'):
        protected={'applied_key':credential_value(d,key),'copilot_before':{c:private['original'].get('credential') for c,_,private in prepared if c=='copilot'}}
        (backup/'credentials.dpapi').write_bytes(credentials.protect(json.dumps(protected).encode('utf8')))
        manifest['credential_backup']='credentials.dpapi'
    def remember(client,path,target,changes):
        manifest['clients'].append({'id':client,'path':str(path),'backup':str(target.relative_to(backup)),'sha256':digest(target.read_bytes()),
                                    'fields':sorted(set(c['field'] for c in changes)),
                                    'credential_scopes':[c['scope'] for c in changes if c.get('secret')]})
        temporary=backup/'manifest.tmp'
        with temporary.open('w',encoding='utf8') as f:
            json.dump(manifest,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temporary,backup/'manifest.json')
    # Recovery instructions exist before any client is modified.
    (backup/'restore.ps1').write_text("param([Parameter(Mandatory=$true)][string]$Client)\n$ErrorActionPreference = 'Stop'\n$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent\n& (Join-Path $root 'build/qwenox-harness-sync.exe') --restore $PSScriptRoot --client $Client\nif ($LASTEXITCODE -ne 0) { throw 'Restore failed' }\n",encoding='utf-8-sig')
    (backup/'README.txt').write_text('Close the client before restoring. Run restore.ps1 -Client ID. IDs: '+', '.join(FILES)+'.\nOnly synchronized fields are restored. Other settings and sessions are retained. Credential rollback requires the same Windows user and refuses to overwrite a later credential change.\n',encoding='utf8')
    for client,pub,private in prepared:
        path=Path(pub['path']);target=backup/client/path.name;target.parent.mkdir(parents=True)
        result={'id':client,'name':pub['name'],'changes':pub['changes']}
        if not pub['changes']:result['status']='current';results.append(result);continue
        credential_written=False;credential_before=None;credential_provider=None
        try:
            if path.suffix=='.db':
                with database('file:'+path.as_posix()+'?mode=ro',uri=True,timeout=3) as s,database(target) as copy_db:s.backup(copy_db)
                remember(client,path,target,pub['changes'])
                with database(path,timeout=3) as db:
                    db.execute('BEGIN IMMEDIATE');current=snapshot_db(client,db,d)
                    if digest(current)!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                    edit_db(client,current,d);edit_auth(client,current,d,key,[])
                    model_changed=any(not c.get('secret') for c in pub['changes'])
                    if client=='octop':
                        if model_changed:db.execute('UPDATE providers SET models_json=? WHERE id=?',(json.dumps(current['models'],ensure_ascii=False,separators=(',',':')),current['row']['id']))
                        if current['row']['api_key']!=private['original']['row']['api_key']:
                            db.execute('UPDATE providers SET api_key=? WHERE id=?',(current['row']['api_key'],current['row']['id']))
                    else:
                        if d.get('sync_api_key'):
                            credential_provider=current['provider']['id'];credential_before=private['original']['credential']
                            if credential_before!=current['credential']:
                                if credentials.STORE.read(credential_provider)!=credential_before:raise SyncError('Client credential changed; preview again')
                                credentials.STORE.write(credential_provider,current['credential']);credential_written=True
                        if model_changed:
                            m=current['row'];db.execute('UPDATE provider_models SET max_prompt_tokens=?,max_output_tokens=?,display_name=? WHERE id=?',(m['max_prompt_tokens'],m['max_output_tokens'],m['display_name'],m['id']))
                    if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise SyncError('Database integrity check failed')
            else:
                if digest(path.read_bytes())!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                target.write_bytes(private['raw']);shutil.copystat(path,target)
                remember(client,path,target,pub['changes'])
                fd,tmp=tempfile.mkstemp(prefix=path.name+'.qwenox-',dir=path.parent)
                try:
                    with os.fdopen(fd,'w',encoding='utf8',newline='') as f:f.write(private['serialized']);f.flush();os.fsync(f.fileno())
                    shutil.copymode(path,tmp)
                    if digest(path.read_bytes())!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                    os.replace(tmp,path)
                finally:
                    if os.path.exists(tmp):os.unlink(tmp)
            result['status']='updated'
        except (OSError,sqlite3.Error,SyncError,credentials.CredentialError):
            if credential_written:
                try:
                    if credentials.STORE.read(credential_provider)==credential_value(d,key):credentials.STORE.write(credential_provider,credential_before)
                except Exception:result['credential_recovery_required']=True
            result.update(status='failed',reason='Could not safely write this client; close it and preview again')
        results.append(result)
    return {'ok':all(r['status'] in ['updated','current'] for r in results),'results':results,'backup':str(backup),'restart_clients':True}

def restore(backup,client,home):
    if client not in FILES:raise SyncError('Unknown client')
    manifest=json.loads((backup/'manifest.json').read_text(encoding='utf8'))
    entry=one([e for e in manifest['clients'] if e['id']==client]);source=backup/entry['backup'];target=home/FILES[client][1]
    if target.resolve()!=Path(entry['path']).resolve() or not source.resolve().is_relative_to(backup.resolve()) or digest(source.read_bytes())!=entry['sha256']:raise SyncError('Backup identity or checksum mismatch')
    desired=manifest['desired']
    restore_capacity=any(field!='api_key' for field in entry.get('fields',['capacity']))
    restore_secret=desired.get('sync_api_key') and 'api_key' in entry.get('fields',[])
    auth_backup=None
    if restore_secret:
        protected=backup/manifest['credential_backup']
        if not protected.resolve().is_relative_to(backup.resolve()):raise SyncError('Invalid credential backup path')
        auth_backup=json.loads(credentials.protect(protected.read_bytes(),decrypt=True))

    def restore_auth(current,original):
        if auth_backup is None:return
        old={label:(obj,field,prefix) for obj,field,prefix,label in auth_targets(client,original,desired) if label in entry['credential_scopes']}
        for obj,field,prefix,label in auth_targets(client,current,desired):
            if label not in old:continue
            if obj.get(field)!=prefix+auth_backup['applied_key']:
                raise SyncError('Credential changed after synchronization; refusing to overwrite it')
            source,source_field,_=old.pop(label)
            if source_field in source:obj[field]=source[source_field]
            else:obj.pop(field,None)
        if old:raise SyncError('Credential target is missing; refusing partial restore')
    if target.suffix!='.db':
        yaml=YAML();yaml.preserve_quotes=True;yaml.width=200
        parse=(lambda p:yaml.load(p.read_text(encoding='utf-8-sig'))) if target.suffix in ['.yaml','.yml'] else (lambda p:json.loads(p.read_text(encoding='utf-8-sig')))
        original=parse(source);current=parse(target);mid=desired['model'];restore_auth(current,original)
        def select(document):
            if client=='deepseek':
                _,model=deepseek_model(document,desired)
                return [(model,['contextWindow','maxTokens','name'])]
            if client=='opencode':
                p=document['providers']['gfx1151-engine'];require_url(p['settings']['baseURL'],desired);m=p['models'][mid];return [(m['limit'],['context','output']),(m,['name'])]
            if client=='hermes':
                p=document['providers']['gfx1151-engine'];require_url(p['base_url'],desired);return [(p['models'][mid],['context_length'])]
            if client=='zcode':
                p=one([v for v in document['config']['providerConfigRules']['providerRules'] if v['providerId']=='gfx1151-engine']);require_url(p['config']['api']['baseUrl'],desired)
                m=one([v for v in document['config']['modelConfigRules']['providerModelRules'] if v['providerId']=='gfx1151-engine' and v['modelId']==mid])['config'];return [(m['properties'],['contextWindow']),(m['optionSpecs']['maxOutputTokens'],['max'])]
            m=one([m for m in document if m['id']==mid and m.get('url','').rstrip('/')==desired['base_url'].rstrip('/')]);return [(m,['maxInputTokens','maxOutputTokens','name'])]
        if restore_capacity:
            for (dst,keys),(src,_) in zip(select(current),select(original)):
                for key in keys:
                    if key in src:dst[key]=src[key]
        if client=='hermes' and restore_capacity:
            old=original['providers']['gfx1151-engine'];new=current['providers']['gfx1151-engine']
            if old.get('model')==new.get('model')==mid and 'context_length' in old:new['context_length']=old['context_length']
        if target.suffix in ['.yml','.yaml']:
            buffer=io.StringIO();yaml.dump(current,buffer);text=buffer.getvalue()
        else:text=json.dumps(current,ensure_ascii=False,indent=2)+'\n'
        fd,tmp=tempfile.mkstemp(prefix=target.name+'.qwenox-restore-',dir=target.parent)
        try:
            with os.fdopen(fd,'w',encoding='utf8',newline='') as f:f.write(text);f.flush();os.fsync(f.fileno())
            shutil.copymode(target,tmp);os.replace(tmp,target)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        return
    with database('file:'+source.as_posix()+'?mode=ro',uri=True) as db:original=snapshot_db(client,db,{**desired,'sync_api_key':False})
    if client=='copilot' and auth_backup is not None:original['credential']=auth_backup['copilot_before']['copilot']
    credential_written=False
    try:
        with database(target,timeout=3) as db:
            db.execute('BEGIN IMMEDIATE');current=snapshot_db(client,db,desired);restore_auth(current,original)
            if client=='octop':
                if restore_capacity:
                    for key in ['context_window','max_input_tokens','max_output_tokens','max_tokens','name']:current['model'][key]=original['model'][key]
                    db.execute('UPDATE providers SET models_json=? WHERE id=?',(json.dumps(current['models'],ensure_ascii=False,separators=(',',':')),current['row']['id']))
                if restore_secret:db.execute('UPDATE providers SET api_key=? WHERE id=?',(current['row']['api_key'],current['row']['id']))
            else:
                if auth_backup is not None:
                    credentials.STORE.write(current['provider']['id'],current['credential']);credential_written=True
                if restore_capacity:
                    m=original['row'];db.execute('UPDATE provider_models SET max_prompt_tokens=?,max_output_tokens=?,display_name=? WHERE id=?',(m['max_prompt_tokens'],m['max_output_tokens'],m['display_name'],current['row']['id']))
            if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise SyncError('Database integrity check failed')
    except Exception:
        if credential_written:credentials.STORE.write(current['provider']['id'],auth_backup['applied_key'])
        raise


def client_connections(client,d,home):
    path=home/FILES[client][1]
    if path.is_symlink() or not path.resolve().is_relative_to(home.resolve()):raise SyncError('Invalid client configuration path')
    if path.suffix=='.db':
        with database('file:'+path.as_posix()+'?mode=ro',uri=True) as db:x=snapshot_db(client,db,{**d,'sync_api_key':True})
    else:
        raw=path.read_text(encoding='utf-8-sig');x=YAML().load(raw) if path.suffix in ['.yaml','.yml'] else json.loads(raw)
    if client=='hermes':check_hermes_pool(home,d,x['providers']['gfx1151-engine'])
    connections=[]
    for obj,field,prefix,label in auth_targets(client,x,d):
        value=obj.get(field)
        if not isinstance(value,str) or not value:raise SyncError('Client credential is missing')
        auth=value if prefix else 'Bearer '+value
        connections.append((label,{'Authorization':auth}))
    return connections


def verify(request,home):
    d=request['desired'];check_desired(d);selected=request.get('clients',[])
    if not selected or len(set(selected))!=len(selected) or any(c not in FILES for c in selected):raise SyncError('Select supported clients')
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    results=[];deadline=time.monotonic()+85
    for client in selected:
        item={'id':client,'name':FILES[client][0],'status':'failed'}
        try:
            connections=client_connections(client,d,home)
            for _,headers in connections:
                timeout=min(10,deadline-time.monotonic())
                if timeout<=0:raise TimeoutError()
                with opener.open(urllib.request.Request(d['base_url']+'/models',headers=headers),timeout=timeout) as response:
                    models=json.load(response)
                if d['model'] not in [m.get('id') for m in models.get('data',[])]:raise SyncError('Running model does not match the saved profile')
            payload={'model':d['model'],'messages':[{'role':'user','content':'Reply with exactly QWENOX_OK.'}],
                     'max_tokens':32,'temperature':0,'enable_thinking':False,'stream':False}
            timeout=min(25,deadline-time.monotonic())
            if timeout<=0:raise TimeoutError()
            headers={**connections[0][1],'Content-Type':'application/json'}
            with opener.open(urllib.request.Request(d['base_url']+'/chat/completions',data=json.dumps(payload).encode(),headers=headers),timeout=timeout) as response:
                completion=json.load(response)
            content=completion.get('choices',[{}])[0].get('message',{}).get('content')
            if not isinstance(content,str) or not content.strip():raise SyncError('API response has no generated text')
            item.update(status='verified',credential_entries=len(connections),models_http=200,chat_http=200,model=d['model'])
        except urllib.error.HTTPError as error:item.update(http_status=error.code,reason='Authentication failed' if error.code in [401,403] else 'API request failed')
        except Exception:item['reason']='Connection could not be verified; check the running service and client configuration'
        results.append(item)
    return {'ok':all(r['status']=='verified' for r in results),'results':results,'scope':'Requests made using saved client credentials; not a GUI Agent session'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request');parser.add_argument('--result');parser.add_argument('--root');parser.add_argument('--restore');parser.add_argument('--client');args=parser.parse_args()
    if args.restore:
        try:restore(Path(args.restore),args.client,Path.home());print('Restored',args.client)
        except Exception:raise SystemExit('Restore failed; close the client and verify the backup')
        return
    if not all([args.request,args.result,args.root]):parser.error('--request, --result and --root are required')
    try:
        request=json.loads(Path(args.request).read_text(encoding='utf8'));home=Path.home();root=Path(args.root).resolve()
        key=os.environ.pop('QWENOX_SYNC_API_KEY',None)
        if request['operation']=='preview':result=preview(request['desired'],home,key)
        elif request['operation']=='apply':result=apply(request,home,root,key)
        elif request['operation']=='verify':result=verify(request,home)
        else:raise SyncError('Unsupported operation')
    except Exception as e:result={'error':str(e) if isinstance(e,SyncError) else 'Synchronization could not complete; inspect results and backups before retrying'}
    Path(args.result).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
