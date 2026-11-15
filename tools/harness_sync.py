"""Local, preview-first capacity synchronization. No network or credential writes.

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
import uuid
from contextlib import contextmanager
from ruamel.yaml import YAML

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
    return re.sub(r' · \d+[KM]$', ' · '+str(ctx//1024)+'K',name) if isinstance(name,str) else name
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
def check_desired(d):
    if not isinstance(d,dict) or not isinstance(d.get('model'),str) or not re.fullmatch(r'[A-Za-z0-9_.:/-]{1,128}',d['model']):raise SyncError('Invalid model ID')
    if type(d.get('context')) is not int or not 1024<=d['context']<=524288:raise SyncError('Invalid context capacity')
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):\d{1,5}/v1',d.get('base_url','')):raise SyncError('Only a local API can be synchronized')

def edit_text(client,x,d):
    changes=[];mid=d['model'];ctx=d['context']
    if client=='deepseek':
        entry=one([v for v in x if v.get('name')=='@deepseek-ai/dsh-llm-pi-ai' or v.get('id')=='llm-pi-ai'])
        provider=entry['config']['providers']['gfx1151-engine'];require_url(provider['baseURL'],d)
        model=one([m for m in provider['models'] if m['id']==mid]);model_budget(model,ctx,changes,'contextWindow','maxTokens')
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
    return {'provider':provider,'row':row}

def edit_db(client,snap,d):
    changes=[];ctx=d['context']
    if client=='octop':
        m=snap['model'];model_budget(m,ctx,changes,'context_window','max_output_tokens','max_input_tokens')
        update(m,'max_tokens',m['max_output_tokens'],changes);update(m,'name',title(m['name'],ctx),changes)
    else:
        m=snap['row'];model_budget(m,ctx,changes,output_key='max_output_tokens',input_key='max_prompt_tokens');update(m,'display_name',title(m['display_name'],ctx),changes)
    return changes

def inspect(client,d,home):
    name,relative=FILES[client];path=home/relative
    public={'id':client,'name':name,'path':str(path),'changes':[],'available':False}
    try:
        if not path.is_file():raise SyncError('Client configuration not found')
        if path.is_symlink() or not path.resolve().is_relative_to(home.resolve()):raise SyncError('Configuration redirects outside the user profile')
        if path.suffix=='.db':
            with database('file:'+path.as_posix()+'?mode=ro',uri=True,timeout=3) as db:snap=snapshot_db(client,db,d)
            token=digest(snap);updated=copy.deepcopy(snap);changes=edit_db(client,updated,d)
            private={'original':snap,'updated':updated}
        else:
            raw=path.read_bytes();yaml=YAML();yaml.preserve_quotes=True;yaml.width=200
            data=yaml.load(raw.decode('utf-8-sig')) if path.suffix in ['.yaml','.yml'] else json.loads(raw.decode('utf-8-sig'))
            changes=edit_text(client,data,d);token=digest(raw)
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

def preview(d,home):
    check_desired(d)
    return {'desired':d,'clients':[inspect(client,d,home)[0] for client in FILES]+[{'id':'cursor','name':'Cursor','available':False,'status':'unsupported','changes':[],'reason':'No supported local context metadata adapter; configure it inside Cursor'}]}

def apply(request,home,root):
    d=request['desired'];check_desired(d);selected=request.get('clients',[]);expected=request.get('fingerprints',{})
    if not isinstance(selected,list) or not selected or len(selected)!=len(set(selected)) or any(c not in FILES for c in selected):raise SyncError('Select supported clients')
    prepared=[]
    for c in selected:
        pub,private=inspect(c,d,home)
        if not pub['available'] or expected.get(c)!=pub.get('fingerprint'):raise SyncError('Client configuration changed; preview again: '+FILES[c][0])
        prepared.append((c,pub,private))
    if not any(pub['changes'] for _,pub,_ in prepared):
        return {'ok':True,'results':[{'id':c,'name':pub['name'],'status':'current','changes':[]} for c,pub,_ in prepared],'backup':None}
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    backup=root/'backups'/('harness-sync-'+stamp);backup.mkdir(parents=True)
    results=[];manifest={'desired':d,'clients':[]}
    def remember(client,path,target):
        manifest['clients'].append({'id':client,'path':str(path),'backup':str(target.relative_to(backup)),'sha256':digest(target.read_bytes())})
        temporary=backup/'manifest.tmp'
        with temporary.open('w',encoding='utf8') as f:
            json.dump(manifest,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temporary,backup/'manifest.json')
    # Recovery instructions exist before any client is modified.
    (backup/'restore.ps1').write_text("param([Parameter(Mandatory=$true)][string]$Client)\n$ErrorActionPreference = 'Stop'\n$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent\n& (Join-Path $root 'build/qwenox-harness-sync.exe') --restore $PSScriptRoot --client $Client\nif ($LASTEXITCODE -ne 0) { throw 'Restore failed' }\n",encoding='utf-8-sig')
    (backup/'README.txt').write_text('Close the client before restoring. Run restore.ps1 -Client ID. IDs: '+', '.join(FILES)+'.\nRestoration only updates synchronized model fields; unrelated settings, sessions and credentials are retained.\n',encoding='utf8')
    for client,pub,private in prepared:
        path=Path(pub['path']);target=backup/client/path.name;target.parent.mkdir(parents=True)
        result={'id':client,'name':pub['name'],'changes':pub['changes']}
        if not pub['changes']:result['status']='current';results.append(result);continue
        try:
            if path.suffix=='.db':
                with database('file:'+path.as_posix()+'?mode=ro',uri=True,timeout=3) as s,database(target) as copy_db:s.backup(copy_db)
                remember(client,path,target)
                with database(path,timeout=3) as db:
                    db.execute('BEGIN IMMEDIATE');current=snapshot_db(client,db,d)
                    if digest(current)!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                    edit_db(client,current,d)
                    if client=='octop':
                        db.execute('UPDATE providers SET models_json=? WHERE id=?',(json.dumps(current['models'],ensure_ascii=False,separators=(',',':')),current['row']['id']))
                    else:
                        m=current['row'];db.execute('UPDATE provider_models SET max_prompt_tokens=?,max_output_tokens=?,display_name=? WHERE id=?',(m['max_prompt_tokens'],m['max_output_tokens'],m['display_name'],m['id']))
                    if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise SyncError('Database integrity check failed')
            else:
                if digest(path.read_bytes())!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                target.write_bytes(private['raw']);shutil.copystat(path,target)
                remember(client,path,target)
                fd,tmp=tempfile.mkstemp(prefix=path.name+'.qwenox-',dir=path.parent)
                try:
                    with os.fdopen(fd,'w',encoding='utf8',newline='') as f:f.write(private['serialized']);f.flush();os.fsync(f.fileno())
                    shutil.copymode(path,tmp)
                    if digest(path.read_bytes())!=pub['fingerprint']:raise SyncError('Client changed; preview again')
                    os.replace(tmp,path)
                finally:
                    if os.path.exists(tmp):os.unlink(tmp)
            result['status']='updated'
        except (OSError,sqlite3.Error,SyncError):result.update(status='failed',reason='Could not safely write this client; close it and preview again')
        results.append(result)
    return {'ok':all(r['status'] in ['updated','current'] for r in results),'results':results,'backup':str(backup),'restart_clients':True}

def restore(backup,client,home):
    if client not in FILES:raise SyncError('Unknown client')
    manifest=json.loads((backup/'manifest.json').read_text(encoding='utf8'))
    entry=one([e for e in manifest['clients'] if e['id']==client]);source=backup/entry['backup'];target=home/FILES[client][1]
    if target.resolve()!=Path(entry['path']).resolve() or not source.resolve().is_relative_to(backup.resolve()) or digest(source.read_bytes())!=entry['sha256']:raise SyncError('Backup identity or checksum mismatch')
    desired=manifest['desired']
    if target.suffix!='.db':
        yaml=YAML();yaml.preserve_quotes=True;yaml.width=200
        parse=(lambda p:yaml.load(p.read_text(encoding='utf-8-sig'))) if target.suffix in ['.yaml','.yml'] else (lambda p:json.loads(p.read_text(encoding='utf-8-sig')))
        original=parse(source);current=parse(target);mid=desired['model']
        def select(document):
            if client=='deepseek':
                p=one([v for v in document if v.get('name')=='@deepseek-ai/dsh-llm-pi-ai' or v.get('id')=='llm-pi-ai'])['config']['providers']['gfx1151-engine'];require_url(p['baseURL'],desired)
                return [(one([m for m in p['models'] if m['id']==mid]),['contextWindow','maxTokens','name'])]
            if client=='opencode':
                p=document['providers']['gfx1151-engine'];require_url(p['settings']['baseURL'],desired);m=p['models'][mid];return [(m['limit'],['context','output']),(m,['name'])]
            if client=='hermes':
                p=document['providers']['gfx1151-engine'];require_url(p['base_url'],desired);return [(p['models'][mid],['context_length'])]
            if client=='zcode':
                p=one([v for v in document['config']['providerConfigRules']['providerRules'] if v['providerId']=='gfx1151-engine']);require_url(p['config']['api']['baseUrl'],desired)
                m=one([v for v in document['config']['modelConfigRules']['providerModelRules'] if v['providerId']=='gfx1151-engine' and v['modelId']==mid])['config'];return [(m['properties'],['contextWindow']),(m['optionSpecs']['maxOutputTokens'],['max'])]
            m=one([m for m in document if m['id']==mid and m.get('url','').rstrip('/')==desired['base_url'].rstrip('/')]);return [(m,['maxInputTokens','maxOutputTokens','name'])]
        for (dst,keys),(src,_) in zip(select(current),select(original)):
            for key in keys:
                if key in src:dst[key]=src[key]
        if client=='hermes':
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
    with database('file:'+source.as_posix()+'?mode=ro',uri=True) as db:original=snapshot_db(client,db,desired)
    with database(target,timeout=3) as db:
        db.execute('BEGIN IMMEDIATE');current=snapshot_db(client,db,desired)
        if client=='octop':
            for key in ['context_window','max_input_tokens','max_output_tokens','max_tokens','name']:current['model'][key]=original['model'][key]
            db.execute('UPDATE providers SET models_json=? WHERE id=?',(json.dumps(current['models'],ensure_ascii=False,separators=(',',':')),current['row']['id']))
        else:
            m=original['row'];db.execute('UPDATE provider_models SET max_prompt_tokens=?,max_output_tokens=?,display_name=? WHERE id=?',(m['max_prompt_tokens'],m['max_output_tokens'],m['display_name'],current['row']['id']))
        if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise SyncError('Database integrity check failed')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request');parser.add_argument('--result');parser.add_argument('--root');parser.add_argument('--restore');parser.add_argument('--client');args=parser.parse_args()
    if args.restore:
        try:restore(Path(args.restore),args.client,Path.home());print('Restored',args.client)
        except Exception:raise SystemExit('Restore failed; close the client and verify the backup')
        return
    if not all([args.request,args.result,args.root]):parser.error('--request, --result and --root are required')
    try:
        request=json.loads(Path(args.request).read_text(encoding='utf8'));home=Path.home();root=Path(args.root).resolve()
        if request['operation']=='preview':result=preview(request['desired'],home)
        elif request['operation']=='apply':result=apply(request,home,root)
        else:raise SyncError('Unsupported operation')
    except Exception as e:result={'error':str(e) if isinstance(e,SyncError) else 'Synchronization could not complete; no credentials were changed'}
    Path(args.result).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
