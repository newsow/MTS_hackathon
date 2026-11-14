"""Single GPU training; immutable, checksummed, resumable snapshots every N updates."""
import argparse
import json
import math
import os
import random
import shutil
import time
import gc
from pathlib import Path
from .common import digest, read_json, write_json, journal, rows, file_manifest, verify, sync_dir
from .protocol import encode, prefix, parse, metrics
from .official import selection
from .progress import progress


def rng_state():
    import numpy as np
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(s):
    import numpy as np
    import torch
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if s['cuda']:torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def sample_window(n, cursor, batch, seed):
    epoch,offset=cursor; ids=[]
    while len(ids)<batch:
        order=list(range(n));random.Random(seed+epoch).shuffle(order)
        take=min(batch-len(ids),n-offset);ids.extend(order[offset:offset+take]);offset+=take
        if offset==n:epoch+=1;offset=0
    return ids,(epoch,offset)


def batch_loss(model, examples, pad, effective_batch, device, amp):
    import torch
    width=max(len(e['input_ids']) for e in examples)
    ids=torch.full((len(examples),width),pad,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,e in enumerate(examples):
        ids[i,-len(e['input_ids']):]=torch.tensor(e['input_ids'],device=device);mask[i,-len(e['input_ids']):]=1
    counts=[len(e['input_ids'])-e['response_start'] for e in examples];tail=max(counts)+1
    with torch.autocast(device.type,dtype=torch.float16,enabled=amp):
        logits=model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp(min=0),
                     use_cache=False,logits_to_keep=tail).logits
    total=0
    for i,(e,n) in enumerate(zip(examples,counts)):
        loss=torch.nn.functional.cross_entropy(logits[i,tail-n-1:tail-1].float(),ids[i,-n:])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite forward loss: '+e['call_id'])
        total=total+e['weight']*loss/effective_batch
    return total


def microbatches(indices, examples, max_batch, budget):
    current=[]
    for i in sorted(indices,key=lambda k:len(examples[k]['input_ids']),reverse=True):
        if current and (len(current)>=max_batch or (len(current)+1)*len(examples[current[0]]['input_ids'])>budget):
            yield current;current=[]
        current.append(i)
    if current:yield current


def optimizer_for(model,cfg):
    import torch
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if cfg['optimizer']=='loraplus':
        a=[p for n,p in named if 'lora_A' in n];b=[p for n,p in named if 'lora_B' in n]
        if len(a)+len(b)!=len(named) or not a or not b:raise ValueError('Unexpected LoRA+ groups')
        groups=[{'params':a,'lr':cfg['lr']/4},{'params':b,'lr':cfg['lr']}]
    else:groups=[{'params':[p for _,p in named],'lr':cfg['lr']}]
    if cfg['optimizer']=='radam':
        opt=torch.optim.RAdam(groups,weight_decay=.01,decoupled_weight_decay=True,foreach=False)
    elif cfg['optimizer']=='adafactor':
        from transformers.optimization import Adafactor
        opt=Adafactor(groups,lr=cfg['lr'],scale_parameter=False,relative_step=False,warmup_init=False,
                      beta1=None,clip_threshold=1.0,weight_decay=.01)
    else:opt=torch.optim.AdamW(groups,weight_decay=.01,foreach=False)
    return opt,[g['lr'] for g in opt.param_groups]


def save_checkpoint(out,step,model,opt,scaler,cursor,cfg,signature,best):
    import torch
    write_json(out/'progress.json',{'phase':'checkpoint','step':step})
    if shutil.disk_usage(out).free<12*1024**3:raise OSError('Checkpoint disk reserve <12GiB')
    target=out/f'checkpoint-{step:06d}'
    if target.exists():verify(target);return target
    temp=out/f'.checkpoint-{step:06d}-{os.getpid()}.tmp'
    if temp.exists():raise FileExistsError(temp)
    temp.mkdir()
    model.save_pretrained(temp/'model',safe_serialization=True)
    torch.save({'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'rng':rng_state(),
                'step':step,'cursor':cursor,'best':best,'signature':signature,
                'scheduler':{'kind':'external_cosine','step':step,'total':cfg['steps'],'warmup':cfg['warmup']}},temp/'resume.pt')
    write_json(temp/'config.json',cfg)
    for p in progress(list(temp.rglob('*')),desc=f"{cfg['id']} save {step}",unit='file'):
        if p.is_file():
            with p.open('r+b') as f:os.fsync(f.fileno())
    write_json(temp/'manifest.json',{'step':step,'signature':signature,'files':file_manifest(temp)})
    os.replace(temp,target);sync_dir(out)
    verify(target)
    write_json(out/'latest.json',{'checkpoint':target.name,'step':step})
    journal(out/'events.jsonl',{'event':'checkpoint_committed','step':step,'time':time.time()})
    return target


def evaluate(model,tok,data,cfg,out,step,label,device):
    import torch
    folder=out/'evaluations'/f'{label}-{step:06d}';folder.mkdir(parents=True,exist_ok=True)
    was_training=model.training;oldcache=model.config.use_cache
    model.eval();model.config.use_cache=True
    texts=[];records=[];batch_times=[];batch_tokens=[]
    # Unique attempt journal; a crash never destroys an earlier partial trace.
    trace=folder/f'traces-{time.time_ns()}.jsonl'
    try:
        for start in progress(range(0,len(data),cfg.get('gen_batch',4)),desc=f"{cfg['id']} {label} step {step}",unit='batch'):
            write_json(out/'progress.json',{'phase':label,'step':step,'completed_calls':start,'total_calls':len(data)})
            batch=data[start:start+cfg.get('gen_batch',4)]
            ps=[prefix(tok,r) for r in batch];width=max(map(len,ps))
            if width+cfg['max_new_tokens']>model.config.max_position_embeddings:
                raise ValueError('Inference input exceeds native context; no truncation')
            ids=torch.full((len(batch),width),tok.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids)
            for i,p in enumerate(ps):ids[i,-len(p):]=torch.tensor(p,device=device);mask[i,-len(p):]=1
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter()
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                result=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,num_beams=1,
                    max_new_tokens=cfg['max_new_tokens'],eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,
                    use_cache=True,temperature=None,top_p=None,top_k=None)
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            batch_times.append(elapsed)
            produced=0
            for i,row in enumerate(batch):
                tokens=result[i,width:].tolist()
                if tok.eos_token_id in tokens:tokens=tokens[:tokens.index(tok.eos_token_id)+1]
                produced+=len(tokens)
                text=tok.decode(tokens,skip_special_tokens=True).strip()
                pred,errors=parse(text,row)
                record={'run_id':cfg['id'],'checkpoint_step':step,'split':label,'call_id':row['call_id'],
                        'input_prompt':row['prompt'],'input_token_ids':ps[i],'raw_output':text,
                        'generated_token_ids':tokens,'parsed_facts':pred,'parse_errors':errors,
                        'hit_token_limit':len(tokens)>=cfg['max_new_tokens'],'batch_seconds':elapsed,
                        'batch_size':len(batch),'timestamp':time.time()}
                journal(trace,record);records.append(record);texts.append(text)
            batch_tokens.append(produced)
        score=metrics(data,texts)
        write_json(out/'progress.json',{'phase':label+'_scoring','step':step,'completed_calls':len(data),'total_calls':len(data)})
        if cfg.get('official_root'):
            from .official import score as official_score
            score['official_v2_1']=official_score(cfg['official_root'],label,data,texts,folder)
        score['generation']={'seconds':sum(batch_times),'tokens':sum(batch_tokens),
            'tokens_per_second':sum(batch_tokens)/sum(batch_times) if sum(batch_times) else 0,
            'calls_per_second':len(data)/sum(batch_times) if sum(batch_times) else 0,
            'batch_seconds':batch_times,'batch_sizes':[cfg.get('gen_batch',4)]*(len(batch_times)-1)+[len(batch)],
            'note':'generation throughput; batch times are NOT per-call latency; no isolated speed benchmark',
            'hit_token_limit':sum(r['hit_token_limit'] for r in records)}
        write_json(folder/'metrics.json',score)
        write_json(folder/'complete.json',{'trace_file':trace.name,'sha256':digest(trace),'calls':len(records),
                                         'call_ids':[r['call_id'] for r in records]})
        return score
    finally:model.config.use_cache=oldcache;model.train(was_training)


def run(cfg,root,device_name='cuda',stop_after=None):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model,PeftModel
    torch.set_num_threads(6)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg['seed'])
    device=torch.device(device_name)
    if device.type=='cuda' and torch.cuda.device_count()!=1:raise ValueError('Expose exactly one GPU')
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(cfg.get('vram_fraction',.88))
    root=Path(root);out=root/'runs'/cfg['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'status.json').exists() and read_json(out/'status.json')['status']=='COMPLETE':return
    signature={'config':cfg,'data':{k:digest(root/cfg[k]) for k in ('train','dev','val')},
               'code':{str(p.relative_to(Path(__file__).parent)):digest(p) for p in list(Path(__file__).parent.glob('*.py'))+list((Path(__file__).parent/'vendor').glob('*.py'))}}
    if cfg.get('official_root'):
        signature['official_inputs']=file_manifest(Path(cfg['official_root'])/'inputs/official')
        signature['base_manifest_sha256']=digest(Path(cfg['official_root'])/'models.json')
        signature['initial_adapter_manifest_sha256']=digest(Path(cfg['official_root'])/'initial_adapter_manifest.json')
    if (out/'signature.json').exists() and read_json(out/'signature.json')!=signature:
        raise ValueError('Existing run has different code/config/data')
    write_json(out/'signature.json',signature)
    write_json(out/'status.json',{'status':'RUNNING','pid':os.getpid(),'started':time.time()})
    train,dev,val=[rows(root/cfg[k]) for k in ('train','dev','val')]
    for a,b in ((train,dev),(train,val),(dev,val)):
        if {r['call_id'].split(':call')[0] for r in a}&{r['call_id'].split(':call')[0] for r in b}:raise ValueError('Account overlap')
    for row in train+dev+val:
        if row['weight'] not in (.3,1.0):raise ValueError('Unexpected weight')
        _,err=parse(row['target'],row)
        if err:raise ValueError(f"Invalid target {row['call_id']}: {err}")
    source=cfg['model_path'];tok=AutoTokenizer.from_pretrained(source,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.save_pretrained(out/'tokenizer')
    examples=[encode(tok,r,cfg['max_length']) for r in progress(train,desc=f"{cfg['id']} tokenize",unit='call')]
    write_json(out/'data_audit.json',{'calls':len(train),'facts':sum(len(json.loads(r['target'])) for r in train),
        'max_tokens':max(len(e['input_ids']) for e in examples),'synthetic_calls':sum(r['call_id'].startswith('state_syn') for r in train),
        'input_manifest':signature['data'],'target_truncations':0,'dropped_examples':0})
    resume=None;step=0;cursor=(0,0);best={'score':-1,'step':None}
    if (out/'latest.json').exists():
        resume=out/read_json(out/'latest.json')['checkpoint'];verify(resume)
    committed=sorted(out.glob('checkpoint-*/manifest.json'))
    if committed:
        newest=committed[-1].parent
        if resume is None or newest.name>resume.name:verify(newest);resume=newest
    dtype=torch.float32 if cfg['method']=='full' or device.type=='cpu' else torch.float16
    base_path=str(resume/'model') if resume and cfg['method']=='full' else source
    model=AutoModelForCausalLM.from_pretrained(base_path,torch_dtype=dtype,attn_implementation='sdpa',trust_remote_code=False)
    if cfg['method']=='lora':
        adapter=str(resume/'model') if resume else cfg.get('initial_adapter')
        if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=True)
        else:model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=64,lora_alpha=128,lora_dropout=.05,
             target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],bias='none'))
    model.to(device);model.config.use_cache=False
    if cfg['checkpointing']:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    opt,base_lrs=optimizer_for(model,cfg);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    if resume:
        state=torch.load(resume/'resume.pt',map_location='cpu',weights_only=False)
        if state['signature']!=signature:raise ValueError('Resume signature mismatch')
        opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        step=state['step'];cursor=state['cursor'];best=state['best'];restore_rng(state['rng'])
        if (out/'best.json').exists():best=read_json(out/'best.json')
        journal(out/'events.jsonl',{'event':'resumed','step':step,'checkpoint':str(resume),'time':time.time()})
    write_json(out/'parameters.json',{'total':sum(p.numel() for p in model.parameters()),
        'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'optimizer':cfg['optimizer'],'base_lrs':base_lrs,'device':str(device)})
    started=time.perf_counter();params=[p for p in model.parameters() if p.requires_grad];runtime_microbatch=cfg['microbatch']
    # On resume, finish an interrupted evaluation before advancing past its checkpoint.
    if step and (step%cfg['eval_every']==0 or step==cfg['steps']):
        folder=out/'evaluations'/f'dev-{step:06d}'
        score=read_json(folder/'metrics.json') if (folder/'complete.json').exists() else evaluate(model,tok,dev,cfg,out,step,'dev',device)
        if selection(score)>best['score']:best={'score':selection(score),'step':step};write_json(out/'best.json',best)
    train_bar=progress(total=cfg['steps'],initial=step,desc=f"{cfg['id']} train",unit='update')
    while step<cfg['steps']:
        indices,next_cursor=sample_window(len(examples),cursor,cfg['batch'],cfg['seed'])
        factor=(step+1)/cfg['warmup'] if step<cfg['warmup'] else .5*(1+math.cos(math.pi*(step-cfg['warmup'])/max(1,cfg['steps']-cfg['warmup'])))
        for group,lr in zip(opt.param_groups,base_lrs):group['lr']=lr*factor
        before=rng_state();succeeded=False;retry=0;max_batch=runtime_microbatch
        while not succeeded:
            restore_rng(before);opt.zero_grad(set_to_none=True);model.train();total_loss=0.;t=time.perf_counter()
            optimizer_started=False
            try:
                for chunk in microbatches(indices,examples,max_batch,cfg['token_budget']):
                    loss=batch_loss(model,[examples[i] for i in chunk],tok.pad_token_id,len(indices),device,device.type=='cuda')
                    scaler.scale(loss).backward();total_loss+=loss.detach().item()
                optimizer_started=True  # From unscale onward, retry requires a clean process/scaler.
                scaler.unscale_(opt)
                norm=torch.nn.utils.clip_grad_norm_(params,float('inf') if cfg['optimizer']=='adafactor' else 1.0)
                finite=bool(torch.isfinite(norm))
                if not finite and device.type=='cpu':raise FloatingPointError('Nonfinite CPU gradients')
                optimizer_started=True
                scaler.step(opt);scaler.update()
                if not finite:
                    journal(out/'events.jsonl',{'event':'overflow_retry','step':step,'attempt':retry})
                    retry+=1
                    if retry>=5 or device.type!='cuda':raise FloatingPointError('Repeated gradient overflow')
                    continue
                succeeded=True
            except torch.cuda.OutOfMemoryError:
                if optimizer_started:raise  # An interrupted optimizer may have changed some parameters.
                if 'loss' in locals():del loss
                gc.collect()
                opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                if max_batch==1 and cfg['checkpointing']:raise
                max_batch=runtime_microbatch=1;model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                retry+=1
                if retry>2:raise
                journal(out/'events.jsonl',{'event':'oom_retry','step':step})
        step+=1;cursor=next_cursor
        log={'step':step,'cursor':cursor,'loss':total_loss,'grad_norm':float(norm),
             'lrs':[g['lr'] for g in opt.param_groups],'batch_ids':[examples[i]['call_id'] for i in indices],
             'weights':[examples[i]['weight'] for i in indices],'tokens':sum(len(examples[i]['input_ids']) for i in indices),
             'seconds':time.perf_counter()-t,'timestamp':time.time(),
             'actual_microbatch_limit':max_batch,'grad_scaler':scaler.get_scale(),
             'gpu_peak_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None}
        journal(out/'training.jsonl',log)
        write_json(out/'progress.json',{'phase':'train','step':step,'total_steps':cfg['steps'],'loss':total_loss})
        train_bar.set_postfix(loss=f'{total_loss:.4f}',lr=f"{opt.param_groups[0]['lr']:.2g}",refresh=False)
        train_bar.update(1)
        write_json(out/'steps'/f'{step:06d}-{time.time_ns()}.json',log)
        write_json(out/'heartbeat.json',{'step':step,'time':time.time(),'elapsed':time.perf_counter()-started})
        if step%10==0 or step==1:print(json.dumps(log),flush=True)
        if step%cfg['save_every']==0 or step%cfg['eval_every']==0 or step==cfg['steps']:
            save_checkpoint(out,step,model,opt,scaler,cursor,cfg,signature,best)
            if stop_after==step:train_bar.close();return {'interrupted_for_test':step}
        if step%cfg['eval_every']==0 or step==cfg['steps']:
            score=evaluate(model,tok,dev,cfg,out,step,'dev',device)
            if selection(score)>best['score']:
                best={'score':selection(score),'step':step};write_json(out/'best.json',best)
    train_bar.close()
    if best['step'] is None:raise RuntimeError('No dev checkpoint selected')
    # Release optimizer and train model before reloading the selected snapshot.
    if 'loss' in locals():del loss
    if 'state' in locals():del state
    del opt,model,params,scaler
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    chosen=out/f"checkpoint-{best['step']:06d}";verify(chosen)
    base_path=source if cfg['method']=='lora' else str(chosen/'model')
    model=AutoModelForCausalLM.from_pretrained(base_path,torch_dtype=dtype,attn_implementation='sdpa')
    if cfg['method']=='lora':model=PeftModel.from_pretrained(model,chosen/'model')
    model.to(device)
    score=evaluate(model,tok,val,cfg,out,best['step'],'val',device)
    write_json(out/'final.json',{'best':best,'last_step':step,'model_directory':str(chosen/'model'),
        'base_model':source,'val_metrics':score,'backup_status':'PENDING_EXTERNAL_ACK'})
    write_json(out/'status.json',{'status':'COMPLETE','step':step,'finished':time.time(),'backup_status':'PENDING_EXTERNAL_ACK'})
    write_json(out/'progress.json',{'phase':'COMPLETE','step':step,'total_steps':cfg['steps']})
    return score


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--job',required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args()
    cfg=next(c for c in read_json(Path(a.root)/'jobs.json')['jobs'] if c['id']==a.job)
    try:run(cfg,a.root,a.device)
    except BaseException as exc:
        write_json(Path(a.root)/'runs'/cfg['id']/'status.json',{'status':'FAILED','error':repr(exc),'time':time.time()})
        raise


if __name__=='__main__':main()
