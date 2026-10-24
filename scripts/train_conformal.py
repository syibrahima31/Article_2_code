"""Conformal Evidential ECG — train a generic CNN+EDL and evaluate conformal sets.

Pipeline:
  1. Train CNNEvidential (generic CNN backbone + EDL head) for N seeds.
  2. For each seed: collect probs on validation (calibration), test (ID), OOD.
  3. Calibrate conformal threshold on validation at target levels (90%, 95%).
  4. Build prediction sets on test + OOD; compute coverage, set size, abstention.
  5. Aggregate mean+/-std across seeds; save JSON + per-seed progress (Drive-safe).

Usage:
    python scripts/train_conformal.py --config configs/mitdb_conformal.yaml
"""
from __future__ import annotations

import argparse, json, os, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import DataConfig, build_dataloaders
from src.models.backbone_simplecnn import CNNEvidential, CNNSoftmax
from src.models import conformal as cp
from src.utils.reproducibility import set_seed


# ── #1 : Class-Balanced Focal Loss pour la tête softmax ───────────
class FocalLoss(nn.Module):
    """Class-balanced focal loss (Cui et al. 2019 weighting + Lin et al. 2017 focal)."""
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.02):
        super().__init__(); self.gamma=gamma; self.weight=weight; self.ls=label_smoothing
    def set_epoch(self, e): pass
    def forward(self, out, y):
        logits=out["logits"]
        ce=F.cross_entropy(logits,y,weight=self.weight,label_smoothing=self.ls,reduction='none')
        pt=torch.exp(-ce)
        return ((1-pt)**self.gamma*ce).mean()


def _class_weights(loader, num_classes, beta=0.999):
    """Class-balanced weights (effective number of samples, Cui et al. 2019)."""
    counts=torch.zeros(num_classes)
    for _,y in loader:
        for c in y: counts[c]+=1
    eff=1.0-torch.pow(beta,counts.clamp(min=1))
    w=(1.0-beta)/eff
    return (w/w.sum()*num_classes)


# ── EDL loss (MSE fit + variance + KL annealing) ─────────────────
class EDLLoss(nn.Module):
    def __init__(self, num_classes, lambda_max=0.05, warmup=10):
        super().__init__(); self.K=num_classes; self.lmax=lambda_max; self.warm=warmup; self._e=0
    def set_epoch(self, e): self._e=e
    def _lam(self): return min(self.lmax, self.lmax*self._e/max(1,self.warm))
    def forward(self, out, y):
        alpha=out["alpha"]; S=alpha.sum(1,keepdim=True); p=alpha/S
        yoh=F.one_hot(y,self.K).float()
        fit=((yoh-p)**2 + p*(1-p)/(S+1)).sum(1).mean()
        at=yoh+(1-yoh)*alpha; b=torch.ones_like(at)
        St=at.sum(1,keepdim=True); Sb=b.sum(1,keepdim=True)
        kl=(torch.lgamma(St)-torch.lgamma(Sb)
            -torch.lgamma(at).sum(1,keepdim=True)+torch.lgamma(b).sum(1,keepdim=True)
            +((at-b)*(torch.digamma(at)-torch.digamma(St))).sum(1,keepdim=True)).mean()
        return fit + self._lam()*kl


def _sampler(loader):
    labels=[]
    for _,y in loader: labels.extend(y.tolist())
    labels=torch.tensor(labels); counts=torch.bincount(labels).float()
    w=(1.0/counts.clamp(min=1))[labels]
    return WeightedRandomSampler(w, num_samples=len(w), replacement=True)


@torch.no_grad()
def _collect(model, loader, device):
    """Return (probs [N,C], labels [N]) for a loader."""
    model.eval(); P=[]; Y=[]
    for x,y in loader:
        P.append(model(x.to(device))["probs"].cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def train_one(cfg, seed, train_loader, val_loader, device, out_dir, head="edl"):
    """head: 'edl' (CNNEvidential + EDLLoss) or 'softmax' (CNNSoftmax + CE)."""
    set_seed(seed)
    m=cfg["model"]; t=cfg["training"]; K=m["num_classes"]
    if head=="softmax":
        model=CNNSoftmax(m["input_length"], m["hidden_dim"], K).to(device)
        if t.get("focal_softmax", True):                       # #1 : focal class-balanced
            cw=_class_weights(train_loader, K).to(device)
            crit=FocalLoss(gamma=t.get("focal_gamma",2.0), weight=cw)
        else:
            ce=nn.CrossEntropyLoss(label_smoothing=0.02)
            crit=FocalLoss(gamma=0.0)  # gamma=0 -> CE pondérée; simple fallback
    else:
        model=CNNEvidential(m["input_length"], m["hidden_dim"], K,
                            m.get("evidence_cap",20.0)).to(device)
        crit=EDLLoss(K, t.get("edl_lambda_max",0.05), t.get("edl_warmup",10))
    opt=Adam(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay",1e-4))
    # ── LR : warmup linéaire + cosine annealing (meilleure convergence) ──
    epochs=t["epochs"]; warmup=t.get("warmup_epochs",5)
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    sched=SequentialLR(opt, schedulers=[
        LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warmup),
        CosineAnnealingLR(opt, T_max=max(1,epochs-warmup), eta_min=1e-6)],
        milestones=[warmup])
    sampler=_sampler(train_loader)
    active=DataLoader(train_loader.dataset, batch_size=train_loader.batch_size,
                      sampler=sampler, num_workers=0)
    patience=t.get("early_stopping_patience",12); min_ep=t.get("min_epochs_before_early_stop",20)
    mixup_p=t.get("mixup_prob",0.0); mixup_a=t.get("mixup_alpha",0.2)
    best_f1=-1; best=None; bad=0; nb=len(active); log_every=max(1,nb//4)
    for ep in range(1,epochs+1):
        model.train(); crit.set_epoch(ep); tot=0
        for bi,(x,y) in enumerate(active,1):
            x,y=x.to(device),y.to(device)
            opt.zero_grad()
            # Mixup (régularisation) — appliqué avec proba mixup_p
            if mixup_p>0 and np.random.random()<mixup_p:
                lam=float(np.random.beta(mixup_a,mixup_a))
                idx=torch.randperm(x.size(0),device=device)
                xm=lam*x+(1-lam)*x[idx]
                out=model(xm); loss=lam*crit(out,y)+(1-lam)*crit(out,y[idx])
            else:
                loss=crit(model(x),y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tot+=loss.item()
            if bi%log_every==0 or bi==nb:
                print(f"  [seed={seed}/{head}] ep={ep}/{epochs} batch={bi}/{nb} loss={tot/bi:.4f}",flush=True)
        sched.step()
        Pv,Yv=_collect(model,val_loader,device)
        f1=f1_score(Yv,Pv.argmax(1),average='macro',zero_division=0)
        acc=accuracy_score(Yv,Pv.argmax(1))
        print(f"[seed={seed}/{head}] ep={ep}/{epochs} val_acc={acc:.4f} val_f1={f1:.4f} "
              f"lr={opt.param_groups[0]['lr']:.2e}",flush=True)
        if f1>best_f1+1e-4:
            best_f1=f1; best={k:v.cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if ep>=min_ep and bad>=patience:
                print(f"[seed={seed}/{head}] early stopping (best F1={best_f1:.4f})"); break
    if best: model.load_state_dict(best)
    return model


def conformal_eval(probs_cal, y_cal, probs_id, y_id, probs_ood, y_ood,
                   cfg, seed):
    """Run conformal calibration + evaluation at each alpha and method."""
    K=cfg["model"]["num_classes"]
    out={}
    for alpha in cfg["conformal"]["alphas"]:           # e.g. [0.10, 0.05]
        for method in cfg["conformal"]["methods"]:     # e.g. ["aps","raps"]
            q=cp.calibrate(probs_cal,y_cal,alpha,method=method,
                           k_reg=cfg["conformal"].get("k_reg",1),
                           lam=cfg["conformal"].get("lam",0.01),seed=seed)
            sets_id =cp.predict_sets(probs_id, q,method,cfg["conformal"].get("k_reg",1),
                                     cfg["conformal"].get("lam",0.01),seed)
            sets_ood=cp.predict_sets(probs_ood,q,method,cfg["conformal"].get("k_reg",1),
                                     cfg["conformal"].get("lam",0.01),seed)
            key=f"{method}@{int((1-alpha)*100)}"
            pcc=cp.coverage_per_class(sets_id,y_id,K)        # #5 : couverture par classe
            out[key]={
                "q": q,
                "coverage_id": cp.coverage(sets_id,y_id),
                "coverage_per_class": {str(c):pcc[c] for c in pcc},
                "set_size_id": cp.avg_set_size(sets_id),
                "defer_id": cp.abstention_rate(sets_id,K),
                "set_size_ood": cp.avg_set_size(sets_ood),
                "defer_ood": cp.abstention_rate(sets_ood,K),
                "full_abstain_ood": cp.full_abstention_rate(sets_ood,K),
                "selective_acc_id": cp.selective_accuracy(sets_id,y_id),
            }
    return out


def main(config_path):
    cfg=yaml.safe_load(open(config_path))
    device="cuda" if torch.cuda.is_available() else "cpu"
    out_dir=Path(cfg["output"]["dir"]); out_dir.mkdir(parents=True,exist_ok=True)
    progress_path=out_dir/"per_seed_progress.json"

    dc=DataConfig(cfg["model"]["input_length"],cfg["model"]["num_classes"],0,0,0,0,
        cfg["training"]["batch_size"],cfg["data"]["dataset_type"],cfg["data"]["manifest_root"],
        cfg["data"]["train_manifest"],cfg["data"]["val_manifest"],
        cfg["data"]["test_manifest"],cfg["data"]["ood_manifest"])
    tr,va,te,ood=build_dataloaders(dc,cfg["seed"])

    seeds=cfg["ensemble"]["seeds"]
    progress=json.load(open(progress_path)) if progress_path.exists() else []
    done={r["seed"] for r in progress}
    if done: print(f"↩ REPRISE : seeds finis = {sorted(done)}\n",flush=True)

    heads = cfg.get("heads", ["edl", "softmax"])   # ablation : EDL vs softmax
    print(f"\n{'='*60}\n  >>> Generic CNN + {heads} heads + Conformal Prediction")
    print(f"  {len(seeds)} seeds  device={device}  epochs={cfg['training']['epochs']}\n{'='*60}\n")

    for seed in seeds:
        if seed in done:
            print(f"↩ seed {seed} déjà fait — sauté"); continue
        print(f"\n{'─'*50}  seed={seed}")
        t0=time.time()
        row={"seed":seed, "heads":{}}
        for head in heads:
            print(f"  ── tête '{head}' ──")
            model=train_one(cfg,seed,tr,va,device,out_dir,head=head)
            torch.save(model.state_dict(), out_dir/f"cnn_{head}_seed{seed}.pt")
            Pc,Yc=_collect(model,va,device)      # calibration = validation
            Pi,Yi=_collect(model,te,device)      # ID test
            Po,Yo=_collect(model,ood,device)     # OOD
            f1pc=f1_score(Yi,Pi.argmax(1),average=None,zero_division=0,
                          labels=list(range(cfg["model"]["num_classes"])))   # #5
            disc={"accuracy":float(accuracy_score(Yi,Pi.argmax(1))),
                  "f1_macro":float(f1_score(Yi,Pi.argmax(1),average='macro',zero_division=0)),
                  "f1_per_class":{str(c):float(f1pc[c]) for c in range(len(f1pc))}}
            conf=conformal_eval(Pc,Yc,Pi,Yi,Po,Yo,cfg,seed)
            row["heads"][head]={"discriminative":disc,"conformal":conf}
            print(f"    [{head}] acc={disc['accuracy']:.4f} f1={disc['f1_macro']:.4f}",flush=True)
            for k,v in conf.items():
                print(f"       {k}: cov_ID={v['coverage_id']:.3f} size_ID={v['set_size_id']:.2f} "
                      f"defer_OOD={v['defer_ood']:.3f}",flush=True)
        progress.append(row)
        json.dump(progress,open(progress_path,"w"),indent=2)
        print(f"  ✓ seed {seed} (2 têtes) en {(time.time()-t0)/60:.1f} min",flush=True)

    # ── Aggregate mean±std par tête ──
    def ms(getter):
        vals=[getter(r) for r in progress]; vals=[v for v in vals if v==v]
        a=np.array(vals,dtype=float)
        return {"mean":float(a.mean()),"std":float(a.std(ddof=1)) if len(a)>1 else 0.0}
    agg={}
    for head in heads:
        h={"accuracy":ms(lambda r,hh=head:r["heads"][hh]["discriminative"]["accuracy"]),
           "f1_macro":ms(lambda r,hh=head:r["heads"][hh]["discriminative"]["f1_macro"]),
           "conformal":{}}
        for key in progress[0]["heads"][head]["conformal"]:
            h["conformal"][key]={
                m:ms(lambda r,hh=head,k=key,mm=m:r["heads"][hh]["conformal"][k][mm])
                for m in ("coverage_id","set_size_id","defer_id","set_size_ood",
                          "defer_ood","full_abstain_ood","selective_acc_id")}
        agg[head]=h

    # ── #6 : ENSEMBLE des 5 seeds (moyenne probas softmax / évidences EDL) ──
    # Recharge les checkpoints (resume-safe) et moyenne les sorties avant conformal.
    K=cfg["model"]["num_classes"]; m=cfg["model"]
    def _build(head):
        return (CNNSoftmax(m["input_length"],m["hidden_dim"],K) if head=="softmax"
                else CNNEvidential(m["input_length"],m["hidden_dim"],K,m.get("evidence_cap",20.0))).to(device)
    ensemble={}
    print(f"\n  ▸ ENSEMBLE des {len(seeds)} seeds (moyenne probas/évidences)…",flush=True)
    for head in heads:
        accP={"va":[],"te":[],"ood":[]}; ev={"va":[],"te":[],"ood":[]}; lab={}
        for seed in seeds:
            ck=out_dir/f"cnn_{head}_seed{seed}.pt"
            if not ck.exists(): continue
            mdl=_build(head); mdl.load_state_dict(torch.load(ck,map_location=device)); mdl.eval()
            for name,loader in (("va",va),("te",te),("ood",ood)):
                Ps=[]; Es=[]; Ys=[]
                with torch.no_grad():
                    for x,y in loader:
                        o=mdl(x.to(device)); Ps.append(o["probs"].cpu().numpy())
                        if head=="edl": Es.append(o["evidence"].cpu().numpy())
                        Ys.append(y.numpy())
                accP[name].append(np.concatenate(Ps))
                if head=="edl": ev[name].append(np.concatenate(Es))
                lab[name]=np.concatenate(Ys)
        if not accP["te"]: continue
        # softmax : moyenne des probas ; EDL : moyenne des évidences -> alpha -> probas
        def _ens(name):
            if head=="edl":
                e=np.mean(ev[name],axis=0); a=e+1.0; return a/a.sum(1,keepdims=True)
            return np.mean(accP[name],axis=0)
        Pc,Pi,Po=_ens("va"),_ens("te"),_ens("ood")
        disc={"accuracy":float(accuracy_score(lab["te"],Pi.argmax(1))),
              "f1_macro":float(f1_score(lab["te"],Pi.argmax(1),average='macro',zero_division=0))}
        conf=conformal_eval(Pc,lab["va"],Pi,lab["te"],Po,lab["ood"],cfg,0)
        ensemble[head]={"discriminative":disc,"conformal":conf}
        print(f"    [ENS {head}] acc={disc['accuracy']:.4f} f1={disc['f1_macro']:.4f}  "
              f"raps@95: cov={conf['raps@95']['coverage_id']:.3f} "
              f"size={conf['raps@95']['set_size_id']:.2f} defer_OOD={conf['raps@95']['defer_ood']:.3f}",flush=True)

    results={"n":len(progress),"heads":heads,"per_seed":progress,
             "aggregate":agg,"ensemble":ensemble,"config":cfg}
    json.dump(results,open(out_dir/"results_conformal.json","w"),indent=2)

    print(f"\n{'='*60}\n  RÉSULTATS MEAN±STD (n={len(progress)})  —  ABLATION EDL vs SOFTMAX")
    for head in heads:
        a=agg[head]
        print(f"\n  ▸ TÊTE = {head.upper()}")
        print(f"    Accuracy = {a['accuracy']['mean']*100:.2f} ± {a['accuracy']['std']*100:.2f}")
        print(f"    F1-macro = {a['f1_macro']['mean']*100:.2f} ± {a['f1_macro']['std']*100:.2f}")
        for key,d in a["conformal"].items():
            print(f"    [{key}] cov_ID={d['coverage_id']['mean']*100:.1f}±{d['coverage_id']['std']*100:.1f}  "
                  f"set_ID={d['set_size_id']['mean']:.2f}  "
                  f"defer_OOD={d['defer_ood']['mean']*100:.1f}%  "
                  f"sel_acc={d['selective_acc_id']['mean']*100:.1f}%")
    # ── verdict ablation : EDL aide-t-il vs softmax ? ──
    if "edl" in heads and "softmax" in heads:
        e=agg["edl"]["conformal"].get("raps@95",{}); s=agg["softmax"]["conformal"].get("raps@95",{})
        if e and s:
            print(f"\n  >>> ABLATION (RAPS@95) : taille set ID  EDL={e['set_size_id']['mean']:.2f}  "
                  f"vs softmax={s['set_size_id']['mean']:.2f}  |  "
                  f"defer OOD  EDL={e['defer_ood']['mean']*100:.1f}%  vs softmax={s['defer_ood']['mean']*100:.1f}%")
            print(f"      -> EDL {'AIDE' if e['set_size_id']['mean']<s['set_size_id']['mean'] or e['defer_ood']['mean']>s['defer_ood']['mean'] else 'n aide pas'} "
                  f"(sets plus petits ou meilleure abstention OOD)")
    print(f"{'='*60}\n  → {out_dir/'results_conformal.json'}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="configs/mitdb_conformal.yaml")
    main(ap.parse_args().config)
