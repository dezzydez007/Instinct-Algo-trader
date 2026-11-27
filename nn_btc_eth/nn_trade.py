"""Karpathy-style (makemore part 3) MLP for BTC/ETH direction, in pure numpy.
Practices used: Kaiming/tanh-gain init, small-init output layer (initial loss ~ ln2),
BatchNorm, manual backprop, Adam, time-ordered train/val/test, walk-forward, no leakage
(features use only data up to bar t close; labels purged by H bars; normalisation stats from train only).
Usage: python3 nn_trade.py 1H|15m"""
import numpy as np, pandas as pd, json, sys, os
bar=sys.argv[1] if len(sys.argv)>1 else '1H'
cfg={'1H':dict(bpy=8760,H=4,lags=[1,2,3,6,12,24,48,168],vw=[24,168],test_m=6,start='2022-01-01',blk=120),
     '15m':dict(bpy=35040,H=16,lags=[1,2,4,8,16,32,96,672],vw=[96,672],test_m=3,start='2025-07-01',blk=480)}[bar]
FEE=0.0005; SLIP=0.0002; COST=FEE+SLIP   # per unit of turnover (one side): 7 bps
FUND_8H=0.0001                             # assumed 0.01%/8h paid by longs, received by shorts
def load(c):
    rows=[json.loads(l) for l in open(f'raw_{c}_{bar}.jsonl')]
    d=pd.DataFrame(rows,columns=['ts','o','h','l','c','v','vc','vq','conf']).astype(float)
    d=d[d.conf==1].drop_duplicates('ts').sort_values('ts'); d['ts']=pd.to_datetime(d.ts,unit='ms')
    return d.set_index('ts')[['o','h','l','c','vq']]
D={c:load(c) for c in ['BTC','ETH']}
idx=D['BTC'].index.intersection(D['ETH'].index); D={c:D[c].loc[idx] for c in D}
print({c:(len(D[c]),str(idx[0]),str(idx[-1])) for c in D})
H=cfg['H']; L=cfg['lags']
def feats(c):
    d=D[c]; o=D['ETH' if c=='BTC' else 'BTC']; lr=np.log(d.c).diff(); lro=np.log(o.c).diff()
    F={}
    for k in L: F[f'r{k}']=np.log(d.c).diff(k); 
    for k in [L[2],L[5]]: F[f'ro{k}']=np.log(o.c).diff(k)       # cross-asset
    for w in cfg['vw']: F[f'vol{w}']=lr.rolling(w).std()
    F['rel_vol']=lr.rolling(L[3]).std()/lr.rolling(cfg['vw'][1]).std()
    F['volu']=np.log(d.vq+1).sub(np.log(d.vq+1).rolling(cfg['vw'][1]).mean())
    F['rng']=(d.h-d.l)/d.c; F['clp']=(d.c-d.l)/(d.h-d.l+1e-9)-.5
    F['ma']=np.log(d.c)-np.log(d.c.rolling(cfg['vw'][0]).mean())
    hh=d.index.hour+d.index.minute/60; F['hs']=np.sin(2*np.pi*hh/24); F['hc']=np.cos(2*np.pi*hh/24)
    X=pd.DataFrame(F,index=d.index)
    y=np.log(d.c).shift(-H)-np.log(d.c)          # forward H-bar return (label only, never a feature)
    r1=np.log(d.c).shift(-1)-np.log(d.c)         # next-bar return realised by position held at t
    return X,y,r1
data={c:feats(c) for c in D}
def mk(c):
    X,y,r1=data[c]; X=X.copy(); X['coin']=1.0 if c=='ETH' else 0.0
    return X,y,r1
# ---------- model ----------
class MLP:
    def __init__(s,nin,nh=48,seed=0):
        r=np.random.default_rng(seed); g=5/3
        s.W1=r.standard_normal((nin,nh))*g/np.sqrt(nin); s.W2=r.standard_normal((nh,nh))*g/np.sqrt(nh)
        s.W3=r.standard_normal((nh,1))*0.1/np.sqrt(nh); s.b3=np.zeros(1)
        s.g=[np.ones(nh),np.ones(nh)]; s.be=[np.zeros(nh),np.zeros(nh)]
        s.rm=[np.zeros(nh),np.zeros(nh)]; s.rv=[np.ones(nh),np.ones(nh)]
    def params(s): return [s.W1,s.W2,s.W3,s.b3,s.g[0],s.g[1],s.be[0],s.be[1]]
    def fwd(s,X,train):
        c={'X':X}; h=X
        for i,W in enumerate([s.W1,s.W2]):
            z=h@W
            if train: mu=z.mean(0); var=z.var(0); s.rm[i]=.9*s.rm[i]+.1*mu; s.rv[i]=.9*s.rv[i]+.1*var
            else: mu,var=s.rm[i],s.rv[i]
            std=np.sqrt(var+1e-5); xh=(z-mu)/std; a=s.g[i]*xh+s.be[i]; h=np.tanh(a)
            c[i]=(h,xh,std)
        c['h']=h; lg=(h@s.W3+s.b3)[:,0]; return lg,c
    def bwd(s,c,dl):
        N=len(dl); G={}; dl=dl[:,None]; h=c['h']
        G['W3']=h.T@dl; G['b3']=dl.sum(0); dh=dl@s.W3.T
        for i in [1,0]:
            hh,xh,std=c[i]; da=dh*(1-hh**2)
            G[f'g{i}']=(da*xh).sum(0); G[f'be{i}']=da.sum(0); dxh=da*s.g[i]
            dz=(N*dxh-dxh.sum(0)-xh*(dxh*xh).sum(0))/(N*std)
            hin=c['X'] if i==0 else c[0][0]; G[f'W{i+1}']=hin.T@dz
            if i==1: dh=dz@s.W2.T
        return [G['W1'],G['W2'],G['W3'],G['b3'],G['g0'],G['g1'],G['be0'],G['be1']]
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def train_net(Xtr,ytr,Xva,yva,seed,epochs=40,bs=512,lr=2e-3,wd=1e-3):
    m=MLP(Xtr.shape[1],seed=seed); P=m.params(); M=[np.zeros_like(p) for p in P]; V=[np.zeros_like(p) for p in P]
    r=np.random.default_rng(seed+100); t=0; best=(9,None); bad=0
    for ep in range(epochs):
        perm=r.permutation(len(Xtr))
        for i in range(0,len(perm)-bs+1,bs):
            b=perm[i:i+bs]; lg,c=m.fwd(Xtr[b],True); p=sig(lg)
            gs=m.bwd(c,(p-ytr[b])/len(b)); t+=1
            for k,(pp,g) in enumerate(zip(P,gs)):
                if k in (0,1): g=g+wd*pp
                M[k]=.9*M[k]+.1*g; V[k]=.999*V[k]+.001*g*g
                pp-=lr*(M[k]/(1-.9**t))/(np.sqrt(V[k]/(1-.999**t))+1e-8)
        lg,_=m.fwd(Xva,False); p=np.clip(sig(lg),1e-6,1-1e-6); vl=-np.mean(yva*np.log(p)+(1-yva)*np.log(1-p))
        if vl<best[0]-1e-4:
            best=(vl,[q.copy() for q in P]+[x.copy() for x in m.rm]+[x.copy() for x in m.rv]);bad=0
        else:
            bad+=1
            if bad>=5:break
    P_=best[1]
    for q,s_ in zip(P,P_[:8]): q[...]=s_
    m.rm=P_[8:10]; m.rv=P_[10:12]; return m,best[0]
class Logit:  # baseline: plain logistic regression, same features
    def __init__(s,Xtr,ytr,epochs=200,lr=0.05,l2=1e-2):
        s.w=np.zeros(Xtr.shape[1]); s.b=0.
        for _ in range(epochs):
            p=sig(Xtr@s.w+s.b); s.w-=lr*(Xtr.T@(p-ytr)/len(ytr)+l2*s.w); s.b-=lr*(p-ytr).mean()
    def prob(s,X): return sig(X@s.w+s.b)
# ---------- walk-forward ----------
starts=pd.date_range(cfg['start'],idx[-1],freq=f"{cfg['test_m']}MS")
DB=0.02
out={c:[] for c in D}; probs={c:[] for c in D}; tr_loss=[]
for i,t0 in enumerate(starts):
    t1=starts[i+1] if i+1<len(starts) else idx[-1]+pd.Timedelta(seconds=1)
    if t0>=idx[-1]:break
    S={}
    for c in D:
        X,y,r1=mk(c); S[c]=(X,y,r1)
    # train rows: ts < t0 - H bars (purge); val = last 15% of train (time ordered)
    Xs,ys,tags=[],[],[]
    for c in D:
        X,y,_=S[c]; ok=X.notna().all(1)&y.notna()&(X.index<t0-pd.Timedelta(hours=H*(1 if bar=='1H' else .25)))
        Xs.append(X[ok]);ys.append((y[ok]>0).astype(float))
    Xall=pd.concat(Xs).sort_index(); yall=pd.concat(ys).loc[Xall.index] if False else None
    Xtr_l=[];ytr_l=[]
    for xs,yy in zip(Xs,ys): Xtr_l.append(xs);ytr_l.append(yy)
    XT=pd.concat(Xtr_l); YT=pd.concat(ytr_l); o=np.argsort(XT.index.values,kind='stable'); XT=XT.iloc[o]; YT=YT.iloc[o]
    cut=XT.index[int(len(XT)*.85)]; trm=(XT.index<cut-pd.Timedelta(hours=H*(1 if bar=='1H' else .25))).astype(bool); vam=(XT.index>=cut)
    mu=XT[trm].mean(); sd=XT[trm].std()+1e-12   # normalisation from train only
    # clip to +-5 sd to tame fat tails
    f=lambda X:np.clip(((X-mu)/sd).values,-5,5)
    Xtr,ytr,Xva,yva=f(XT[trm]),YT[trm].values,f(XT[vam]),YT[vam].values
    if os.environ.get('PERM'): ytr=np.random.default_rng(5).permutation(ytr); yva=np.random.default_rng(6).permutation(yva)
    nets=[train_net(Xtr,ytr,Xva,yva,seed=s) for s in range(3)]; lg=Logit(Xtr,ytr)
    tr_loss.append(np.mean([n[1] for n in nets]))
    for c in D:
        X,y,r1=S[c]; mask=(X.index>=t0)&(X.index<t1)&X.notna().all(1)
        Xt=f(X[mask]); p=np.mean([sig(n[0].fwd(Xt,False)[0]) for n in nets],0); pl=lg.prob(Xt)
        df=pd.DataFrame({'p':p,'pl':pl,'r1':r1[mask].values,'yH':y[mask].values,
                         'mom':np.sign(X.loc[mask,f'r{L[5]}'].values)},index=X.index[mask])
        out[c].append(df)
    print('fold',t0.date(),'->',t1.date(),'val loss %.4f (ln2=0.6931)'%tr_loss[-1],flush=True)
R={c:pd.concat(out[c]).dropna() for c in D}
# ---------- evaluation ----------
def pnl(pos,r1,price_idx):
    pos=pd.Series(pos,index=r1.index); turn=pos.diff().abs().fillna(abs(pos.iloc[0]))
    hrs=24/ (24*(1 if bar=='1H' else 4))  # hours per bar
    gross=pos*r1; fund=-pos*FUND_8H*(1/8)*(1 if bar=='1H' else .25)
    return gross, gross-turn*COST+fund, turn
def sharpe(x): return x.mean()/(x.std()+1e-18)*np.sqrt(cfg['bpy'])
def boot(x,B=2000,seed=1):
    r=np.random.default_rng(seed); x=x.values; n=len(x); b=cfg['blk']; nb=int(np.ceil(n/b)); S=[];M=[]
    for _ in range(B):
        st=r.integers(0,n,nb); ii=((st[:,None]+np.arange(b))%n).ravel()[:n]; s=x[ii]; M.append(s.mean()*cfg['bpy']); S.append(s.mean()/(s.std()+1e-18)*np.sqrt(cfg['bpy']))
    return np.percentile(M,[2.5,97.5]),np.percentile(S,[2.5,97.5]),np.mean(np.array(M)<=0)
def holdH(sig_):
    def f(d):
        a=np.asarray(sig_(d),float); n=len(a); k=np.arange(n)%H==0
        return pd.Series(np.where(k,a,np.nan)).ffill().fillna(0).values
    return f
nnsig=lambda d:np.where(d.p>.5+DB,1,np.where(d.p<.5-DB,-1,0))
strats={'NN (3-seed ens, deadband .02)':lambda d:np.where(d.p>.5+DB,1,np.where(d.p<.5-DB,-1,0)),
        'NN, rebalance every H bars':holdH(nnsig),
        'NN, every H bars, no deadband':holdH(lambda d:np.where(d.p>.5,1,-1)),
        'Logistic, every H bars':holdH(lambda d:np.where(d.pl>.5+DB,1,np.where(d.pl<.5-DB,-1,0))),
        'NN no deadband':lambda d:np.where(d.p>.5,1,-1),
        'Logistic baseline':lambda d:np.where(d.pl>.5+DB,1,np.where(d.pl<.5-DB,-1,0)),
        'Momentum baseline (sign past ~1 day)':lambda d:d.mom.values.astype(int),
        'Buy & hold long':lambda d:np.ones(len(d)),
        'Random sign (seeded)':lambda d:np.random.default_rng(7).choice([-1,1],len(d))}
res=[];rets={}
for name,fn in strats.items():
    P=[]
    for c in D:
        d=R[c]; g,n,t=pnl(fn(d),d.r1,d.index); P.append(pd.DataFrame({'g':g,'n':n,'t':t}))
    port=sum(p for p in P)/2 if False else (P[0]+P[1])/2
    rets[name]=port.n
    ci_m,ci_s,pz=boot(port.n); gci=boot(port.g)[1]; tov=port.t.mean()*cfg['bpy']
    be=(port.g.mean()*cfg['bpy']/tov*1e4) if tov>0 else np.nan
    res.append(dict(strategy=name,gross_ann_pct=round(port.g.mean()*cfg['bpy']*100,1),net_ann_pct=round(port.n.mean()*cfg['bpy']*100,1),
        gross_sharpe=round(sharpe(port.g),2),gross_sharpe_CI95=[round(float(v),2) for v in gci],breakeven_cost_bps_per_side=round(be,1),net_sharpe=round(sharpe(port.n),2),sharpe_CI95=[round(float(v),2) for v in ci_s],ann_ret_CI95_pct=[round(float(v)*100,1) for v in ci_m],
        P_mean_le_0=round(pz,3),turnover_per_bar=round(port.t.mean(),3),trades_equiv=int(port.t.sum()),
        maxDD_pct=round(((1+port.n).cumprod()/(1+port.n).cumprod().cummax()-1).min()*100,1)))
res=pd.DataFrame(res); print(res.to_string())
for c in D:
    d=R[c]; ok=d.yH!=0; hit=((d.p>.5)==(d.yH>0)); n=len(d); acc=hit.mean()
    ic=np.corrcoef(d.p-.5,d.yH)[0,1]
    print(f'{c}: n={n} bars, directional acc={acc:.4f} (binomial se~{0.5/np.sqrt(n):.4f}, overlapping labels so true se larger ~x{np.sqrt(H):.1f}), IC={ic:.4f}')
# yearly split of NN net return
nn=rets['NN (3-seed ens, deadband .02)']; print((nn.groupby(nn.index.year).sum()*100).round(2).to_string())
# permutation test: shuffle NN positions in blocks vs actual returns
res.to_csv(f'results_{bar}{"_PERM" if os.environ.get("PERM") else ""}.csv',index=False)
print('test window',R['BTC'].index[0],R['BTC'].index[-1],'bars',len(R['BTC']))
for c in D:
    d=R[c]; print(c,'base rate up(H)=%.4f'%(d.yH>0).mean(),'share predicted up=%.3f'%(d.p>.5).mean())
