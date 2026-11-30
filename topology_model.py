"""Sparse AC Jacobian actions with learned bus-specific relaxation and momentum."""
import torch
from torch import nn

class SensitivityGraph:
    def __init__(self,pf,x):
        self.pf=pf
        full=pf.unpack(x);a=full[...,0];v=full[...,1];j=pf.neighbors
        da=a[:,:,None]-a[:,j];vv=v[:,:,None]*v[:,j]
        h=vv*(pf.g*da.sin()-pf.b*da.cos())
        n=v[:,:,None]*(pf.g*da.cos()+pf.b*da.sin())
        m=-vv*(pf.g*da.cos()+pf.b*da.sin())
        l=v[:,:,None]*(pf.g*da.sin()-pf.b*da.cos())
        diag=(j==torch.arange(pf.n,device=x.device)[:,None])&((pf.g!=0)|(pf.b!=0))
        power=pf.power(full);yg=(pf.g*diag).sum(-1);yb=(pf.b*diag).sum(-1)
        self.h=torch.where(diag,(-power[...,1]-yb*v*v)[:,:,None],h)
        self.n=torch.where(diag,(power[...,0]/v+yg*v)[:,:,None],n)
        self.m=torch.where(diag,(power[...,0]-yg*v*v)[:,:,None],m)
        self.l=torch.where(diag,(power[...,1]/v-yb*v)[:,:,None],l)
        # Zero prescribed-coordinate columns and unused-equation rows.
        an=torch.zeros(pf.n,device=x.device,dtype=x.dtype);an[pf.non]=1
        pq=torch.zeros_like(an);pq[pf.pq]=1
        self.h=self.h*an[:,None]*an[j];self.n=self.n*an[:,None]*pq[j]
        self.m=self.m*pq[:,None]*an[j];self.l=self.l*pq[:,None]*pq[j]
        # Row normalization and a column diagonal of the normal operator.
        rp=(self.h.square()+self.n.square()).sum(-1).clamp_min(1e-12)
        rq=(self.m.square()+self.l.square()).sum(-1).clamp_min(1e-12)
        self.row=torch.stack((rp,rq),-1)
        ca=self.h.square()/rp[:,:,None]+self.m.square()/rq[:,:,None]
        cv=self.n.square()/rp[:,:,None]+self.l.square()/rq[:,:,None]
        self.col=self.scatter(ca,cv).clamp_min(1e-6)
        diagonal=self.pf.pack(torch.stack(((self.h*diag).sum(-1),(self.l*diag).sum(-1)),-1))
        self.diagonal=torch.where(diagonal>=0,diagonal.clamp_min(1e-6),diagonal.clamp_max(-1e-6))

    def expand(self,z):
        pf=self.pf;full=z.new_zeros(len(z),pf.n,2)
        full[:,pf.non,0]=z[:,:len(pf.non)];full[:,pf.pq,1]=z[:,len(pf.non):]
        return full

    def scatter(self,a,v):
        pf=self.pf;idx=pf.neighbors.flatten()[None].expand(len(a),-1)
        aa=a.new_zeros(len(a),pf.n).scatter_add(1,idx,a.flatten(1))
        vv=v.new_zeros(len(v),pf.n).scatter_add(1,idx,v.flatten(1))
        return pf.pack(torch.stack((aa,vv),-1))

    def jvp(self,z):
        f=self.expand(z)[:,self.pf.neighbors];a=f[...,0];v=f[...,1]
        return self.pf.pack(torch.stack(((self.h*a+self.n*v).sum(-1),(self.m*a+self.l*v).sum(-1)),-1))

    def local_scale(self,r):
        # Elementwise diagonal scaling; no assembled inverse or linear solve.
        return r/self.diagonal

    def jtv(self,z):
        f=self.expand(z);p=f[...,0,None];q=f[...,1,None]
        return self.scatter(self.h*p+self.m*q,self.n*p+self.l*q)

class PreparedAction:
    def __init__(self,graph,relax,momentum,inner):
        self.graph=graph;self.relax=relax;self.momentum=momentum;self.inner=inner

    def __call__(self,rhs):
        d=torch.zeros_like(rhs);velocity=torch.zeros_like(rhs)
        for _ in range(self.inner):
            velocity=self.momentum*velocity+self.relax*self.graph.local_scale(rhs-self.graph.jvp(d))
            d=d+velocity
        return d

    def transpose(self,z):
        gd=z;gv=torch.zeros_like(z);gr=torch.zeros_like(z)
        for _ in range(self.inner):
            combined=gd+gv;scaled=self.relax*self.graph.local_scale(combined)
            gr=gr+scaled;gd=gd-self.graph.jtv(scaled);gv=self.momentum*combined
        return gr

    def replace(self,new,mask):
        for name in ('h','n','m','l','row','col','diagonal'):
            old=getattr(self.graph,name);other=getattr(new.graph,name)
            setattr(self.graph,name,torch.where(mask.reshape((-1,)+(1,)*(old.ndim-1)),other,old))
        self.relax=torch.where(mask[:,None],new.relax,self.relax)
        self.momentum=torch.where(mask[:,None],new.momentum,self.momentum)

class TopologyCorrector(nn.Module):
    def __init__(self,inner=8,hidden=(24,)):
        super().__init__();self.inner=inner
        layers=[]; last=7
        for width in hidden:
            layers.extend([nn.Linear(last,width),nn.Tanh()]);last=width
        layers.append(nn.Linear(last,2))
        self.gate=nn.Sequential(*layers).double()
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)

    def prepare(self,pf,x,r):
        graph=SensitivityGraph(pf,x);full=pf.unpack(x);rf=graph.expand(r)
        rf=rf/(rf.square().mean((1,2),keepdim=True).sqrt()+1e-8)
        diag=graph.expand(graph.col)
        feat=torch.cat((full[...,1,None],torch.tanh(rf),torch.log1p(diag),
                        (pf.g.abs().sum(-1)/(pf.b.abs().sum(-1)+1e-8))[None,:,None].expand(len(x),-1,-1),
                        ((pf.g!=0)|(pf.b!=0)).sum(-1)[None,:,None].expand(len(x),-1,-1)/10),-1)
        gate=self.gate(feat)
        relax=pf.pack((.03+.27*gate[...,0:1].sigmoid()).expand(-1,-1,2))
        momentum=pf.pack((.8*gate[...,1:2].sigmoid()).expand(-1,-1,2))
        return PreparedAction(graph,relax,momentum,self.inner)

    def forward(self,pf,x,r):
        return self.prepare(pf,x,r)(r)

@torch.no_grad()
def rollout(model,pf,initial,spec,steps=400,tol=1e-4):
    x=initial.clone();calls=torch.zeros(len(x),device=x.device,dtype=torch.long)
    stalled=torch.zeros_like(calls)
    for _ in range(steps):
        r=pf.residual(x,spec);mx=r.abs().amax(-1)
        ids=torch.where(torch.isfinite(mx)&(mx>tol)&(stalled<3))[0]
        if not len(ids):break
        xx=x[ids];rr=r[ids];d=model(pf,xx,rr)
        na=len(pf.non)
        scale=torch.maximum(d[:,:na].abs().amax(-1)/.2,d[:,na:].abs().amax(-1)/.08).clamp_min(1)
        d=d/scale[:,None];old=rr.square().sum(-1);accepted=torch.zeros(len(ids),device=x.device,dtype=torch.bool)
        for a in (1.,.5,.25,.125,.0625,.03125,.015625):
            candidate=xx+a*d;res=pf.residual(candidate,spec[ids])
            good=(~accepted)&torch.isfinite(res).all(-1)&(res.square().sum(-1)<old)&(candidate[:,na:]>.15).all(-1)
            x[ids[good]]=candidate[good];accepted|=good
            if bool(accepted.all()):break
        calls[ids]+=1;stalled[ids]=torch.where(accepted,0,stalled[ids]+1)
    return x,pf.residual(x,spec).abs().amax(-1),calls

@torch.no_grad()
def secant_solve(model,pf,initial,spec,steps=400,tol=1e-4,memory=64):
    """Single-case graph correction with vector secant history.

    The graph action is frozen within a history block and rebuilt at restart.
    Its transpose is an automatic vector-Jacobian product of a LINEAR action.
    No dense inverse is stored or fitted; no factorization or solve is called.
    """
    if len(initial)!=1:raise ValueError('Single-case audit implementation')
    x=initial.clone();r=pf.residual(x,spec);best=x.clone();best_r=r.abs().max();us=[];vs=[]
    base=model.prepare(pf,x,r)
    def action(z):
        value=base(z)
        for u,v in zip(us,vs):value=value+u*(v*z).sum()
        return value
    def transpose(z):
        with torch.enable_grad():
            dummy=torch.zeros_like(z,requires_grad=True)
            value=torch.autograd.grad((base(dummy)*z).sum(),dummy)[0]
        for u,v in zip(us,vs):value=value+v*(u*z).sum()
        return value
    calls=0
    for k in range(steps):
        if best_r<=tol:break
        d=action(r);calls+=1;na=len(pf.non)
        factor=torch.maximum(d[:,:na].abs().max()/.2,d[:,na:].abs().max()/.08).clamp_min(1)
        d=d/factor;merit=r.square().sum();accepted=False
        for sign in (1.,-1.):
            for power in range(16):
                candidate=x+(sign*2.**(-power))*d;rr=pf.residual(candidate,spec)
                if torch.isfinite(rr).all() and (candidate[:,na:]>.15).all() and rr.square().sum()<merit:
                    accepted=True;break
            if accepted:break
        if not accepted:
            if us:
                us.clear();vs.clear();base=model.prepare(pf,x,r);continue
            break
        if sign<0:us.clear();vs.clear()
        step=candidate-x;y=r-rr;hy=action(y);hts=transpose(step);den=(step*hy).sum()
        if abs(den)>1e-10*step.norm()*hy.norm():u=(step-hy)/den;v=hts
        else:u=(step-hy)/y.square().sum().clamp_min(1e-30);v=y
        if torch.isfinite(u).all() and torch.isfinite(v).all():us.append(u);vs.append(v)
        x=candidate;r=rr
        if r.abs().max()<best_r:best=x.clone();best_r=r.abs().max()
        if len(us)>=memory:us.clear();vs.clear();base=model.prepare(pf,x,r)
    return best,best_r.item(),calls
