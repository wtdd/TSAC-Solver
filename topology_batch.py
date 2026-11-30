"""Independent per-case secant histories; batching changes no stopping policy."""
import torch

@torch.no_grad()
def solve_batch(model,pf,initial,spec,steps=400,tol=1e-4,memory=64):
    x=initial.clone();r=pf.residual(x,spec);best=x.clone();best_r=r.abs().amax(-1)
    b,d=x.shape;u=x.new_zeros(b,memory,d);v=torch.zeros_like(u)
    count=torch.zeros(b,device=x.device,dtype=torch.long);calls=torch.zeros_like(count)
    active=torch.isfinite(best_r)&(best_r>tol);base=model.prepare(pf,x,r)
    def action(z):return base(z)+torch.bmm(torch.bmm(v,z[:,:,None]).transpose(1,2),u).squeeze(1)
    def transpose(z):return base.transpose(z)+torch.bmm(torch.bmm(u,z[:,:,None]).transpose(1,2),v).squeeze(1)
    def clear(mask):
        u[mask]=0;v[mask]=0;count[mask]=0
    for _ in range(steps):
        if not bool(active.any()):break
        direction=action(torch.where(active[:,None],r,0.));calls[active]+=1;na=len(pf.non)
        factor=torch.maximum(direction[:,:na].abs().amax(-1)/.2,direction[:,na:].abs().amax(-1)/.08).clamp_min(1)
        direction=direction/factor[:,None];merit=r.square().sum(-1)
        accepted=~active;negative=torch.zeros_like(active);nx=x.clone();nr=r.clone()
        for sign in (1.,-1.):
            for power in range(16):
                candidate=x+(sign*2.**(-power))*direction;rr=pf.residual(candidate,spec)
                good=(~accepted)&torch.isfinite(rr).all(-1)&(candidate[:,na:]>.15).all(-1)&(rr.square().sum(-1)<merit)
                nx=torch.where(good[:,None],candidate,nx);nr=torch.where(good[:,None],rr,nr)
                if sign<0:negative|=good
                accepted|=good
                if bool(accepted.all()):break
            if bool(accepted.all()):break
        reset=(~accepted)&(count>0);dead=(~accepted)&(count==0);active&=~dead
        clear(negative)
        step=nx-x;y=r-nr;hy=action(y);hts=transpose(step);den=(step*hy).sum(-1)
        goodden=den.abs()>1e-10*step.norm(dim=-1)*hy.norm(dim=-1)
        nu=torch.where(goodden[:,None],(step-hy)/torch.where(goodden,den,1.)[:,None],(step-hy)/y.square().sum(-1).clamp_min(1e-30)[:,None])
        nv=torch.where(goodden[:,None],hts,y)
        append=active&accepted&torch.isfinite(nu).all(-1)&torch.isfinite(nv).all(-1)
        ids=torch.where(append)[0];u[ids,count[ids]]=nu[ids];v[ids,count[ids]]=nv[ids];count[ids]+=1
        x=nx;r=nr;mx=r.abs().amax(-1);improved=mx<best_r
        best=torch.where(improved[:,None],x,best);best_r=torch.where(improved,mx,best_r)
        active&=torch.isfinite(mx)&(best_r>tol)
        reset|=count>=memory
        if bool(reset.any()):
            clear(reset);base.replace(model.prepare(pf,x,r),reset)
    return best,best_r,calls
