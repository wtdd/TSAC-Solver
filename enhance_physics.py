"""Float64 topology-dependent AC equations; no linear solves or inverses."""
import torch
from torch import nn

class PowerFlow(nn.Module):
    def __init__(self, bus, y):
        super().__init__()
        self.n = len(bus)
        non = torch.where(torch.as_tensor(bus[:, 1]) != 3)[0]
        pq = torch.where(torch.as_tensor(bus[:, 1]) == 1)[0]
        for name, value in {'non':non, 'pq':pq, 'base':torch.as_tensor(bus[:,[5,4]],dtype=torch.float64)}.items():
            self.register_buffer(name,value)
        degree = int((abs(y)>0).sum(-1).max())
        neighbors=torch.zeros(self.n,degree,dtype=torch.long)
        g=torch.zeros(self.n,degree,dtype=torch.float64); b=torch.zeros_like(g)
        for i in range(self.n):
            js=torch.where(abs(y[i])>0)[0]
            neighbors[i,:len(js)]=js;g[i,:len(js)]=y[i,js].real;b[i,:len(js)]=y[i,js].imag
        self.register_buffer('neighbors',neighbors);self.register_buffer('g',g);self.register_buffer('b',b)

    def pack(self, x):
        return torch.cat((x[:,self.non,0],x[:,self.pq,1]),-1)

    def unpack(self, z):
        full=self.base.expand(len(z),-1,-1).clone()
        full[:,self.non,0]=z[:,:len(self.non)];full[:,self.pq,1]=z[:,len(self.non):]
        return full

    def power(self,x):
        other=x[:,self.neighbors]
        a=x[...,0,None]-other[...,0];v=x[...,1,None]*other[...,1]
        p=(v*(self.g*a.cos()+self.b*a.sin())).sum(-1)
        q=(v*(self.g*a.sin()-self.b*a.cos())).sum(-1)
        return torch.stack((p,q),-1)

    def forward(self,z):
        return self.pack(self.power(self.unpack(z)))

    def residual(self,z,spec):
        return spec-self(z)

    def independent_residual(self,z,spec,y):
        x=self.unpack(z);u=torch.polar(x[...,1],x[...,0])
        s=u*(u@y.T).conj()
        return spec-torch.cat((s.real[:,self.non],s.imag[:,self.pq]),-1)
