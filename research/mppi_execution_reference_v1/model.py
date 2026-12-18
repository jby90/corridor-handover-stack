"""Approximate native execution rollouts with controller-generated shocks."""
import torch


class RolloutModel:
    def __init__(self,environments,replicas,samples,horizon,device):
        self.E,self.M,self.K,self.H=environments,replicas,samples,horizon
        self.device=torch.device(device)
        self.first,self.second=torch.triu_indices(5,5,1,device=self.device)
        self.half=torch.tensor([[.6,1.5],[.6,1.5],[3.,0.],[3.,0.]],device=self.device)

    def expand(self,value):
        return value.repeat_interleave(self.M*self.K,dim=0)

    def prepare(self,context):
        self.context={key:torch.as_tensor(value,device=self.device,
                         dtype=torch.long if key=='delays' else torch.float32) for key,value in context.items()}
        c=self.context
        self.g=self.expand(c['gains'])[...,None]
        self.d=self.expand(c['delays'])
        self.target=self.expand(c['target'])
        self.slots=self.expand(c['slots'])
        self.nominal=self.expand(c['nominal']).reshape(-1,10)
        self.centers=self.expand(c['wall_centers'])
        self.angles=self.expand(c['wall_angles'])
        shape=(self.H,self.E,self.M,1,5)
        held=torch.rand(shape,device=self.device)<c['hold_probability'][None,:,None,None,:]
        noise=torch.randn((*shape,2),device=self.device)*c['sigma'][None,:,None,None,:,None]
        self.held=held.expand(-1,-1,-1,self.K,-1).reshape(self.H,-1,5)
        self.noise=noise.expand(-1,-1,-1,self.K,-1,-1).reshape(self.H,-1,5,2)
        state=torch.cat((c['positions'].reshape(self.E,10),c['velocities'].reshape(self.E,10),
                         c['queue'].reshape(self.E,30),c['cache'].reshape(self.E,10)),dim=-1)
        return state.repeat_interleave(self.M,dim=0)

    def dynamics(self,state,action,t):
        batch=len(state)
        p=state[:,:10].reshape(batch,5,2)
        v=state[:,10:20].reshape(batch,5,2)
        queue=state[:,20:50].reshape(batch,5,3,2)
        cache=state[:,50:60].reshape(batch,5,2)
        u=action.reshape(batch,5,2).clamp(-1,1)
        commands=torch.cat((queue,u[:,:,None]),dim=2)
        index=(3-self.d)[:,:,None,None].expand(-1,-1,1,2)
        delayed=commands.gather(2,index).squeeze(2)
        force=torch.where(self.held[t,:,:,None],cache,self.g*delayed+self.noise[t]).clamp(-1,1)
        v=v*.75
        points=[]
        for _ in range(3):
            v=v+force*(.1/3)
            speed=torch.linalg.vector_norm(v,dim=-1,keepdim=True)
            v=v*(.8/speed.clamp_min(1e-12)).clamp_max(1)
            p=(p+v*(.1/3)).clamp(-3,3)
            points.append(p)
        self.last_positions=torch.stack(points,dim=1)
        self.last_force=force
        return torch.cat((p.reshape(batch,10),v.reshape(batch,10),commands[:,:,1:].reshape(batch,30),force.reshape(batch,10)),dim=-1)

    def raw_cost(self,state,action,t):
        p=state[:,:10].reshape(-1,5,2)
        center=p.mean(dim=1)
        goal=(center-self.target).square().sum(-1)
        shape=((p-center[:,None])-self.slots).square().sum(-1).mean(-1)
        change=(action-self.nominal).square().sum(-1)
        points=torch.cat((self.last_positions,p[:,None]),dim=1)
        pair=torch.linalg.vector_norm(points[:,:,self.first]-points[:,:,self.second],dim=-1)-.14
        pair_penalty=torch.relu(.008-pair).square().sum((1,2))
        wc=torch.stack((self.centers[:,t],self.centers[:,t],self.centers[:,t],self.centers[:,t+1]),dim=1)
        wa=torch.stack((self.angles[:,t],self.angles[:,t],self.angles[:,t],self.angles[:,t+1]),dim=1)
        delta=points[:,:,:,None]-wc[:,:,None]
        cosine,sine=torch.cos(wa)[:,:,None],torch.sin(wa)[:,:,None]
        local=torch.stack((cosine*delta[...,0]+sine*delta[...,1],
                           -sine*delta[...,0]+cosine*delta[...,1]),dim=-1)
        q=local.abs()-self.half
        sdf=torch.linalg.vector_norm(q.clamp_min(0),dim=-1)+q.amax(-1).clamp_max(0)
        wall_gap=sdf-.07-(4/600)
        wall_penalty=torch.relu(.008-wall_gap).square().sum((1,2,3))
        cost=4*goal+8*shape+.05*change+50000*(pair_penalty+wall_penalty)
        if t==self.H-1:cost=cost+20*goal+10*shape
        return cost

    def cost(self,state,action,t):
        raw=self.raw_cost(state,action,t).reshape(self.E,self.M,self.K)
        return raw.mean(1,keepdim=True).expand(-1,self.M,-1).reshape(-1)
