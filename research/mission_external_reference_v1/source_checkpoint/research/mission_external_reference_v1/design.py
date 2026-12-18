"""Fixed six jobs and structural seed-field audit helpers."""
from copy import deepcopy

ACTORS=(('actor_seed22',10429173,20429173),('actor_seed33',10429273,20429273),
        ('actor_seed11',10429373,20429373))


def jobs():
    return [dict(id=f'{actor}_{arm}',actor=actor,scene_seed=scene,fault_seed=fault,
        DASR_enabled=enabled,episodes=48,horizon=600)
        for actor,scene,fault in ACTORS for arm,enabled in (('off',False),('on',True))]


def specification(template,job):
    if template['episodes']!=48 or template['horizon']!=600:
        raise ValueError('Unexpected native template scope')
    result=deepcopy(template)
    for key in ('actor','scene_seed','fault_seed','episodes','horizon'):
        result[key]=job[key]
    return result


def seed_fields(value,path=()):
    found=[]
    if isinstance(value,dict):
        for key,v in value.items():
            if key in ('scene_seed','fault_seed') and isinstance(v,int) and not isinstance(v,bool):
                found.append((path+(key,),v))
            found.extend(seed_fields(v,path+(key,)))
    elif isinstance(value,list):
        for i,v in enumerate(value):
            found.extend(seed_fields(v,path+(str(i),)))
    return found
