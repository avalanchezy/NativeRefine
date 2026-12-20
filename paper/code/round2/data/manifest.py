"""Small explicit manifests; no whole-dataset hash scans."""
import hashlib
import json


def validate_roles(rows):
    from .contracts import ROLES
    groups, frames, ids = {}, {}, set()
    for row in rows:
        role=row['role']
        if role not in ROLES: raise ValueError('unknown role')
        if row['id'] in ids: raise ValueError('duplicate case id')
        ids.add(row['id'])
        if row.get('official_split')=='test' and role!='TEST_NEW':
            raise ValueError('official test cannot become training/development data')
        key=(row['dataset'],row['group'])
        if key in groups and groups[key]!=role: raise ValueError('physical group crosses roles')
        groups[key]=role
        for frame in row['rgb']:
            frame_key=(row['dataset'],frame)
            if frame_key in frames and frames[frame_key]!=role: raise ValueError('frame crosses roles')
            frames[frame_key]=role
    return dict(cases=len(rows),groups=len(groups),unique_rgb=len(frames),
                roles={r:sum(x['role']==r for x in rows) for r in sorted({x['role'] for x in rows})})


def cache_key(*,frames,augmentation,preprocessing,weights,code):
    # Digest only this compact input identity, never scan model/image files.
    payload=json.dumps(dict(frames=frames,augmentation=augmentation,preprocessing=preprocessing,
                            weights=weights,code=code),sort_keys=True,separators=(',',':'))
    return hashlib.blake2b(payload.encode(),digest_size=16).hexdigest()
