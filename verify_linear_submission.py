"""Независимая проверка CSV и декодирование всех упакованных top-10."""
import base64
import hashlib
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from linear_data import KEYS


def canonical_keys(keys):
    result=keys.sort_values(KEYS).reset_index(drop=True)
    grouped=result.groupby('search_id',sort=False)
    sizes=grouped.size().to_numpy()
    result['position']=grouped.cumcount()
    return result,sizes


def fingerprint(keys):
    h=hashlib.sha256()
    for query,item in keys[KEYS].itertuples(index=False,name=None):
        h.update(f'{len(query)}:{query}{len(item)}:{item}'.encode('utf-8'))
    return h.hexdigest()


def decode(path,expected_fingerprint,sizes):
    lines=Path(path).read_text(encoding='ascii').splitlines()
    if len(lines)!=3 or lines[0]!='BOOTCAMP-TOP10-1' or lines[1]!=expected_fingerprint:
        raise ValueError('Неверные заголовок, число строк или fingerprint test')
    dtype='u1' if sizes.max()<=256 else '<u2' if sizes.max()<=65536 else '<u4'
    indices=np.frombuffer(zlib.decompress(base64.b64decode(lines[2],validate=True)),dtype=dtype)
    top=np.minimum(sizes,10)
    if len(indices)!=top.sum():raise ValueError('Неверное число упакованных позиций')
    start=0
    for n,k in zip(sizes,top):
        part=indices[start:start+k];start+=k
        if (part>=n).any() or len(np.unique(part))!=k:
            raise ValueError('Некорректные или повторяющиеся позиции объявления')
    return indices,top


def top_indices(canonical,scores):
    ranked=canonical.merge(scores,on=KEYS,how='left',sort=False,validate='one_to_one')
    if ranked.score.isna().any():raise ValueError('Не все score найдены')
    ranked=ranked.sort_values(['search_id','score','item_id'],ascending=[True,False,True])
    return ranked.groupby('search_id',sort=False).head(10).position.to_numpy()
