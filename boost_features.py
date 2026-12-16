"""Расширение признаков поискового намерения. IDF обучается только на прошлом."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from linear_data import load_features,sha256_file

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
CACHE=WORK/'boost-enriched'
LINEAR_CACHE=WORK/'linear-ranker'
ALIASES={'айфон':'iphone','айпад':'ipad','макбук':'macbook','эппл':'apple',
         'самсунг':'samsung','сяоми':'xiaomi','ксяоми':'xiaomi','ксиаоми':'xiaomi',
         'редми':'redmi','хуавей':'huawei','хонор':'honor','плейстейшен':'playstation',
         'плейстейшн':'playstation','бмв':'bmw','фольксваген':'volkswagen',
         'мерседес':'mercedes','тойота':'toyota','ниссан':'nissan','хонда':'honda',
         'ваз':'vaz','лада':'lada','нива':'niva','гб':'gb','гбайт':'gb','тб':'tb'}
BRANDS=set(ALIASES.values())|{'asus','acer','lenovo','nokia','oppo','vivo','sony','lg','audi','ford','renault','skoda','kia','hyundai','mercedes','volvo','mitsubishi'}
ACCESSORY=('чех','кабел','заряд','держат','адапт','пленк','плёнк','креплен')
TEXT_EXTRA=['canon_coverage','canon_prefix_coverage','canon_jaccard','canon_phrase',
            'first_term_match','last_term_match','canon_title_length','title_query_length_ratio',
            'numeric_coverage','missing_numeric_count','extra_numeric_count',
            'model_coverage','model_missing','brand_match','brand_conflict',
            'memory_match','memory_conflict','accessory_mismatch','used_mentioned','new_mentioned',
            'damage_mentioned','query_has_without','char_cosine']
CORPUS_EXTRA=['bm25','idf_coverage','idf_missing_weight','tfidf_cosine','prefix_idf_coverage','query_mean_idf','query_rare_idf',
              'query_log_frequency','item_log_frequency','logprice_vs_category','logage_vs_category']


@lru_cache(maxsize=180000)
def canonical(text):
    raw=str(text).lower().replace('ё','е').replace('[скрыто]',' ')
    words=[];models=set()
    for token in re.findall(r'[a-zа-я0-9]+',raw):
        parts=re.findall(r'[a-zа-я]+|\d+',token)
        normalized=[ALIASES.get(p,p) for p in parts]
        words.extend(normalized)
        if any(p.isdigit() for p in parts) and any(not p.isdigit() for p in parts):
            models.add(''.join(normalized))
    tokens=frozenset(words)
    numbers=frozenset(t for t in tokens if t.isdigit())
    prefixes=frozenset(t[:5] for t in tokens)
    brands=tokens&BRANDS
    memory=frozenset(re.findall(r'(\d{1,4})\s*(?:gb|гб|гбайт)\b',raw))
    accessory=any(t.startswith(ACCESSORY) for t in tokens)
    return tuple(words),tokens,numbers,prefixes,frozenset(models),brands,memory,accessory,' '.join(words)


def extra_row(query,title):
    qw,q,qn,qp,qm,qb,qmem,qa,qnorm=canonical(query)
    tw,t,tn,tp,tm,tb,tmem,ta,tnorm=canonical(title)
    return [len(q&t)/max(1,len(q)),len(qp&tp)/max(1,len(qp)),len(q&t)/max(1,len(q|t)),
            float(bool(qnorm) and qnorm in tnorm),float(bool(qw) and qw[0] in t),float(bool(qw) and qw[-1] in t),
            len(tw),len(tw)/max(1,len(qw)),len(qn&tn)/max(1,len(qn)),len(qn-tn),len(tn-qn),
            len(qm&tm)/max(1,len(qm)),len(qm-tm),float(bool(qb&tb)),float(bool(qb) and bool(tb) and not qb&tb),
            float(bool(qmem) and bool(qmem&tmem)),float(bool(qmem) and bool(tmem) and not qmem&tmem),
            float(ta and not qa),float('б у' in tnorm or 'бу' in t),float(any(x.startswith('нов') for x in t)),
            float(any(x.startswith(('нерабоч','неисправ','ремонт')) for x in t)),float('без' in q)]


def base_frame(name):
    f,_=load_features(ROOT/'data'/f'{name}.csv.gz',LINEAR_CACHE)
    g=f.groupby('search_id',sort=False)
    f['log_price']=np.log1p(f.price.clip(lower=0))
    f['log_age']=np.log1p(f.item_age_days.clip(lower=0))
    f['log_views']=np.log1p(f.user_views_7d.clip(lower=0))
    f['log_item_views']=np.log1p(f.user_item_views_7d.clip(lower=0))
    f['item_view_share']=f.user_item_views_7d/f.user_views_7d.replace(0,np.nan)
    f['item_recency']=np.log1p(f.user_item_hours_since_view.clip(lower=0))
    f['cat_recency']=np.log1p(f.user_logcat_hours_since_view.clip(lower=0))
    f['price_rank']=g.price.rank(pct=True)
    f['age_rank']=g.item_age_days.rank(pct=True)
    f['pctr_rank']=g.pctr.rank(pct=True)
    f['pctr_gap']=f.pctr-g.pctr.transform('max')
    f['price_vs_query_log']=f.log_price-g.log_price.transform('median')
    f['age_vs_query_log']=f.log_age-g.log_age.transform('median')
    f['price_log_spread']=g.log_price.transform('std')
    f['price_history_above']=f.price_vs_user_logcat_median_7d.clip(lower=0)
    f['price_history_below']=(-f.price_vs_user_logcat_median_7d).clip(lower=0)
    f['history_price_missing']=f.price_vs_user_logcat_median_7d.isna().astype('float32')
    f['price_zero']=f.price.eq(0).astype('float32')
    f['seen_strength']=f.log_item_views/(1+f.item_recency.fillna(0))
    f['specificity_x_match']=f.q_words.clip(upper=8)*f.query_coverage
    f['specificity_x_seen']=f.q_words.clip(upper=8)*f.seen_item
    return f


def prepare_local(name):
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/f'{name}-local.pkl'
    metadata=CACHE/f'{name}-local.json'
    signature=dict(source=sha256_file(ROOT/'data'/f'{name}.csv.gz'),code=sha256_file(Path(__file__)))
    if path.exists() and metadata.exists() and json.loads(metadata.read_text())==signature:
        print('LOCAL CACHE',name,flush=True);return pd.read_pickle(path)
    f=base_frame(name)
    texts=pd.read_csv(ROOT/'data'/f'{name}.csv.gz',usecols=['search_id','item_id','query','title'],dtype='string')
    assert f[['search_id','item_id']].equals(texts[['search_id','item_id']])
    queries=texts['query'].fillna('');titles=texts.title.fillna('')
    values=[];qnorm=[];tnorm=[]
    for i,(query,title) in enumerate(zip(queries,titles)):
        values.append(extra_row(query,title))
        qnorm.append(canonical(query)[-1]);tnorm.append(canonical(title)[-1])
        if (i+1)%200000==0:print('ATTRIBUTES',name,i+1,flush=True)
    extra=pd.DataFrame(values,columns=TEXT_EXTRA[:-1],dtype='float32')
    del values,texts
    canonical.cache_clear()
    f=pd.concat([f,extra],axis=1);del extra
    f['query_text']=pd.Series(qnorm,dtype='string');f['title_text']=pd.Series(tnorm,dtype='string')
    del qnorm,tnorm
    # Символьная близость не обучается на test и помогает с частями написания/окончаниями.
    hasher=HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),n_features=2**18,
                            binary=True,alternate_sign=False,norm='l2',dtype=np.float32)
    qcodes,unique=pd.factorize(f.query_text,sort=False)
    qmatrix=hasher.transform(unique)
    similarity=np.empty(len(f),dtype='float32')
    for start in range(0,len(f),100000):
        stop=min(start+100000,len(f))
        title_matrix=hasher.transform(f.title_text.iloc[start:stop])
        similarity[start:stop]=np.asarray(qmatrix[qcodes[start:stop]].multiply(title_matrix).sum(axis=1)).ravel()
        print('CHAR',name,stop,flush=True)
    f['char_cosine']=similarity
    g=f.groupby('search_id',sort=False)
    for col in ['canon_coverage','canon_prefix_coverage','char_cosine','numeric_coverage']:
        f[col+'_rank']=g[col].rank(pct=True).astype('float32')
        f[col+'_gap']=f[col]-g[col].transform('max')
    f['query_mean_match']=g.canon_coverage.transform('mean')
    f['query_match_spread']=g.canon_coverage.transform('std')
    f.to_pickle(path);metadata.write_text(json.dumps(signature))
    return f


def fit_corpus(frame):
    df=Counter();prefix_df=Counter();total=0
    titles=frame.title_text.drop_duplicates()
    for i,title in enumerate(titles):
        words=str(title).split();df.update(set(words));prefix_df.update({x[:5] for x in words});total+=len(words)
        if (i+1)%300000==0:print('CORPUS',i+1,flush=True)
    n=len(titles)
    idf={k:float(np.log(1+(n-v+.5)/(v+.5))) for k,v in df.items()}
    pidf={k:float(np.log(1+(n-v+.5)/(v+.5))) for k,v in prefix_df.items()}
    query_counts=frame[['search_id','query_text']].drop_duplicates().query_text.value_counts().to_dict()
    item_counts=frame.item_id.value_counts().to_dict()
    category=frame.groupby('category').agg(logprice=('log_price','median'),logage=('log_age','median')).to_dict('index')
    return dict(idf=idf,pidf=pidf,default=float(np.log(1+(n+.5)/.5)),avg_length=total/max(1,n),
                query_counts=query_counts,item_counts=item_counts,category=category,n_titles=n)


@lru_cache(maxsize=180000)
def split_text(text):return tuple(str(text).split())


def corpus_features(frame,corpus):
    rows=[];idf=corpus['idf'];pidf=corpus['pidf'];default=corpus['default'];avg=corpus['avg_length']
    for i,(query,title) in enumerate(zip(frame.query_text,frame.title_text)):
        qw=split_text(query);tw=split_text(title);q=set(qw);t=set(tw);counts=Counter(tw)
        weights={w:idf.get(w,default) for w in q};den=sum(weights.values())
        shared=q&t
        bm=sum(weights[w]*counts[w]*2.2/(counts[w]+1.2*(.25+.75*len(tw)/max(1,avg))) for w in shared)
        cover=sum(weights[w] for w in shared)/max(1e-6,den)
        missing=sum(weights[w] for w in q-t)
        qw_norm=np.sqrt(sum(w*w for w in weights.values()))
        tw_weights={w:idf.get(w,default) for w in t}
        tw_norm=np.sqrt(sum(w*w for w in tw_weights.values()))
        cosine=sum(weights[w]*tw_weights[w] for w in shared)/max(1e-6,qw_norm*tw_norm)
        qp={w[:5] for w in q};tp={w[:5] for w in t}
        pden=sum(pidf.get(w,default) for w in qp)
        pcover=sum(pidf.get(w,default) for w in qp&tp)/max(1e-6,pden)
        rows.append([bm,cover,missing,cosine,pcover,den/max(1,len(q)),max(weights.values(),default=0)])
        if (i+1)%500000==0:print('IDF FEATURES',i+1,flush=True)
    split_text.cache_clear()
    x=pd.DataFrame(rows,columns=CORPUS_EXTRA[:7],index=frame.index,dtype='float32')
    x['query_log_frequency']=np.log1p(frame.query_text.map(corpus['query_counts']).fillna(0)).astype('float32')
    x['item_log_frequency']=np.log1p(frame.item_id.map(corpus['item_counts']).fillna(0)).astype('float32')
    price={k:v['logprice'] for k,v in corpus['category'].items()}
    age={k:v['logage'] for k,v in corpus['category'].items()}
    x['logprice_vs_category']=(frame.log_price-frame.category.map(price)).astype('float32')
    x['logage_vs_category']=(frame.log_age-frame.category.map(age)).astype('float32')
    g=x.groupby(frame.search_id,sort=False)
    for col in ['bm25','idf_coverage','tfidf_cosine','prefix_idf_coverage']:
        x[col+'_rank']=g[col].rank(pct=True).astype('float32')
        x[col+'_gap']=(x[col]-g[col].transform('max')).astype('float32')
    return x


def model_features(frame,extra=None,use_local=True):
    drop=['search_id','item_id','target','day','location_id','query_text','title_text']
    x=frame.drop(columns=drop,errors='ignore').copy()
    if not use_local:
        excluded=[c for c in x if c in TEXT_EXTRA or c.startswith(('canon_','char_cosine','numeric_coverage_')) or c in ['query_mean_match','query_match_spread']]
        x=x.drop(columns=excluded,errors='ignore')
    if extra is not None:x=pd.concat([x,extra],axis=1)
    x=x.replace([np.inf,-np.inf],np.nan)
    for col in x:
        if col!='category':x[col]=x[col].astype('float32')
    return x


if __name__=='__main__':
    for name in ['train','test']:
        f=prepare_local(name)
        print('PREPARED',name,len(f),len(f.columns),flush=True)
        del f
