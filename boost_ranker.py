"""Exact validation metric, training labels, and configuration for LightGBM."""
import numpy as np
import pandas as pd
from linear_ranker import predict_score
from ranking_metric import NDCG10


class FastNDCG(NDCG10):
    def __init__(self,frame):
        self.tie=pd.factorize(frame.item_id,sort=True)[0]
        super().__init__(frame)
    def dcg(self,score):
        order=np.lexsort((self.tie,-np.asarray(score),self.groups))
        position=np.arange(len(order))-self.starts
        top=position<10
        return np.bincount(self.groups[order[top]],weights=self.y[order[top]]*self.discount[position[top]],minlength=int(self.groups.max())+1)


def group_sizes(frame):return frame.groupby('search_id',sort=False).size().to_numpy()
def training_spec(config,frame):
    rank=config['objective'] in ['lambdarank','rank_xendcg']
    mask=frame.groupby('search_id').target.transform('max').gt(0).to_numpy() if rank or config.get('active_only') else np.ones(len(frame),dtype=bool)
    selected=frame.loc[mask];labels=selected.target.to_numpy()
    if config['objective']=='cross_entropy':labels=labels/3
    if config['objective']=='rank_xendcg':labels=np.searchsorted([0,1,3],labels)
    weight=None
    if config.get('weight')=='equal_query':
        weight=1/selected.groupby('search_id').target.transform('size').to_numpy()
    if config.get('weight')=='idcg':
        ordered=selected.sort_values(['search_id','target'],ascending=[True,False]).copy()
        pos=ordered.groupby('search_id').cumcount()+1
        ordered['dcg']=np.where(pos<=10,ordered.target/np.log2(pos+1),0)
        ideal=ordered.groupby('search_id').dcg.sum()
        weight=1/selected.search_id.map(ideal).to_numpy()
    if weight is not None:weight=weight/weight.mean()
    return mask,labels,weight
def linear_batch(bundle,frame):
    return np.concatenate([predict_score(bundle,frame.iloc[i:i+100000]) for i in range(0,len(frame),100000)])
def rank_values(frame,values):
    return pd.Series(values).groupby(frame.search_id.reset_index(drop=True),sort=False).rank(pct=True).to_numpy()


def params(config):
    return dict(objective=config['objective'],metric='None',learning_rate=.04,num_leaves=15,
                min_data_in_leaf=150,lambda_l2=10.,feature_fraction=1.,max_bin=127,
                label_gain=[0,1,2,3],lambdarank_truncation_level=13,
                num_threads=6,seed=42,verbosity=-1,deterministic=True,force_col_wise=True)
