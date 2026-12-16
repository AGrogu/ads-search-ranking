"""Проверки новых признаков, отсутствия будущего IDF и полной ranking-поправки."""
import unittest
import lightgbm as lgb
import numpy as np
import pandas as pd
from boost_features import canonical,extra_row,fit_corpus,corpus_features,TEXT_EXTRA,model_features
from boost_ranker import FastNDCG,training_spec
from ranking_metric import NDCG10


class BoostTest(unittest.TestCase):
    def test_query_weights_and_ordinal_gain_do_not_change_original_labels(self):
        f=pd.DataFrame({'search_id':['a']*3+['b']*2,'target':[0,1,3,0,0]})
        mask,y,w=training_spec(dict(objective='cross_entropy',active_only=True,weight='idcg'),f)
        self.assertEqual(mask.tolist(),[True,True,True,False,False])
        np.testing.assert_allclose(y,[0,1/3,1])
        self.assertTrue(np.isfinite(w).all() and (w>0).all())
        _,ordinal,_=training_spec(dict(objective='rank_xendcg'),f)
        self.assertEqual(ordinal.tolist(),[0,1,2])
        self.assertEqual(f.target.tolist(),[0,1,3,0,0])
    def test_alias_memory_and_accessory_features(self):
        values=dict(zip(TEXT_EXTRA,extra_row('айфон 13 128гб','Apple iPhone13 128 GB')))
        self.assertEqual(values['canon_coverage'],1.)
        self.assertEqual(values['memory_match'],1.)
        self.assertEqual(values['memory_conflict'],0.)
        other=dict(zip(TEXT_EXTRA,extra_row('iphone 13','Чехол для iPhone 14')))
        self.assertEqual(other['accessory_mismatch'],1.)
        self.assertEqual(other['missing_numeric_count'],1.)
        self.assertTrue(np.isfinite(extra_row('','')).all())

    def test_idf_counts_unique_titles_and_never_learns_future_tokens(self):
        frame=pd.DataFrame({'search_id':['a','b'],'item_id':['i','j'],'title_text':['телефон 13','чехол 13'],
                            'query_text':['телефон','чехол'],'category':[2,2],
                            'log_price':[2.,1.],'log_age':[1.,2.]})
        a=fit_corpus(frame);b=fit_corpus(pd.concat([frame,frame],ignore_index=True))
        self.assertEqual(a['idf'],b['idf'])
        future=frame.iloc[:1].copy();future['query_text']='будущееслово';future['title_text']='будущееслово'
        features=corpus_features(future,a)
        self.assertNotIn('будущееслово',a['idf'])
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_fast_metric_has_identical_ties_and_linear_gains(self):
        rng=np.random.default_rng(42)
        f=pd.DataFrame({'search_id':np.repeat(['a','b','c'],12),
                        'item_id':list('lkjihgfedcba')*3,'target':rng.choice([0,1,3],36)})
        for score in [np.zeros(36),rng.integers(0,4,36),rng.normal(size=36)]:
            self.assertAlmostEqual(FastNDCG(f)(score),NDCG10(f)(score),places=14)

    def test_residual_native_eval_needs_baseline_added_at_predict(self):
        x=pd.DataFrame({'x':np.tile(np.arange(12),3)})
        y=np.tile([0,1,0,3,0,0,1,0,0,0,0,0],3)
        frame=pd.DataFrame({'search_id':np.repeat(['a','b','c'],12),'item_id':list('abcdefghijkl')*3,'target':y})
        base=np.linspace(-4,4,len(x))
        metric=FastNDCG(frame)
        train=lgb.Dataset(x,label=y,group=[12]*3,init_score=base)
        valid=lgb.Dataset(x,label=y,group=[12]*3,init_score=base)
        model=lgb.train(dict(objective='lambdarank',label_gain=[0,1,2,3],metric='None',
                             min_data_in_leaf=1,num_leaves=3,verbosity=-1,num_threads=2),
                         train,num_boost_round=3,valid_sets=[valid],feval=metric.evaluate)
        self.assertAlmostEqual(metric(base+model.predict(x)),model.best_score['valid_0']['ndcg10_exact'],places=12)


if __name__=='__main__':unittest.main()
