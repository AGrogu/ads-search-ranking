"""Контракт подготовки, сохранения и формирования итогового ответа."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from linear_data import load_features
from linear_ranker import fit_model,predict_score,align_submission
from ranking_metric import NDCG10


def tiny_source():
    rows=[]
    for query in range(12):
        for item in range(6):
            rows.append(dict(search_id=f"q{query:02}",item_id=f"i{item}",day=query%3,
                query="ёж 16",title="Ёж-16" if item%2 else "Другой товар 12",
                category=2 if query%2 else 5,pctr=.03+.04*item,price=100+item*20,
                item_age_days=item*3,user_item_views_7d=int(item==5),user_views_7d=10,
                user_item_hours_since_view=2 if item==5 else np.nan,
                user_history_present=1,user_logcat_view_share_7d=.5,
                price_vs_user_logcat_median_7d=np.log((100+item*20)/150),
                target=3 if item==5 else int(item==3)))
    return pd.DataFrame(rows)


class LinearTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)
        self.source=tiny_source()
        self.source.to_csv(self.path/'train.csv.gz',index=False)
        self.frame,self.digest=load_features(self.path/'train.csv.gz',self.path/'cache')
    def tearDown(self):self.tmp.cleanup()

    def test_text_numbers_and_group_ranks(self):
        match=self.frame.loc[self.frame.item_id.eq('i1')].iloc[0]
        self.assertEqual(match.query_coverage,1)
        self.assertEqual(match.number_mismatch,0)
        mismatch=self.frame.loc[self.frame.item_id.eq('i0')].iloc[0]
        self.assertEqual(mismatch.number_mismatch,1)
        self.assertEqual(match.search_size,6)
        self.assertAlmostEqual(match.price_rank,2/6)
        again,digest=load_features(self.path/'train.csv.gz',self.path/'cache')
        self.assertEqual(self.digest,digest)
        pd.testing.assert_frame_equal(self.frame,again)

    def test_saved_numeric_model_reproduces_unknown_category_scores(self):
        bundle=fit_model(self.frame,negative_limit=20)
        test=self.frame.drop(columns='target').copy()
        test['category']=999
        a=predict_score(bundle,test)
        b=predict_score(json.loads(json.dumps(bundle)),test)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(((a>=0)&(a<=3)).all())

    def test_submission_uses_template_order_and_rejects_nonfinite(self):
        sample=self.frame[['search_id','item_id']].iloc[::-1]
        sample.to_csv(self.path/'sample.csv',index=False)
        score=np.arange(len(self.frame),dtype=float)
        out=align_submission(self.frame,self.path/'sample.csv',score)
        self.assertEqual(out.item_id.tolist(),sample.item_id.tolist())
        self.assertEqual(out.score.tolist(),score[::-1].tolist())
        score[0]=np.inf
        with self.assertRaises(ValueError):align_submission(self.frame,self.path/'sample.csv',score)

    def test_metric_linear_contact_and_lexical_tie(self):
        frame=pd.DataFrame({'search_id':['q','q','z'],'item_id':['b','a','a'],'target':[1,3,0]})
        self.assertEqual(NDCG10(frame)(np.zeros(3)),1.)
        expected=(1+3/np.log2(3))/(3+1/np.log2(3))
        self.assertAlmostEqual(NDCG10(frame)(np.array([2.,1.,0.])),expected)


if __name__=='__main__':unittest.main()
