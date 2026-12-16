"""Понятные признаки для двух логистических формул."""
import numpy as np
import pandas as pd
from scipy import sparse

def design(f,categories):
    def v(col,default=0):
        return f[col].fillna(default).to_numpy(dtype=float)
    seen=v("seen_item"); ratio=v("price_vs_user_logcat_median_7d")
    qspecific=np.clip((v("q_words")-2)/4,0,1)
    numeric={
      "pctr_log_odds":np.clip(v("pctr_logit"),-12,12),
      "word_coverage_0_to_1":v("query_coverage"),
      "extra_prefix_coverage":np.maximum(0,v("prefix_coverage")-v("query_coverage")),
      "number_mismatch":(v("q_digits")>0)*(v("number_mismatch")>0),
      "has_query_number":v("q_digits")>0,
      "seen_item":seen,
      "item_view_log1p":np.log1p(v("user_item_views_7d")),
      "item_recency_log1p_when_seen":seen*np.log1p(np.maximum(0,v("user_item_hours_since_view"))),
      "user_views_log1p":np.log1p(v("user_views_7d")),
      "category_view_share":v("user_logcat_view_share_7d"),
      "history_present":v("user_history_present"),
      "history_price_missing":f.price_vs_user_logcat_median_7d.isna().to_numpy(),
      "price_above_history_logratio":np.maximum(0,ratio),
      "price_below_history_logratio":np.maximum(0,-ratio),
      "price_percentile_in_search":v("price_rank"),
      "zero_price":v("price")==0,
      "ad_age_log1p_days":np.log1p(np.maximum(0,v("item_age_days"))),
      "query_specificity_0_to_1":qspecific,
      "specificity_x_word_coverage":qspecific*v("query_coverage"),
      "specificity_x_seen_item":qspecific*seen,
      "coverage_x_seen_item":v("query_coverage")*seen,
      "query_size_log":np.log1p(v("search_size")),
      "title_words_log1p":np.log1p(v("title_words")),
    }
    names=list(numeric)
    num=np.column_stack(list(numeric.values()))
    num=np.nan_to_num(num,nan=0,posinf=12,neginf=-12)
    # Категория — явный контроль контекста, а не порядковое число.
    codes=pd.Categorical(f.category,categories=categories).codes
    good=codes>0
    cat=sparse.csr_matrix((np.ones(int(good.sum())),(np.flatnonzero(good),codes[good]-1)),shape=(len(f),len(categories)-1))
    names += [f"category={x:g}" for x in categories[1:]]
    return sparse.hstack([sparse.csr_matrix(num),cat],format="csr"),names
