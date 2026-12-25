import unittest
import json
import numpy as np
import pandas as pd
from forecast import OUT, predict, fit, validate
from advanced import History, features, XB, targets


class ModelTest(unittest.TestCase):
    def test_grid(self):
        model = dict(base=[0,0],rho=0,clubs={})
        p,x,y,score = predict(model,'a','b')
        self.assertAlmostEqual(sum(p[:3]),1)
        self.assertAlmostEqual(p[0],p[2])
        self.assertAlmostEqual(p[4],1-5*np.exp(-2))
        self.assertAlmostEqual(p[6],(1-np.exp(-1))**2)
        model['rho'] = -.06
        q = predict(model,'a','b')[0]
        self.assertGreater(q[1],p[1])
        self.assertAlmostEqual(p[4],q[4])

    def test_same_day_no_leakage(self):
        d=pd.DataFrame([
            ['2024-01-01',1,'A','B',2,0],
            ['2024-01-01',1,'A','C',3,1],
            ['2024-01-02',1,'A','B',0,0]],
            columns=['day','league','home','away','x','y'])
        d.day=pd.to_datetime(d.day)
        original,_=features(d)
        d.loc[0,['x','y']]=[12,4]
        mutated,_=features(d)
        np.testing.assert_array_equal(original[:2],mutated[:2])
        self.assertFalse(np.array_equal(original[2],mutated[2]))

    def test_outputs(self):
        df = pd.read_csv(OUT/'predictions.csv')
        self.assertTrue((df.day>df.trained_to).all())
        self.assertTrue(np.allclose(df[['p_home','draw','p_away']].sum(axis=1),1))
        with self.assertRaises(ValueError):
            fit(df,df.day.min())
        with self.assertRaises(ValueError):
            validate(pd.concat([df,df]))
        self.assertTrue((pd.to_datetime(df.day)>pd.to_datetime(df.xgb_trained_to)).all())
        self.assertTrue(np.allclose(df[['p_home_xgb','draw_xgb','p_away_xgb']].sum(axis=1),1,atol=1e-6))
        self.assertTrue(np.isfinite(df[[k+'_xgb' for k in XB]]).all().all())
        pack=json.loads((OUT/'model.json').read_text())
        self.assertEqual(pack['advanced']['count'],len(df))
        for m in pack['fixtures']['matches']:
            self.assertIn(m['home'],pack['leagues'][m['league']]['teams'])
            self.assertIn(m['away'],pack['leagues'][m['league']]['teams'])
            self.assertGreaterEqual(m['date'], pack['fixtures']['as_of'])
        models = pack['leagues']
        self.assertEqual(len(models),5)
        for m in models.values():
            for h in m['teams']:
                for a in m['teams']:
                    if a==h:
                        continue
                    p = predict(m,h,a)[0]
                    self.assertTrue(all(0<v<1 for v in p))
                    self.assertGreater(p[3],p[4])
                    self.assertGreater(p[4],p[5])
                    xb=m['xgb'][h][a]
                    self.assertAlmostEqual(sum(xb[:3]),1,places=5)
                    self.assertTrue(all(0<=v<=1 for v in xb))


if __name__=='__main__':
    unittest.main()
