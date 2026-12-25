import unittest
import json
import numpy as np
import pandas as pd
from forecast import OUT, predict, fit, validate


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

    def test_outputs(self):
        df = pd.read_csv(OUT/'predictions.csv')
        self.assertTrue((df.day>df.trained_to).all())
        self.assertTrue(np.allclose(df[['p_home','draw','p_away']].sum(axis=1),1))
        with self.assertRaises(ValueError):
            fit(df,df.day.min())
        with self.assertRaises(ValueError):
            validate(pd.concat([df,df]))
        models = json.loads((OUT/'model.json').read_text())['leagues']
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


if __name__=='__main__':
    unittest.main()
