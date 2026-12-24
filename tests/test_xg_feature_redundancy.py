import unittest

import numpy as np

from touchline.models.xg_logistic import LogisticXG


class FeatureRedundancyTests(unittest.TestCase):
    def test_actual_fit_reports_equal_and_signed_columns(self):
        x=np.array([[-2.,-4.,2.,5.],[-1.,-2.,1.,5.],[1.,2.,-1.,5.],[2.,4.,-2.,5.]])
        model=LogisticXG(epochs=5).fit(x,np.array([0.,0.,1.,1.]))
        self.assertEqual(model.design_redundancy_['constant_columns'],[3])
        group,=model.design_redundancy_['duplicate_groups']
        self.assertEqual(group['columns'], [0, 1, 2])
        self.assertEqual(group['signs'], [1, 1, -1])
        self.assertAlmostEqual(group['effective_l2_multiplier'],1/3)

    def test_duplicate_parameters_change_penalty_without_changing_rank(self):
        # Closed form minimization of sum(beta^2) subject to sum(beta)=b.
        # For k equal columns this is b^2/k, not b^2.
        b=3.
        k=4
        self.assertAlmostEqual(sum((b/k)**2 for _ in range(k)), b*b/k)
        x=np.array([-2.,-1.,1.,2.])[:,None]
        model=LogisticXG(epochs=2).fit(np.repeat(x,k,axis=1),np.array([0.,0.,1.,1.]))
        self.assertEqual(model.design_redundancy_['duplicate_groups'][0]['effective_l2_multiplier'],.25)

    def test_nonidentical_columns_are_not_grouped(self):
        x=np.array([[0.,0.],[1.,1.],[2.,4.],[3.,9.]])
        model=LogisticXG(epochs=2).fit(x,np.array([0.,0.,1.,1.]))
        self.assertEqual(model.design_redundancy_['duplicate_groups'],[])
