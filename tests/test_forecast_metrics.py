import unittest
import torch
from molrelay.forecast_metrics import ForecastMetrics


class ForecastMetricTests(unittest.TestCase):
    def test_euclidean_average_not_mse_or_average_coordinates(self):
        metric=ForecastMetrics(1,2,2)
        target=torch.zeros(1,2,3,3)
        mask=torch.tensor([[True,True,False]])
        first=target.clone();first[0,0,0]=torch.tensor([3.,4.,0.]);first[0,1,:2,0]=2
        first[:,:,2]=float('nan')
        metric.update([0],0,first,target,mask)
        metric.update([0],1,-first,target,mask)
        result=metric.summary()
        self.assertEqual(result['per_lead_error'],[2.5,2.])
        self.assertEqual(result['ADE'],2.25);self.assertEqual(result['FDE'],2.)

    def test_equal_case_weight_and_sample_minimum_separate(self):
        metric=ForecastMetrics(2,2,1)
        target=torch.zeros(2,1,2,3);mask=torch.tensor([[True,False],[True,True]])
        for r,values in enumerate(([1.,3.],[5.,7.])):
            prediction=target.clone()
            prediction[:,:,0,0]=torch.tensor(values)[:,None]
            prediction[1,:,1,0]=values[1]
            metric.update([0,1],r,prediction,target,mask)
        result=metric.summary()
        self.assertEqual(result['ADE'],4.)
        self.assertEqual(result['minADE'],2.)

    def test_incomplete_or_invalid_predictions_raise(self):
        metric=ForecastMetrics(2,1,1)
        with self.assertRaisesRegex(ValueError,'incomplete'):metric.summary()
        q=torch.zeros(1,1,1,3)
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            metric.update([0],0,q+float('nan'),q,torch.ones(1,1,dtype=torch.bool))
