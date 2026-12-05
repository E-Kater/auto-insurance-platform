"""Pay-per-use tariff calculation and portfolio comparison."""

from pathlib import Path
import unittest
import sys

import pandas as pd

from scoring_views import calculate_portfolio
from usage_tariff import calculate_usage, portfolio_opportunity


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class UsageTariffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: pd.read_csv(ROOT / 'data' / f'{name}.csv')
                    for name in ('clients', 'policies', 'trips', 'telemetry', 'events')}
        _, cls.scores = calculate_portfolio(cls.data['clients'], cls.data['events'],
                                            cls.data['trips'], cls.data['telemetry'])
        cls.usage = calculate_usage(cls.data['clients'], cls.data['policies'], cls.data['trips'],
                                    cls.data['telemetry'], cls.scores)

    def test_usage_is_finite_and_compared_on_same_observed_days(self):
        self.assertEqual(len(self.usage), 7)
        self.assertTrue(self.usage[['moving_minutes', 'night_minutes', 'total_rub']].ge(0).all().all())
        self.assertTrue(self.usage.night_minutes.le(self.usage.moving_minutes).all())
        self.assertEqual(self.usage.set_index('client_id').observed_days.to_dict(),
                         {'C001': 3, 'C002': 4, 'C003': 4, 'C004': 3, 'C005': 3, 'C006': 2, 'C007': 3})
        self.assertTrue((self.usage.total_rub == self.usage.access_rub + self.usage.usage_rub).all())

    def test_night_is_selected_per_trip_and_portfolio_metrics_match_rows(self):
        row = self.usage.set_index('client_id').loc['C007']
        self.assertGreater(row.night_minutes, 0)
        aggregate = portfolio_opportunity(self.usage)
        self.assertAlmostEqual(aggregate['usage_total'], self.usage.total_rub.sum())
        self.assertEqual(aggregate['candidate_count'], int(self.usage.difference_rub.lt(0).sum()))

    def test_comparison_detail_and_monthly_equivalent_use_same_units(self):
        row = self.usage.iloc[0]
        self.assertAlmostEqual(row.monthly_equivalent_rub, row.total_rub * 30 / row.observed_days)
        self.assertAlmostEqual(row.annual_prorated_rub,
                               float(self.data['policies'].loc[self.data['policies'].client_id.eq(row.client_id), 'premium_rub'].iloc[-1]) * row.observed_days / 365)


if __name__ == '__main__':
    unittest.main()
