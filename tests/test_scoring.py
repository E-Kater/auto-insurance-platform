"""Risk boundaries, real telemetry aggregation, recommendation fit and quotes."""

from pathlib import Path
import unittest

import pandas as pd

from src.scoring import (WEIGHTS, build_features, build_feature_table, explain, recommend_product,
                         score_client, score_portfolio, simulate_transition)

ROOT = Path(__file__).resolve().parents[1]


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clients = pd.read_csv(ROOT / 'data/clients.csv')
        cls.policies = pd.read_csv(ROOT / 'data/policies.csv').set_index('client_id')
        cls.trips = pd.read_csv(ROOT / 'data/trips.csv')
        cls.events = pd.read_csv(ROOT / 'data/events.csv')
        cls.telemetry = pd.read_csv(ROOT / 'data/telemetry.csv')
        cls.features = build_feature_table(cls.events, cls.trips, cls.clients.client_id, telemetry_df=cls.telemetry)

    def row(self, client_id):
        return self.features.loc[self.features.client_id.eq(client_id)].iloc[0]

    def test_features_use_all_client_samples_not_just_speeding_events(self):
        original = self.events.copy(deep=True)
        row = build_features(self.events, self.trips, 'C001', telemetry_df=self.telemetry).iloc[0]
        ids = self.trips.loc[self.trips.client_id.eq('C001'), 'trip_id']
        speeds = self.telemetry.loc[self.telemetry.trip_id.isin(ids), 'speed_kmh']
        self.assertEqual(row.n_speeding, 0)
        self.assertAlmostEqual(row.max_speed, speeds.max())
        self.assertAlmostEqual(row.mean_speed, speeds.mean())
        self.assertEqual((row.n_trips, row.n_rain_trips), (3, 1))
        self.assertEqual(self.row('C003').n_speeding, 62)
        self.assertEqual(self.row('C005').n_crash, 1)
        pd.testing.assert_frame_equal(original, self.events)

    def test_scores_common_cohort_and_contributions_add_up(self):
        result = score_portfolio(self.clients, self.events, self.trips, telemetry_df=self.telemetry)
        self.assertEqual(len(result), 7)
        self.assertEqual(result.loc[result.client_id.eq('C001'), 'risk'].item(), 0)
        self.assertGreater(result.loc[result.client_id.eq('C003'), 'risk'].item(), 60)
        self.assertTrue(result.risk.between(0, 100).all())
        for client_id in self.clients.client_id:
            row = self.row(client_id)
            score = score_client(row)
            self.assertAlmostEqual(sum(score['contributions'].values()), score['risk'])
            independent = build_features(self.events, self.trips, client_id, telemetry_df=self.telemetry).iloc[0]
            self.assertAlmostEqual(score_client(independent)['risk'], score['risk'])

    def test_minmax_matches_formula_without_client_offsets(self):
        values = self.features[list(WEIGHTS)].astype(float)
        scaled = (values - values.min()) / (values.max() - values.min()).replace(0, 1)
        raw = scaled.fillna(0).mul(pd.Series(WEIGHTS)).sum(axis=1)
        expected = 100 * (raw - raw.min()) / (raw.max() - raw.min())
        for index, row in self.features.iterrows():
            row.attrs = self.features.attrs.copy()
            self.assertAlmostEqual(score_client(row)['risk'], expected.iloc[index])

    def test_tariff_boundaries(self):
        for risk in (0, 29.9, 30, 60, 60.1, 100):
            values = {name: 0. for name in WEIGHTS}
            remaining = risk
            for name, weight in WEIGHTS.items():
                values[name] = min(remaining / weight, 1)
                remaining -= values[name] * weight
            row = pd.Series(values)
            row.attrs['normalization'] = {'min': dict.fromkeys(WEIGHTS, 0), 'max': dict.fromkeys(WEIGHTS, 1),
                                          'raw_min': 0, 'raw_max': 100}
            score = score_client(row)
            self.assertAlmostEqual(score['risk'], risk)
            self.assertAlmostEqual(score['discount_pct'], -15 * (30-risk)/30 if risk < 30 else 0)
            self.assertAlmostEqual(score['loading_pct'], 25 * (risk-60)/40 if risk > 60 else 0)

    def test_recommendations_target_need_instead_of_risk_based_upsell(self):
        for client_id in self.clients.client_id:
            row = self.row(client_id)
            client = self.clients.loc[self.clients.client_id.eq(client_id)].iloc[0]
            rec = recommend_product(row, score_client(row), client, self.policies.loc[client_id])
            self.assertEqual(rec['confidence'], .3)
            self.assertEqual(rec['transition_potential'], client_id in ('C001', 'C003', 'C005', 'C006', 'C007'))
            if client_id == 'C001':
                self.assertEqual((rec['recommended_product'], rec['upsell']), ('premier_plus', True))
                self.assertIn('Аккуратное', rec['reason'])
            elif client_id == 'C003':
                self.assertEqual((rec['recommended_product'], rec['upsell']), ('premier', False))
                self.assertIn('превышениями', rec['reason'])
                self.assertIn('ночной', rec['reason'])
                self.assertEqual(rec['recommended_services'][0]['annual_price_rub'], 0)
                self.assertEqual(rec['transition_option'], 'Ночная помощь')
            elif client_id in ('C002', 'C004'):
                self.assertEqual((rec['recommended_product'], rec['upsell']), ('base', False))
            else:
                self.assertEqual(rec['recommended_product'], 'premier_plus')
                self.assertIn('ДТП', rec['reason'])
                self.assertIn('будущ', rec['reason'])
                self.assertFalse(rec['upsell'])
                self.assertIn('продлении', rec['transition_timing'])
        for n_trips, confidence in ((4, .3), (5, .6), (9, .6), (10, .9)):
            row = self.row('C001').copy(); row['n_trips'] = n_trips
            self.assertEqual(recommend_product(row, score_client(row), {'product': 'base'}, {})['confidence'], confidence)
        row = self.row('C004')
        reason = recommend_product(row, {'risk': 70}, {'product': 'base'}, {})['reason']
        self.assertIn('резкими манёврами', reason)
        self.assertNotIn('превышениями скорости (0)', reason)
        # A paid service already included in the policy is not a new opportunity.
        row = self.row('C003')
        rec = recommend_product(row, score_client(row), {'product': 'premier_plus'}, {})
        self.assertFalse(rec['transition_potential'])
        # The three generic optional catalogue services do not qualify C002.
        row = self.row('C002')
        rec = recommend_product(row, score_client(row), {'product': 'base'}, {})
        self.assertTrue(rec['optional_services'])
        self.assertFalse(rec['transition_potential'])

    def test_explanation_zero_and_top_three(self):
        row = self.row('C003'); score = score_client(row)
        text = explain(row, score['contributions'])
        self.assertEqual(text.count('Риск +'), 3)
        self.assertIn('62 превышений', text)
        self.assertIn('17 резких торможений', text)
        self.assertIn('ночной езды', text)
        self.assertNotIn('speeding', text)
        row = self.row('C001')
        self.assertIn('аккуратное', explain(row, score_client(row)['contributions']))

    def test_empty_missing_telemetry_and_constant_cohort(self):
        empty = self.events.iloc[:0]
        features = build_feature_table(empty, self.trips, self.clients.client_id,
                                       telemetry_df=self.telemetry.iloc[:0])
        self.assertTrue(features.max_speed.isna().all())
        row = features.loc[features.client_id.eq('C005')].iloc[0]
        self.assertEqual(row.n_crash, 1)  # Known crash trip survives missing labels.
        one = build_feature_table(self.events, self.trips, ['C001'], telemetry_df=self.telemetry)
        self.assertEqual(score_client(one.iloc[0])['risk'], 0)
        no_trips = self.trips.iloc[:0]
        no_features = build_feature_table(empty, no_trips, ['NEW'], telemetry_df=self.telemetry.iloc[:0])
        self.assertEqual(score_client(no_features.iloc[0])['risk'], 0)
        self.assertTrue(score_portfolio(self.clients.iloc[:0], empty, no_trips, telemetry_df=self.telemetry.iloc[:0]).empty)
        with self.assertRaisesRegex(ValueError, 'нормализации'):
            score_client({'n_crash': 1})

    def test_simulation_counts_package_risk_and_optional_service_once(self):
        row = self.row('C001'); score = score_client(row)
        quote = simulate_transition({'product': 'premier'}, self.policies.loc['C001'], score,
                                    'premier_plus', ['roadside', 'claims_support', 'night_assistance'])
        premium = quote.set_index('Параметр').loc['Годовая премия', 'Станет']
        self.assertEqual(premium, '45 900 ₽')  # 48,000 * 1.35/1.2 * .85, all services included.
        row = self.row('C002'); score = score_client(row)
        quote = simulate_transition({'product': 'base'}, self.policies.loc['C002'], score, 'base', ['roadside'])
        premium = quote.set_index('Параметр').loc['Годовая премия', 'Станет']
        expected = 22000 * (1 + score['discount_pct']/100) + 1800
        self.assertEqual(premium, f'{expected:,.0f} ₽'.replace(',', ' '))
        self.assertEqual(quote.set_index('Параметр').loc['Франшиза', 'Станет'], '15 000 ₽')
        with self.assertRaises(ValueError):
            simulate_transition({'product': 'base'}, self.policies.loc['C002'], score, 'base', ['unknown'])


if __name__ == '__main__':
    unittest.main()
