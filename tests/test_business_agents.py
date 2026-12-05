"""Persistent operator workflows, evidence invalidation and renewal safeguards."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.claims_agent import (build_claim_queue, claim_brief, demo_date, photo_evidence, transition_claim)
from src.renewal_agent import build_renewal_queue, latest_client_policy, prepare_proposal
from src.scoring import build_feature_table, score_portfolio
from src.workflow_store import WorkflowConflict, WorkflowStore

ROOT = Path(__file__).resolve().parents[1]


class BusinessAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: pd.read_csv(ROOT / 'data' / f'{name}.csv')
                    for name in ('clients', 'policies', 'trips', 'telemetry', 'events')}
        cls.features = build_feature_table(cls.data['events'], cls.data['trips'], cls.data['clients'].client_id,
                                           telemetry_df=cls.data['telemetry'])
        cls.scores = score_portfolio(cls.data['clients'], cls.data['events'], cls.data['trips'],
                                    telemetry_df=cls.data['telemetry'])
        cls.as_of = demo_date(cls.data['trips'])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='insurance_business_test_')
        self.addCleanup(self.directory.cleanup)
        self.store = WorkflowStore(Path(self.directory.name) / 'workflow.sqlite3')

    def cases(self):
        return build_claim_queue(self.data, self.store, self.as_of)

    def case(self, trip_id='T019'):
        return next(case for case in self.cases() if case['trip_id'] == trip_id)

    def attach(self, trip_id='T019', client_id='C007'):
        evidence = photo_evidence(ROOT / 'data/img/accident/client_007.jpeg', trip_id, client_id, 'demo')
        self.store.save('photo', trip_id, evidence, 'Фото')
        return evidence

    def advance(self, action, documents=False, inspection=False):
        record = self.store.get('claim', 'T019')
        old = record['payload'] if record else {}
        next_state = transition_claim(self.case(), old, action, 'Эксперт по ущербу', documents, inspection)
        self.store.save('claim', 'T019', next_state, action, expected_version=record['version'] if record else 0)

    def renewal(self, client_id):
        queue = build_renewal_queue(self.data['clients'], self.data['policies'], self.features, self.scores,
                                    self.cases(), self.as_of)
        client = self.data['clients'].loc[self.data['clients'].client_id.eq(client_id)].iloc[0]
        feature = self.features.loc[self.features.client_id.eq(client_id)].iloc[0]
        return queue, prepare_proposal(client, latest_client_policy(self.data['policies'], client_id), feature,
                                        queue.loc[queue.client_id.eq(client_id)].iloc[0])

    def test_queue_is_factual_and_unknown_evidence_is_not_ready(self):
        cases = self.cases()
        self.assertEqual(len(cases), 3)
        case = self.case()
        self.assertEqual((case['client_id'], case['impact_g'], case['incident_at']), ('C007', 5.2, '2026-12-02 23:25:00'))
        self.assertTrue(case['policy_active'])
        self.assertAlmostEqual(case['readiness'], 5/7)
        self.assertTrue(case['sla_late'])
        self.assertIsNone(case['reserve_rub'])
        self.assertIn('Не хватает: Фото', claim_brief(case))
        data = {**self.data, 'telemetry': self.data['telemetry'].iloc[:0]}
        missing = next(c for c in build_claim_queue(data, self.store) if c['trip_id'] == 'T019')
        self.assertFalse(next(check['ok'] for check in missing['checks'] if check['key'] == 'sensors'))
        data = deepcopy(self.data)
        data['policies'].loc[data['policies'].policy_id.eq('P007'), 'end_date'] = '2026-11-01'
        self.assertFalse(next(c for c in build_claim_queue(data, self.store) if c['trip_id'] == 'T019')['policy_active'])

    def test_photo_is_case_specific_and_reserve_applies_known_deductible(self):
        self.attach()
        case = self.case()
        self.assertAlmostEqual(case['reserve_rub'], 170130.49028589524)
        self.assertAlmostEqual(case['readiness'], 6/7)
        self.attach('T016', 'C006')
        wrong = self.case('T016')
        self.assertFalse(next(check['ok'] for check in wrong['checks'] if check['key'] == 'photo'))
        self.assertIsNone(wrong['reserve_rub'])
        self.assertTrue(any('другому клиенту' in text for text in wrong['priority_reasons']))

    def test_guarded_full_workflow_and_changed_evidence_reopens_review(self):
        with self.assertRaisesRegex(ValueError, 'Сначала'):
            self.advance('close')
        self.advance('take')
        with self.assertRaisesRegex(ValueError, 'Досье не готово'):
            self.advance('review')
        evidence = self.attach()
        with self.assertRaisesRegex(ValueError, 'осмотр'):
            self.advance('review', documents=True)
        self.advance('inspect', documents=True)
        self.advance('review', documents=True, inspection=True)
        self.advance('close', documents=True, inspection=True)
        self.assertEqual(self.case()['status'], 'CLOSED')
        self.assertFalse(self.case()['sla_late'])
        new_evidence = deepcopy(evidence)
        new_evidence['estimate']['payout_rub'] += 1000
        self.store.save('photo', 'T019', new_evidence, 'Новая оценка')
        self.assertEqual(self.case()['status'], 'IN_PROGRESS')
        self.assertTrue(self.case()['review_invalidated'])
        self.assertFalse(self.case()['inspection_done'])
        with self.assertRaisesRegex(ValueError, 'осмотр'):
            self.advance('review', documents=True)

    def test_store_persists_retries_and_conflicting_updates_are_safe(self):
        version = self.store.save('claim', 'T019', {'status':'IN_PROGRESS'}, 'В работе', expected_version=0)
        self.assertEqual(version, 1)
        self.assertEqual(self.store.save('claim', 'T019', {'status':'IN_PROGRESS'}, 'В работе'), 1)
        other = WorkflowStore(self.store.path)
        self.assertEqual(other.get('claim', 'T019')['payload']['status'], 'IN_PROGRESS')
        self.assertEqual(len(other.history('claim', 'T019')), 1)
        other.save('claim', 'T019', {'status':'WAITING'}, 'Материалы', expected_version=1)
        with self.assertRaises(WorkflowConflict):
            self.store.save('claim', 'T019', {'status':'CLOSED'}, 'Закрыть', expected_version=1)
        self.assertEqual(len(other.history('claim', 'T019')), 2)
        self.assertEqual(other.get('claim', 'T019')['payload']['status'], 'WAITING')

    def test_renewal_compares_same_tariff_base_and_has_no_churn_probability(self):
        queue, proposal = self.renewal('C001')
        self.assertEqual(proposal['keep_quote']['premium_rub'], 40800)
        self.assertEqual(proposal['chosen_quote']['premium_rub'], 45900)
        self.assertEqual(proposal['increment_vs_renewal_rub'], 5100)
        self.assertIn('5 100 ₽', proposal['message'])
        self.assertEqual(queue.loc[queue.client_id.eq('C001'), 'days_to_renewal'].item(), 26)
        self.assertEqual(int(queue.days_to_renewal.between(0,60).sum()), 3)
        self.assertNotIn('churn_probability', queue.columns)
        _, risky = self.renewal('C003')
        self.assertIn('бесплатно разобрать', risky['message'])
        self.assertIn('12.8%', risky['message'])

    def test_open_claim_suppresses_commercial_quote_even_after_photo_upload(self):
        self.attach()
        _, proposal = self.renewal('C007')
        self.assertTrue(proposal['commercial_blocked'])
        self.assertIsNone(proposal['chosen_quote'])
        self.assertFalse(proposal['comparison'])
        self.assertNotIn('premier_plus', proposal['message'])
        self.assertIn('нужна ли помощь', proposal['message'])
        self.advance('take')
        self.advance('review', documents=True, inspection=True)
        self.advance('close', documents=True, inspection=True)
        _, proposal = self.renewal('C007')
        self.assertFalse(proposal['commercial_blocked'])


if __name__ == '__main__':
    unittest.main()
