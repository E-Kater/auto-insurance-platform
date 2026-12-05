"""Deterministic photo profiles, cosine ranking, payouts and cautious risk flags."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from src.photo_analysis import (PARTS, SIMILAR_COLUMNS, analyze_photo, assess_risks,
                                estimate_payout, find_similar)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'data/img/accident/client_007.jpeg'


class PhotoAnalysisTests(unittest.TestCase):
    def test_demo_profile_and_ranking_are_deterministic(self):
        analysis = analyze_photo(str(DEMO))
        self.assertEqual(analysis['detected_parts'], list(PARTS))
        self.assertEqual((analysis['severity'], analysis['confidence']), ('тяжёлое', .75))
        self.assertIn('лобовое столкновение', analysis['summary'])
        similar = find_similar(str(DEMO))
        self.assertEqual(similar.columns.tolist(), SIMILAR_COLUMNS)
        self.assertEqual(similar.file.tolist(), ['images-10.jpeg', '5ca36ads-960.jpg', 'vskryitie-kapota4.jpg'])
        self.assertAlmostEqual(similar.confidence.iloc[0], 1)
        self.assertAlmostEqual(similar.confidence.iloc[1], 5 / np.sqrt(30))
        self.assertAlmostEqual(similar.confidence.iloc[2], 1 / np.sqrt(18))
        pd.testing.assert_frame_equal(find_similar(str(DEMO)), similar)

    def test_payout_has_exact_weighted_mean_unweighted_median_and_range(self):
        frame = pd.DataFrame({'payout_rub': [100, 200, 999], 'confidence': [.25, .75, 0]})
        result = estimate_payout(frame)
        self.assertEqual(result, {'payout_rub': 175., 'min_rub': 100., 'max_rub': 200.,
                                  'median_rub': 150., 'based_on_cases': 2})
        result = estimate_payout(find_similar(str(DEMO)))
        self.assertAlmostEqual(result['payout_rub'], 180130.49028589524)
        self.assertEqual((result['min_rub'], result['max_rub'], result['median_rub'], result['based_on_cases']),
                         (65000, 210000, 180000, 3))
        self.assertEqual(estimate_payout(pd.DataFrame())['based_on_cases'], 0)
        self.assertEqual(estimate_payout(frame.assign(confidence=0))['based_on_cases'], 0)
        for invalid in [frame.assign(confidence=-1), frame.assign(confidence=2), frame.assign(confidence=np.nan),
                        frame.assign(payout_rub=-10), frame.assign(payout_rub=np.inf)]:
            with self.assertRaises(ValueError):
                estimate_payout(invalid)

    def test_risks_explain_real_conditions_without_inventing_fraud(self):
        analysis, similar = analyze_photo(str(DEMO)), find_similar(str(DEMO))
        risks = assess_risks(analysis, similar)
        self.assertEqual([item['level'] for item in risks], ['high', 'medium', 'medium', 'low'])
        self.assertTrue(any('скрытые повреждения' in item['text'] for item in risks))
        self.assertTrue(any('10%' in item['text'] for item in risks))
        self.assertFalse(any('мошенничества' in item['text'] for item in risks))
        duplicate = ROOT / 'data/img/accident_damage/images-10.jpeg'
        risks = assess_risks(analyze_photo(str(duplicate)), find_similar(str(duplicate)))
        self.assertTrue(any('в точности совпадает' in item['text'] for item in risks))
        self.assertTrue(any('не доказательство мошенничества' in item['text'] for item in risks))
        empty = assess_risks(analysis, pd.DataFrame(columns=SIMILAR_COLUMNS))
        self.assertTrue(any(item['level'] == 'high' and 'сумму определить нельзя' in item['text'] for item in empty))

    def test_unknown_upload_is_low_confidence_and_invalid_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unknown.png'
            Image.new('RGB', (32, 32), 'gray').save(path)
            result = analyze_photo(str(path))
            self.assertEqual(result['confidence'], .35)
            self.assertIn('не распознано', result['profile_source'])
            path.write_bytes(b'not an image')
            with self.assertRaisesRegex(ValueError, 'повреждён'):
                analyze_photo(str(path))
            with self.assertRaises(ValueError):
                analyze_photo(str(Path(directory) / 'missing.jpg'))

    def test_empty_corrupt_and_unannotated_base_images(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            self.assertTrue(find_similar(str(DEMO), str(base)).empty)
            (base / 'broken.png').write_bytes(b'bad')
            Image.new('RGB', (32, 32), 'gray').save(base / 'hood.png')
            result = find_similar(str(DEMO), str(base))
            self.assertEqual(len(result), 1)
            self.assertEqual(result.file.item(), 'hood.png')
            self.assertEqual(result.payout_rub.item(), 55000 * 1.25)
            self.assertEqual(result.attrs['skipped_files'], ['broken.png'])
            self.assertEqual(result.attrs['synthetic_fallback_files'], ['hood.png'])
            (base / 'cases.json').write_text('{', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'описаний'):
                find_similar(str(DEMO), str(base))


if __name__ == '__main__':
    unittest.main()
