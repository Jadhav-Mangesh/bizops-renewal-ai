import unittest
import pandas as pd
from src.risk_engine import RiskEngine

class TestScoring(unittest.TestCase):
    def test_high_risk_tier(self):
        # Create a mock row with legacy SDK and high priority tickets
        data = {
            'account_name': ['Test Co'],
            'is_legacy_sdk': [True],
            'high_priority_tickets': [5],
            'avg_nps': [2],
            'open_tickets': [3]
        }
        df = pd.DataFrame(data)
        re = RiskEngine(df)
        scored = re.calculate_scores()
        
        self.assertEqual(scored.iloc[0]['risk_tier'], "High")
        self.assertGreaterEqual(scored.iloc[0]['risk_score'], 60)

if __name__ == '__main__':
    unittest.main()
