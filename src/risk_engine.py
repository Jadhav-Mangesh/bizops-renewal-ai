import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RiskEngine:
    def __init__(self, input_data=None):
        if isinstance(input_data, pd.DataFrame):
            self.df = input_data
            self.input_path = None
        else:
            self.input_path = Path(input_data) if input_data else Path("outputs/risk_input.csv")
            self.df = None
        self.output_path = Path("outputs/final_risk_scores.csv")
        
    def score_dataframe(self, df):
        """Calculates explainable risk scores based on multi-modal signals."""
        logger.info(f"Scoring dataframe with {len(df)} rows and {len(df.columns)} columns.")
        
        # Initialize scores and reasons
        df['risk_score'] = 0.0
        df['risk_reasons'] = [[] for _ in range(len(df))]
        
        # Helper to add score and reason
        def add_risk(idx, points, reason):
            df.at[idx, 'risk_score'] += points
            df.at[idx, 'risk_reasons'].append((points, reason))

        for idx, row in df.iterrows():
            # 1. Usage Risk
            u3m = row.get('usage_change_3m', 0)
            if u3m < -20: add_risk(idx, 20, f"Usage down {abs(u3m):.1f}% (3m)")
            elif u3m < -10: add_risk(idx, 10, f"Usage down {abs(u3m):.1f}% (3m)")
            
            u6m = row.get('usage_change_6m', 0)
            if u6m < -30: add_risk(idx, 10, f"Long-term usage decline ({abs(u6m):.1f}%)")

            # 2. Adoption Risk
            user_drop = row.get('active_user_drop', 0)
            if user_drop >= 5: add_risk(idx, 10, f"Significant user drop (-{int(user_drop)})")
            elif user_drop >= 2: add_risk(idx, 5, f"Minor user drop (-{int(user_drop)})")

            # 3. Support Risk
            unresolved = row.get('unresolved_ticket_count', 0)
            if unresolved >= 5: add_risk(idx, 15, f"{int(unresolved)} unresolved tickets")
            elif unresolved >= 2: add_risk(idx, 8, f"{int(unresolved)} pending tickets")

            p1s = row.get('p1_ticket_count', 0)
            if p1s >= 3: add_risk(idx, 15, f"{int(p1s)} Critical (P1) tickets")
            elif p1s >= 1: add_risk(idx, 8, f"Active P1 ticket escalation")

            res_days = row.get('avg_resolution_days', 0)
            if res_days >= 10: add_risk(idx, 10, "Slow support resolution (>10 days)")
            elif res_days >= 5: add_risk(idx, 5, "Support lag (>5 days)")

            # 4. Sentiment Risk
            nps = row.get('latest_nps', 10)
            if nps <= 6: add_risk(idx, 10, f"Low NPS score ({nps})")
            elif nps <= 8: add_risk(idx, 5, f"Neutral NPS score ({nps})")

            if row.get('detractor_flag', 0) == 1: add_risk(idx, 10, "Detractor feedback identified")
            if row.get('negative_note_flag', 0) == 1: add_risk(idx, 5, "Negative sentiment in CSM notes")
            if row.get('competitor_mention_flag', 0) == 1: add_risk(idx, 5, "Competitor mentioned in calls")

            # 5. Renewal Urgency
            days_left = row.get('renewal_days_remaining', 365)
            if 0 <= days_left <= 30: add_risk(idx, 10, "Renewal within 30 days")
            elif 30 < days_left <= 90: add_risk(idx, 5, "Renewal within 90 days")

            # 6. Changelog & Strategic Risk (Assignment stand-out feature)
            if row.get('is_legacy_sdk', False):
                add_risk(idx, 10, "Exposed to SDK v3 Deprecation")
            if row.get('migration_issue_flag', 0) == 1:
                add_risk(idx, 8, "Migration/Upgrade issues reported")
            if row.get('security_patch_ending_flag', 0) == 1:
                add_risk(idx, 10, "Security support ending for version")

        # Clamp and Tier
        df['risk_score'] = df['risk_score'].clip(0, 100)
        
        # Calculate Priority Score (Revenue-Weighted Risk)
        df['priority_score'] = df['risk_score'] * df['arr']
        
        def get_tier(score):
            if score >= 65: return "High"
            if score >= 35: return "Medium"
            return "Low"
        
        df['risk_tier'] = df['risk_score'].apply(get_tier)
        
        # Format top 3 reasons
        def format_reasons(reasons):
            sorted_reasons = sorted(reasons, key=lambda x: x[0], reverse=True)
            return " | ".join([r[1] for r in sorted_reasons[:3]])
            
        df['top_3_reasons'] = df['risk_reasons'].apply(format_reasons)
        
        # Clean up temporary column
        df = df.drop(columns=['risk_reasons'])
        
        return df

    def run(self):
        """Orchestrates the scoring and export process."""
        if self.df is not None:
            df = self.df
        elif self.input_path and self.input_path.exists():
            df = pd.read_csv(self.input_path)
        else:
            logger.error("No input data provided or file not found.")
            return
            
        scored_df = self.score_dataframe(df)
        
        # Ensure text columns are strings before export
        if 'top_3_reasons' in scored_df.columns:
            scored_df['top_3_reasons'] = scored_df['top_3_reasons'].fillna("").astype(str)
            
        scored_df.to_csv(self.output_path, index=False)
        logger.info(f"Scoring complete. Final results saved to {self.output_path}")
        return scored_df

def run_risk_scoring():
    """Convenience function for external calls."""
    engine = RiskEngine()
    return engine.run()

if __name__ == "__main__":
    run_risk_scoring()
