class InsightsGenerator:
    def __init__(self, data, llm_engine):
        self.data = data
        self.llm = llm_engine

    def get_strategic_insight(self):
        """Combines changelog and data to find the 'v3 to v4 migration' risk."""
        changelog = self.data['changelog']
        notes = self.data['notes']
        
        # We can use LLM to find the specific connection
        insight = self.llm.extract_hidden_insight(changelog, notes)
        return insight

    def get_quick_stats(self, df):
        return {
            "total_arr_at_risk": df[df['risk_tier'] == 'High']['arr'].sum(),
            "high_risk_count": len(df[df['risk_tier'] == 'High']),
            "medium_risk_count": len(df[df['risk_tier'] == 'Medium']),
            "avg_renewal_score": df['risk_score'].mean()
        }
