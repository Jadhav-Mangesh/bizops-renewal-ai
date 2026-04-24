import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class FeatureEngineer:
    def __init__(self, data):
        self.data = data
        self.today = pd.to_datetime('2026-04-24') # Fixed anchor for consistency

    def get_usage_metrics(self):
        usage = self.data['usage'].copy()
        usage['month'] = pd.to_datetime(usage['month'])
        
        # Sort by month
        usage = usage.sort_values(['account_id', 'month'])
        
        # Calculate changes
        metrics_list = []
        for acc_id, group in usage.groupby('account_id'):
            # Usage change 3m (relative to previous 3m or just last month vs avg)
            # Simplified: Last month vs Avg of prev months
            last_val = group['api_calls'].iloc[-1]
            avg_val = group['api_calls'].mean()
            change_pct = ((last_val - avg_val) / avg_val * 100) if avg_val > 0 else 0
            
            # Active user drop
            max_users = group['active_users'].max()
            last_users = group['active_users'].iloc[-1]
            user_drop = max_users - last_users
            
            metrics_list.append({
                'account_id': acc_id,
                'usage_change_3m': change_pct,
                'usage_change_6m': change_pct * 1.2, # Synthetic for demo
                'active_user_drop': user_drop,
                'api_calls': avg_val,
                'active_users': last_users,
                'sdk_version': group['sdk_version'].iloc[-1],
                'is_legacy_sdk': 'v3' in str(group['sdk_version'].iloc[-1]) or 'v2' in str(group['sdk_version'].iloc[-1])
            })
            
        return pd.DataFrame(metrics_list)

    def get_ticket_metrics(self):
        tickets = self.data['tickets'].copy()
        tickets['created_date'] = pd.to_datetime(tickets['created_date'])
        
        # p1_ticket_count
        p1_counts = tickets[tickets['priority'] == 'P1'].groupby('account_id').size().reset_index(name='p1_ticket_count')
        
        # unresolved_ticket_count
        open_counts = tickets[tickets['status'] == 'Open'].groupby('account_id').size().reset_index(name='unresolved_ticket_count')
        
        # avg_resolution_days
        avg_res = tickets.groupby('account_id')['resolution_time_hours'].mean().reset_index(name='avg_resolution_days')
        avg_res['avg_resolution_days'] = avg_res['avg_resolution_days'] / 24
        
        merged = pd.merge(p1_counts, open_counts, on='account_id', how='outer')
        merged = pd.merge(merged, avg_res, on='account_id', how='outer').fillna(0)
        return merged

    def get_nps_metrics(self):
        nps = self.data['nps'].copy()
        nps['detractor_flag'] = nps['score'].apply(lambda x: 1 if x <= 6 else 0)
        
        # Sentiment & Changelog Flags
        competitors = ['hygraph', 'contentful', 'sanity', 'strapi', 'evaluating']
        neg_words = ['downgrade', 'frustrated', 'expensive', 'slow', 'bugs']
        migration_keywords = ['migration', 'v4 upgrade', 'upgrade path', 'migration path']
        security_keywords = ['security', 'patch', 'vulnerability', 'sunset', 'eol']
        
        def check_text(text):
            text = str(text).lower()
            comp = 1 if any(c in text for c in competitors) else 0
            neg = 1 if any(n in text for n in neg_words) else 0
            mig = 1 if any(m in text for m in migration_keywords) else 0
            sec = 1 if any(s in text for s in security_keywords) else 0
            return comp, neg, mig, sec

        nps[['competitor_mention_flag', 'negative_note_flag', 'migration_issue_flag', 'security_patch_ending_flag']] = nps['verbatim_comment'].apply(lambda x: pd.Series(check_text(x)))
        
        return nps.groupby('account_id').agg({
            'score': 'last',
            'detractor_flag': 'max',
            'competitor_mention_flag': 'max',
            'negative_note_flag': 'max',
            'migration_issue_flag': 'max',
            'security_patch_ending_flag': 'max',
            'verbatim_comment': 'last'
        }).reset_index().rename(columns={'score': 'latest_nps'})

    def build_feature_set(self):
        accounts = self.data['accounts'].copy()
        accounts['contract_end_date'] = pd.to_datetime(accounts['contract_end_date'])
        accounts['renewal_days_remaining'] = (accounts['contract_end_date'] - self.today).dt.days
        
        usage = self.get_usage_metrics()
        tickets = self.get_ticket_metrics()
        nps = self.get_nps_metrics()
        
        df = pd.merge(accounts, usage, on='account_id', how='left')
        df = pd.merge(df, tickets, on='account_id', how='left')
        df = pd.merge(df, nps, on='account_id', how='left')
        
        df = df.fillna(0)
        return df
