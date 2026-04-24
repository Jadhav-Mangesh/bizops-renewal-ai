from thefuzz import fuzz, process
import pandas as pd
import re

class EntityMatcher:
    def __init__(self, accounts_df):
        self.accounts_df = accounts_df
        self.account_names = accounts_df['account_name'].tolist()
        self.id_to_name = dict(zip(accounts_df['account_id'], accounts_df['account_name']))
        self.name_to_id = dict(zip(accounts_df['account_name'], accounts_df['account_id']))

    def find_account_id(self, query):
        """Find account ID from a string, handles ID numbers or fuzzy names."""
        # Try to find digits (account_id)
        match = re.search(r'\b\d{4}\b', str(query))
        if match:
            potential_id = int(match.group())
            if potential_id in self.id_to_name:
                return potential_id

        # Fuzzy match name
        best_match, score = process.extractOne(query, self.account_names, scorer=fuzz.token_set_ratio)
        if score > 80:
            return self.name_to_id[best_match]
        
        return None

    def extract_notes_by_account(self, raw_notes):
        """Split raw notes into sections and assign to account IDs."""
        sections = raw_notes.split('---')
        account_notes = {}
        
        for section in sections:
            section = section.strip()
            if not section: continue
            
            # Use first line or first 50 chars to find account
            header = section.split('\n')[0]
            account_id = self.find_account_id(header)
            
            if account_id:
                if account_id not in account_notes:
                    account_notes[account_id] = []
                account_notes[account_id].append(section)
        
        return account_notes
