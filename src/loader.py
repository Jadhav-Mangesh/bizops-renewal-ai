import os
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def load_accounts(self):
        return pd.read_csv(os.path.join(self.data_dir, "accounts.csv"))

    def load_usage(self):
        return pd.read_csv(os.path.join(self.data_dir, "usage_metrics.csv"))

    def load_tickets(self):
        return pd.read_csv(os.path.join(self.data_dir, "support_tickets.csv"))

    def load_nps(self):
        return pd.read_csv(os.path.join(self.data_dir, "nps_responses.csv"))

    def load_csm_notes(self):
        with open(os.path.join(self.data_dir, "csm_notes.txt"), 'r', encoding='utf-8') as f:
            return f.read()

    def load_changelog(self):
        with open(os.path.join(self.data_dir, "changelog.md"), 'r', encoding='utf-8') as f:
            return f.read()

    def load_all(self):
        return {
            "accounts": self.load_accounts(),
            "usage": self.load_usage(),
            "tickets": self.load_tickets(),
            "nps": self.load_nps(),
            "notes": self.load_csm_notes(),
            "changelog": self.load_changelog()
        }
