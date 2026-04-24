import os
import pandas as pd
from dotenv import load_dotenv

def load_environment():
    """Load environment variables from .env file."""
    load_dotenv()

def get_config():
    """Return project configuration."""
    return {
        "data_path": os.path.join("data", "raw"),
        "output_path": "outputs",
        "renewal_window_days": 90
    }

def format_currency(value):
    """Format numeric value as currency string."""
    return f"${value:,.2f}"

def get_risk_color(tier):
    """Return color for risk tier."""
    colors = {
        "High": "#FF4B4B",
        "Medium": "#FFA500",
        "Low": "#00CC96"
    }
    return colors.get(tier, "#808080")
