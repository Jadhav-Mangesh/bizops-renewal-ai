import os
from src.loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.risk_engine import RiskEngine
from src.utils import get_config

def run_pipeline():
    print("Starting Renewal Intelligence Pipeline...")
    config = get_config()
    loader = DataLoader(config['data_path'])
    
    print("Loading data...")
    data = loader.load_all()
    
    print("Engineering features...")
    fe = FeatureEngineer(data)
    feature_df = fe.build_feature_set()
    
    print("Calculating risk scores...")
    re = RiskEngine(feature_df)
    scored_df = re.run()
    
    print(f"Success! Final risk scores saved to outputs/final_risk_scores.csv")
    
    return scored_df

if __name__ == "__main__":
    run_pipeline()
