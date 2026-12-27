from pathlib import Path
import argparse,json
import pandas as pd
from train_project import predict_churn

def main():
    parser=argparse.ArgumentParser(description="Predict churn for a JSON customer profile")
    parser.add_argument("input",type=Path)
    args=parser.parse_args()
    data=json.loads(args.input.read_text(encoding="utf-8"))
    print(predict_churn(data).to_json(orient="records",indent=2))

if __name__=="__main__":
    main()
