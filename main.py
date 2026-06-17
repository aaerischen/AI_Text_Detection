from utils import SuperDivEyeExtractor
import os
import json
import torch
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from tqdm.notebook import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import skew, kurtosis, entropy
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

os.environ['TRANSFORMERS_OFFLINE'] = '1' # запуск модели из кэша
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu" 

class DivEye:
    def __init__(self, model_name, train_dataset, test_dataset, mode='ternary', logging=True):
        print(f"[DivEye] Инициализация классификатора в режиме: {mode.upper()}")
        print(f"[DivEye] Загрузка модели {model_name} на {device}...")

        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.utils = SuperDivEyeExtractor(self.model, self.tokenizer)
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.logging = logging
        self.mode = mode.lower()

        if self.mode == 'ternary':
            self.label_mapping = {'0': 0, '1': 1, '2': 2}
            self.target_names = ['Human', 'AI Gen', 'Paraphrase']
        else:
            self.label_mapping = {'0': 0, '1': 1}
            self.target_names = ['Human', 'AI Gen']

        self.num_classes = len(self.label_mapping)
        self.xgb_model = None

    def _log(self, results, output_path="/your_path/results_ternary.json"):
        def convert(o):
            if isinstance(o, np.ndarray): return o.tolist()
            elif isinstance(o, (np.float32, np.float64)): return float(o)
            elif isinstance(o, (np.int32, np.int64)): return int(o)
            elif isinstance(o, dict): return {k: convert(v) for k, v in o.items()}
            elif isinstance(o, list): return [convert(i) for i in o]
            return o

        cleaned_results = [convert(item) for item in results]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(cleaned_results, f, indent=2, ensure_ascii=False)
        print(f"[LOGS] Результаты сохранены в {output_path}")

    def train(self):
        X_train, Y_train, X_train_log = [], [], []
        train_dict = pd.read_csv(self.train_dataset).to_dict(orient='records')

        for sample in tqdm(train_dict, desc=f"Экстракция признаков (Train {self.mode})"):
            raw_label = str(sample['label']).strip().lower()
            if raw_label not in self.label_mapping:
                continue

            features = self.utils.diveye_compute(sample['text'])
            label_id = self.label_mapping[raw_label]

            if self.logging:
                X_train_log.append({'text': sample['text'], 'label': raw_label, 'diveye': features})

            X_train.append(features)
            Y_train.append(int(label_id))

        X_train = np.array(X_train)
        Y_train = np.array(Y_train)

        if self.mode == 'binary':
            self.xgb_model = xgb.XGBClassifier(
                objective='binary:logistic',
                scale_pos_weight=(len(Y_train) - sum(Y_train)) / sum(Y_train),
                random_state=42,
                max_depth=6,
                n_estimators=400,
                learning_rate = 0.03,
                colsample_bytree=0.8,
                subsample=0.7,
                min_child_weight=5,
                gamma=1.0,
                eval_metric='logloss'
            )
        else:
            self.xgb_model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=3,
                random_state=42, 
                
                max_depth=5,           
                
                learning_rate=0.05,
                n_estimators=500,
                
                reg_alpha=1.0,        
                reg_lambda=3.5,        
                
                min_child_weight=6,
                
                colsample_bytree=0.8,
                subsample=0.8,
                eval_metric='mlogloss'
            )
        self.xgb_model.fit(X_train, Y_train)

        model_filename = f"/your_path/diveye_{self.mode}_model.json"
        self.xgb_model.save_model(model_filename)

        if self.logging:
            print(f"[DivEye] Модель успешно обучена и сохранена в {model_filename}")
            self._log(X_train_log, output_path=f"/your_path/train_{self.mode}.json")

    def evaluate(self):
        X_test, Y_test, X_test_log = [], [], []

        if self.xgb_model is None:
            raise RuntimeError("Вам необходимо обучить модель (.train()) перед оценкой!")

        test_dict = pd.read_csv(self.test_dataset).to_dict(orient='records')

        for sample in tqdm(test_dict, desc=f"Экстракция признаков (Test {self.mode})"):
            raw_label = str(sample['label']).strip().lower()
            if raw_label not in self.label_mapping:
                continue

            features = self.utils.diveye_compute(sample['text'])
            X_test.append(features)
            Y_test.append(self.label_mapping[raw_label])

            if self.logging:
                X_test_log.append({'text': sample['text'], 'label': raw_label, 'diveye': features})

        X_test_arr = np.array(X_test)
        Y_test_arr = np.array(Y_test)

        predictions = self.xgb_model.predict(X_test_arr)
        pred_probs = self.xgb_model.predict_proba(X_test_arr) # Матрица вероятностей [N, num_classes]

        cm = confusion_matrix(Y_test_arr, predictions)

        accuracy = accuracy_score(Y_test_arr, predictions)

        if self.mode == 'binary':
            precision = precision_score(Y_test_arr, predictions, zero_division=0)
            recall = recall_score(Y_test_arr, predictions, zero_division=0)
            f1 = f1_score(Y_test_arr, predictions, zero_division=0)

            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            roc_auc = auc(roc_curve(Y_test_arr, pred_probs[:, 1])[0], roc_curve(Y_test_arr, pred_probs[:, 1])[1])

            metrics_summary = {
                "accuracy": accuracy, "precision": precision, "recall": recall,
                "f1_score": f1, "fpr": fpr, "auc_roc": roc_auc
            }
        else:
            precision_macro = precision_score(Y_test_arr, predictions, average='macro', zero_division=0)
            recall_macro = recall_score(Y_test_arr, predictions, average='macro', zero_division=0)
            f1_macro = f1_score(Y_test_arr, predictions, average='macro', zero_division=0)

            fpr_list = []
            for i in range(self.num_classes):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                tn = cm.sum() - (tp + fp + fn)
                class_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                fpr_list.append(class_fpr)
            fpr_macro = np.mean(fpr_list)

            auc_list = []
            for c in range(self.num_classes):
                fpr_c, tpr_c, _ = roc_curve(Y_test_arr == c, pred_probs[:, c])
                auc_list.append(auc(fpr_c, tpr_c))
            roc_auc_macro = np.mean(auc_list)

            metrics_summary = {
                "accuracy": accuracy,
                "precision_macro": precision_macro,
                "recall_macro": recall_macro,
                "f1_score_macro": f1_macro,
                "fpr_macro_ovr": fpr_macro,
                "auc_roc_macro_ovr": roc_auc_macro
            }

        if self.logging:
            print("\n" + "="*50)
            print(f"МЕТРИКИ БЕЙЗЛАЙНА DIVEYE ({self.mode.upper()} РЕЖИМ)")
            print("="*50)
            for k, v in metrics_summary.items():
                print(f"{k.ljust(24)}: {v:.4f}")
            print("-"*50)
            print("CLASSIFICATION REPORT:")
            print(classification_report(Y_test_arr, predictions, target_names=self.target_names, digits=4))
            print("="*50)
            print(f"Confusion Matrix:\n{cm}")
            print("="*50)

            summary_report = {
                "mode": self.mode,
                "metrics": {k: round(float(v), 4) for k, v in metrics_summary.items()},
                "confusion_matrix": cm.tolist(),
                "detailed_samples": X_test_log
            }
            self._log([summary_report], output_path=f"/your_path/test_report_{self.mode}.json")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--train_dataset', type=str, required=True)
    parser.add_argument('--test_dataset', type=str, required=True)
    parser.add_argument('--mode', type=str, default='ternary', choices=['binary', 'ternary'])
    parser.add_argument('--logging', type=bool, default=True)
    args = parser.parse_args()

    diveye = DivEye(
        model_name=args.model,
        train_dataset=args.train_dataset,
        test_dataset=args.test_dataset,
        mode=args.mode,
        logging=args.logging
    )
    diveye.train()
    diveye.evaluate()

if __name__ == "__main__":
    main()