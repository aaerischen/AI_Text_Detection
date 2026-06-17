import numpy as np
import torch
from scipy.stats import skew, kurtosis, entropy

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class SuperDivEyeExtractor:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        
    def _get_all_token_metrics(self, text):
        tokens = self.tokenizer.encode(
            str(text), return_tensors="pt", truncation=True, max_length=1024
        ).to(device)
        
        if tokens.shape[1] <= 5:
            return None
            
        with torch.no_grad():
            outputs = self.model(tokens, labels=tokens)
        
        logits = outputs.logits.float()
        shift_logits = logits[:, :-1, :].squeeze(0)  # [seq_len - 1, vocab_size]
        shift_labels = tokens[:, 1:].squeeze(0)       # [seq_len - 1]
        
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs[range(shift_labels.shape[0]), shift_labels].cpu().numpy()
        surprisals = -token_log_probs
        
        sorted_indices = torch.argsort(shift_logits, dim=-1, descending=True)

        ranks = (sorted_indices == shift_labels.unsqueeze(-1)).nonzero()[:, 1] + 1
        ranks = ranks.cpu().numpy()
        
        return surprisals, ranks

    def diveye_compute(self, text):
        metrics = self._get_all_token_metrics(text)
        if metrics is None:
            return [0.0] * 20
            
        surprisals, ranks = metrics
        seq_len = len(surprisals)
        
        # Базовые признаки (см. DivEye, authors: Chen and Basani)
        mean_s = float(np.mean(surprisals))
        std_s = float(np.std(surprisals))
        skew_s = float(skew(surprisals))
        kurt_s = float(kurtosis(surprisals))
        
        # Квантили
        q90_s = float(np.percentile(surprisals, 90))
        q10_s = float(np.percentile(surprisals, 10))
        global_iqr = q90_s - q10_s
        
        diff_2nd = np.diff(np.diff(surprisals))
        var_2nd = float(np.var(diff_2nd)) if len(diff_2nd) > 1 else 0.0

        # Скользящее окно (Sliding Window)
        window_size = 25 # бьем текст на окна по 25 токенов с шагом 5 токенов
        step = 5
        window_means = []
        window_stds = []
        
        if seq_len > window_size:
            for start in range(0, seq_len - window_size + 1, step):
                sub_s = surprisals[start : start + window_size]
                window_means.append(np.mean(sub_s))
                window_stds.append(np.std(sub_s))
                
            roll_mean_var = float(np.var(window_means))
            roll_mean_max_min_diff = float(np.max(window_means) - np.min(window_means))
            roll_std_mean = float(np.mean(window_stds))
            roll_std_var = float(np.var(window_stds))
        else:
            roll_mean_var = 0.0
            roll_mean_max_min_diff = 0.0
            roll_std_mean = std_s
            roll_std_var = 0.0
            
        hist, _ = np.histogram(surprisals, bins=20, density=True)
        s_entropy = float(entropy(hist + 1e-6))

        #Ранговые признаки (Rank)
        ratio_top1 = float(np.sum(ranks == 1) / seq_len)
        ratio_top3 = float(np.sum(ranks <= 3) / seq_len)
        ratio_top10 = float(np.sum(ranks <= 10) / seq_len)
        
        ratio_heavy_tail = float(np.sum(ranks > 50) / seq_len)
        
        mean_rank = float(np.mean(ranks))
        std_rank = float(np.std(ranks))
        median_rank = float(np.median(ranks))
        
        return [
            mean_s, std_s, skew_s, kurt_s, global_iqr, q90_s, var_2nd,              # Глобальные
            roll_mean_var, roll_mean_max_min_diff, roll_std_mean, roll_std_var, s_entropy,  # Оконные
            ratio_top1, ratio_top3, ratio_top10, ratio_heavy_tail,                  # Ранговые доли
            mean_rank, std_rank, median_rank, float(seq_len)                        # Статистика рангов и длина
              ]