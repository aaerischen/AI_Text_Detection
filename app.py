import torch
import numpy as np
import xgboost as xgb
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import SuperDivEyeExtractor
import gradio as gr
import os
import html

class DivEyeDetector:
    def __init__(self, model_name="ai-forever/rugpt3medium_based_on_gpt2", xgb_path="/model_weights/three_class.json"):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[DivEye] Используется устройство: {self.device.upper()}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32
        ).to(self.device)
        self.model.eval()

        self.utils = SuperDivEyeExtractor(self.model, self.tokenizer)

        if not os.path.exists(xgb_path):
            raise FileNotFoundError(f"Файл модели {xgb_path} не найден!")
        
        self.clf = xgb.XGBClassifier()
        self.clf.load_model(xgb_path)
        print(f"Allocated: {torch.mps.current_allocated_memory() / 1e9:.2f} GB")

    def _generate_html_heatmap(self, tokens, scores):
        """Генерирует тепловую карту на белом фоне"""
        import numpy as np
        
        # Конвертация в список
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        scores = np.array(scores).flatten()
        
        if len(scores) == 0: return ""
        
        html_parts = []

        max_s = max(scores) if len(scores) > 0 else 10
            
        for token, score in zip(tokens, scores):

            alpha = max(0.02, min(0.85, score / (max_s + 1e-9)))

            bg_color = f"rgba(0, 102, 204, {alpha:.2f})" 

            text_color = "white" if alpha > 0.45 else "#1a1a1a"
                
            display_token = token.replace(" ", "&nbsp;").replace("\n", "<br>")
                
            span = f'''<span style="
                background-color: {bg_color}; 
                color: {text_color}; 
                padding: 1px 3px; 
                border-radius: 4px; 
                margin: 0 1px; 
                display: inline-block;
                transition: all 0.2s;" 
                title="Surprisal: {score:.2f}">{display_token}</span>'''
            html_parts.append(span)
        

        container_style = """
            background-color: #ffffff; 
            color: #1a1a1a; 
            padding: 25px; 
            border-radius: 12px; 
            line-height: 2.3; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
            border: 1px solid #e0e0e0;
        """
        
        legend = f"""
        <div style="margin-top: 20px; font-size: 0.85rem; color: #666; border-top: 1px dashed #ccc; padding-top: 10px;">
            <b>Шкала неожиданности (Surprisal):</b><br>
            <span style="background-color: rgba(0, 102, 204, 0.1); padding: 2px 8px; border-radius: 4px; border: 1px solid #eee;">Светлый</span> — предсказуемо (стиль ИИ) 
            &nbsp;&nbsp;
            <span style="background-color: rgba(0, 102, 204, 0.7); padding: 2px 8px; border-radius: 4px; color: white;">Насыщенный</span> — неожиданно (стиль Человека)
        </div>
        """
        
        return f"<div style='{container_style}'>{' '.join(html_parts)}{legend}</div>"

    def predict(self, text):
        text = text.strip()
        if not text or len(text.split()) < 15:
            return "⚠️ Текст слишком короткий (нужно минимум 15 слов)", 0.0, None

        encoding = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        input_ids = encoding.input_ids.squeeze().tolist()
        
        tokens = [self.tokenizer.decode([tok]) for tok in input_ids[1:]]
        surprise = self.utils._surprisal(text)
        loglike = self.utils._log_likelihoods(text)

        features = self.utils.diveye_compute(text)
        features_array = np.array(features).reshape(1, -1)
        probs = self.clf.predict_proba(features_array)[0]
        prob_ai = float(probs[0])
        prob_human = float(probs[1])
        prob_para = float(probs[2])


        idx_max = np.argmax(probs)
        
        if idx_max == 0:
            label = f"🤖 **Искусственный интеллект** ({prob_ai:.1%})"
            color_theme = "red"
        elif idx_max == 1:
            label = f"👤 **Человек** ({prob_human:.1%})"
            color_theme = "green"
        else:
            label = f"🔄 **Парафразирование / Рерайт** ({prob_para:.1%})"
            color_theme = "orange"

        plot_data = pd.DataFrame({
            "Источник": ["ИИ", "Человек", "Парафраз"],
            "Вероятность (%)": [prob_ai * 100, prob_human * 100, prob_para * 100]
        })
        html_output = self._generate_html_heatmap(tokens, surprise)
        return label, prob_ai, plot_data, html_output


detector = DivEyeDetector(xgb_path="/model_weights/three_class.json")


def gradio_wrapper(text):
   
    return detector.predict(text)

with gr.Blocks(title="Детектор ИИ текста", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔍 Детектор ИИ-текста")
    gr.Markdown("Анализ ритмики и предсказуемости текста на основе модели ruGPT-3.")
    
    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Введите текст для проверки", 
                placeholder="Минимум 15 слов...", 
                lines=10
            )
            btn = gr.Button("Проверить текст", variant="primary")
            
        with gr.Column(scale=1):
            output_label = gr.Markdown("### Результат появится здесь")
            output_slider = gr.Slider(
                label="Шкала вероятности ИИ", 
                minimum=0, maximum=1, 
                interactive=False
            )
            output_plot = gr.BarPlot(
                x="Источник", 
                y="Вероятность (%)", 
                title="Уверенность модели",
                color="Источник",
                y_lim=[0, 100]
            )
    with gr.Row():       
        with gr.Column():
            gr.Markdown("## Распределение оценки неожиданности по токенам:")
            output_highlight = gr.HTML(label="Оценка неожиданности")
        with gr.Column():
            gr.Markdown("## Признаки текста:")
            output_analysis = gr.DataFrame(
                headers=["Метрика", "Значение"],
                datatype=["str", "number"],
                col_count=(2, "fixed"),
                interactive=False
            )
    # Примеры для быстрого теста
    gr.Examples(
        examples=[
            ["Вчера я гулял по парку и наслаждался прекрасной погодой. Деревья уже начали желтеть, и под ногами приятно шуршала листва."],
            ["Искусственный интеллект является областью компьютерных наук, которая занимается созданием систем, способных выполнять задачи, требующие человеческого разума."]
        ],
        inputs=input_text
    )

    btn.click(
        fn=gradio_wrapper, 
        inputs=input_text, 
        outputs=[output_label, output_slider, output_plot, output_highlight, output_analysis]
    )

if __name__ == "__main__":
    demo.launch(share=True)