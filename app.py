import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from indicnlp.normalize import indic_normalize

# Load IndicTrans2 model (EN-HI-TA + 22 Indic languages)
model_name = "ai4bharat/indictrans2-indic-en-1B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

lang_map = {
    "English": "eng_Latn", "Hindi": "hin_Deva", "Tamil": "tam_Taml",
    "Telugu": "tel_Telu", "Kannada": "kan_Knda", "Malayalam": "mal_Mlym"
}

def translate(text, src_lang, tgt_lang):
    if not text.strip(): return "Enter text to translate."
    src_bcp = lang_map.get(src_lang, "eng_Latn")
    tgt_bcp = lang_map.get(tgt_lang, "eng_Latn")
    if src_bcp == tgt_bcp: return text
    
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        generated = model.generate(
            **inputs, forced_bos_token_id=tokenizer.lang_code_to_id[tgt_bcp],
            max_length=512, num_beams=5, early_stopping=True
        )
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    return indic_normalize.normalize(result, tgt_bcp.split('_')[0])

demo = gr.Interface(
    fn=translate,
    inputs=[
        gr.Textbox(label="Input Text", placeholder="Enter text here..."),
        gr.Dropdown(list(lang_map.keys()), label="From Language", value="English"),
        gr.Dropdown(list(lang_map.keys()), label="To Language", value="Hindi")
    ],
    outputs=gr.Textbox(label="Translation", lines=3),
    title="🚀 Automated Multilingual Translation Model",
    description="EN↔हिंदी↔தமிழ் + 22 Indic Languages | Powered by IndicTrans2"
)

if __name__ == "__main__":
    demo.launch()
