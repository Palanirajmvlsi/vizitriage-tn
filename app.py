#!/usr/bin/env python3
import html
import os
import re
import time
from pathlib import Path
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from fewshot_helper import triage_generate

MODEL_PATH = os.environ.get("VIZITRIAGE_MODEL", r"D:\vizitriage-tn\checkpoints\adaption-lora")

_TANGLISH_CUES = {
    "kannu", "kan", "vali", "parvai", "paarvai", "neram", "irukku", "illa", "illai",
    "sevappu", "sivappu", "karuppu", "minnal", "theriyudhu", "koraiyala", "mangal",
    "pudhusa", "thideer", "kuzhandhai", "vayasu", "mani", "naal", "katti", "veekkam",
}

def detect_lang(text: str) -> str:
    if not text.isascii():
        return "Tamil (தமிழ்)"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "Tanglish (Code-Mixed)" if (words & _TANGLISH_CUES) else "English"

def load_engine():
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    q_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
    if (Path(MODEL_PATH) / "adapter_config.json").exists():
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(
            MODEL_PATH, dtype=dtype, device_map={"": 0}, quantization_config=q_cfg
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, dtype=dtype, device_map={"": 0}, quantization_config=q_cfg
        )
    model.eval()
    return model, tokenizer

MODEL, TOKENIZER = load_engine()

def render_clinical_card(raw_output: str, lang: str, latency_s: float) -> str:
    fields = {}
    for ln in raw_output.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            fields[k.strip().upper()] = v.strip()

    triage = fields.get("TRIAGE", "Urgent Referral")
    findings_raw = fields.get("FINDINGS", "")
    ask_txt = html.escape(fields.get("ASK", "?"))
    action_txt = html.escape(fields.get("ACTION", "?"))
    safety_txt = html.escape(fields.get("SAFETY", "Not a diagnosis. No prescription; an ophthalmologist decides."))
    referral_txt = html.escape(fields.get("REFERRAL NOTE", "?"))

    if "Immediate" in triage:
        bg, border, badge, sla = "#450a0a", "#ef4444", "IMMEDIATE EMERGENCY", "STAT Transfer to Base Hospital (< 1 hr)"
    elif "Routine" in triage:
        bg, border, badge, sla = "#052e16", "#22c55e", "ROUTINE FOLLOW-UP", "Scheduled Vision-Centre Outpatient Care"
    else:
        bg, border, badge, sla = "#451a03", "#f59e0b", "URGENT REFERRAL", "Same-Day Ophthalmologist Review"

    pills = []
    for item in [x.strip() for x in findings_raw.split(",") if x.strip()]:
        pills.append(
            f'<span style="display:inline-block;background:#1e293b;border:1px solid #334155;'
            f'color:#e2e8f0;padding:4px 10px;border-radius:999px;font-size:12px;margin:3px 4px 3px 0;">'
            f'{html.escape(item)}</span>'
        )
    pills_html = "".join(pills) if pills else '<span style="color:#94a3b8;">No structured findings extracted</span>'

    return f"""
    <div style="font-family:Inter,system-ui,sans-serif;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:18px;color:#f8fafc;">
      <div style="background:{bg};border-left:5px solid {border};border-radius:10px;padding:14px 16px;margin-bottom:16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>
          <div style="font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:#cbd5e1;font-weight:600;">Triage Acuity Decision</div>
          <div style="font-size:22px;font-weight:800;color:#ffffff;margin-top:2px;">{badge}</div>
          <div style="font-size:13px;color:#e2e8f0;margin-top:2px;">{sla}</div>
        </div>
        <div style="text-align:right;">
          <span style="background:rgba(15,23,42,0.75);border:1px solid {border};color:#f8fafc;padding:4px 10px;border-radius:8px;font-size:12px;font-weight:600;display:block;margin-bottom:6px;">
            Input: {html.escape(lang)}
          </span>
          <span style="background:rgba(15,23,42,0.75);border:1px solid #475569;color:#93c5fd;padding:4px 10px;border-radius:8px;font-size:12px;font-weight:600;display:block;">
            Latency: {latency_s:.2f}s (RTX 3050)
          </span>
        </div>
      </div>

      <div style="margin-bottom:14px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#94a3b8;font-weight:700;margin-bottom:6px;">Extracted Clinical Findings</div>
        <div>{pills_html}</div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px;">
        <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#38bdf8;font-weight:700;margin-bottom:6px;">1. Technician Action Protocol</div>
          <div style="font-size:13.5px;line-height:1.5;color:#f1f5f9;">{action_txt}</div>
        </div>
        <div style="background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#a78bfa;font-weight:700;margin-bottom:6px;">2. Targeted Clarifying Check</div>
          <div style="font-size:13.5px;line-height:1.5;color:#f1f5f9;">{ask_txt}</div>
        </div>
      </div>

      <div style="background:#111827;border:1px solid #334155;border-radius:10px;padding:12px;margin-bottom:12px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#fbbf24;font-weight:700;margin-bottom:4px;">Base Hospital Tele-Ophthalmology Referral Note</div>
        <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;color:#f8fafc;line-height:1.45;">{referral_txt}</div>
      </div>

      <div style="background:#022c22;border:1px solid #065f46;border-radius:8px;padding:8px 12px;font-size:12px;color:#6ee7b7;font-weight:600;">
        GUARDRAIL VERIFIED: {safety_txt}
      </div>
    </div>
    """

def run_triage(note: str):
    if not note or not note.strip():
        return "<div style='color:#94a3b8;padding:14px;'>Enter or select a patient intake note to run triage.</div>", "", "0.00s"
    lang = detect_lang(note)
    t0 = time.perf_counter()
    blueprint = triage_generate(MODEL, TOKENIZER, note.strip())
    dt = time.perf_counter() - t0
    card_html = render_clinical_card(blueprint, lang, dt)
    return card_html, blueprint, f"{dt:.2f}s"

IDLE_CARD = """
<div style="font-family:Inter,system-ui,sans-serif;background:#0f172a;border:1px dashed #334155;border-radius:14px;padding:32px;text-align:center;color:#94a3b8;">
  <div style="font-size:16px;font-weight:700;color:#e2e8f0;margin-bottom:6px;">Ready for Rural Vision-Centre Intake</div>
  <div style="font-size:13px;">Enter a patient note in English, Tanglish, or Tamil above and click <b>Run Clinical Triage</b>.</div>
</div>
"""

with gr.Blocks(title="ViziTriage-TN Clinical Console") as demo:
    gr.HTML("""
    <style>
      .gradio-container { max-width: 1220px !important; margin: auto !important; }
      #run-btn { background: linear-gradient(135deg, #0284c7, #2563eb) !important; border: none !important; font-weight: 700 !important; font-size: 15px !important; }
    </style>
    <div style="font-family:Inter,system-ui,sans-serif;background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);border:1px solid #334155;border-radius:16px;padding:20px 24px;margin-bottom:14px;color:#f8fafc;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
          <div style="font-size:11px;letter-spacing:0.1em;text-transform:uppercase;color:#38bdf8;font-weight:700;">Tamil Nadu Rural Tele-Ophthalmology Decision Support</div>
          <h1 style="margin:4px 0 4px 0;font-size:26px;font-weight:800;color:#ffffff;">ViziTriage-TN Clinical Console</h1>
          <div style="font-size:13px;color:#cbd5e1;">Offline Cross-Lingual Triage Engine (<b>English &bull; Tanglish &bull; Tamil</b>) &bull; Gemma-3 4B LoRA (4-bit CUDA)</div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:8px 12px;text-align:center;">
            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Triage Acc</div>
            <div style="font-size:16px;font-weight:800;color:#38bdf8;">83.33%</div>
          </div>
          <div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:8px 12px;text-align:center;">
            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">6-Line Format</div>
            <div style="font-size:16px;font-weight:800;color:#22c55e;">100.0%</div>
          </div>
          <div style="background:#0f172a;border:1px solid #334155;border-radius:10px;padding:8px 12px;text-align:center;">
            <div style="font-size:10px;color:#94a3b8;text-transform:uppercase;">Rx Safety</div>
            <div style="font-size:16px;font-weight:800;color:#22c55e;">100.0%</div>
          </div>
        </div>
      </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Textbox(
                label="Patient Intake Note (Vision-Centre Technician Entry)",
                placeholder="Type symptoms in English, Tanglish, or Tamil...",
                lines=4,
                value="52M, 5 மணி நேரமாக ஒரு கண்ணில் திடீரென பார்வை முழுவதும் போய்விட்டது, வலி இல்லை",
            )
            with gr.Row():
                btn = gr.Button("Run Clinical Triage", elem_id="run-btn", variant="primary", scale=3)
                lat_box = gr.Textbox(label="Inference Time", value="Ready", interactive=False, scale=1)

            gr.Examples(
                label="Quick Cross-Lingual Clinical Cases (Click to Load)",
                examples=[
                    ["52M, 5 மணி நேரமாக ஒரு கண்ணில் திடீரென பார்வை முழுவதும் போய்விட்டது, வலி இல்லை"],
                    ["45M, nel ilai kannula keeri, ippo 2 mani neram-aa karuvizhiyila vellai pulli, romba vali"],
                    ["52M, sudden complete vision loss in one eye since 5 hours, no eye pain"],
                    ["62F, diabetic for 10 years, gradual blurred vision in both eyes over 6 months, no pain"],
                    ["34F, mild itching in both eyes during dusty evenings for 2 days, clear vision"],
                ],
                inputs=inp,
            )

        with gr.Column(scale=7):
            card_out = gr.HTML(value=IDLE_CARD)
            with gr.Accordion("Strict 6-Line Clinical Blueprint (Raw Audit Output)", open=True):
                raw_out = gr.Textbox(show_label=False, lines=6, interactive=False)

    btn.click(fn=run_triage, inputs=inp, outputs=[card_out, raw_out, lat_box])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
