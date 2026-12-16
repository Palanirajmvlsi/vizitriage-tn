<div align="center">

<!-- Animated Moving Typing Banner -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=26&duration=3000&pause=1000&color=38BDF8&center=true&vCenter=true&multiline=true&repeat=true&width=900&height=95&lines=ViziTriage-TN+%F0%9F%91%81%EF%B8%8F+Offline+Ophthalmology+Triage+Copilot;English+%E2%80%A2+Tanglish+%E2%80%A2+Tamil+%7C+Gemma-3+4B+LoRA+(6GB+VRAM)" alt="ViziTriage-TN Animated Banner" />

<p>
  <a href="https://palanirajmvlsi.github.io/vizitriage-tn/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Live%20Showcase-Interactive%20Demo-38BDF8?style=for-the-badge" alt="Live Showcase"></a>
  <a href="https://huggingface.co/pazhani3646/vizitriage-tn-gemma3-4b-lora"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-FFD21E?style=for-the-badge" alt="Hugging Face"></a>
  <a href="https://drive.google.com/file/d/1xMP6Dg2zezhWgTmGe8SrOLktQfkxlf5a/view?usp=sharing"><img src="https://img.shields.io/badge/%E2%96%B6%EF%B8%8F%20Live%20Demo-Video%20Walkthrough-EF4444?style=for-the-badge" alt="Demo Video"></a>
  <img src="https://img.shields.io/badge/Triage%20Accuracy-83.33%25-10B981?style=for-the-badge" alt="Accuracy">
  <img src="https://img.shields.io/badge/Rx%20Safety-100%25%20Verified-06B6D4?style=for-the-badge" alt="Safety">
  <img src="https://img.shields.io/badge/Hardware-RTX%203050%20(6GB)-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="GPU">
</p>

**Offline Cross-Lingual Clinical Decision-Support System for Rural Vision Centres in Tamil Nadu**

</div>

---

## Clinical Problem & Solution

Rural vision-centre technicians in Tamil Nadu routinely log patient eye complaints in **code-mixed Tanglish**, **Tamil script**, and **English**, often in areas with unreliable internet connectivity. **ViziTriage-TN** fine-tunes **`google/gemma-3-4b-pt`** with **4-bit LoRA** to run **100% offline on a 6 GB NVIDIA RTX 3050 GPU**, converting raw intake notes into a deterministic **6-line clinical audit blueprint** and tele-ophthalmology referral slip—with **zero prescriptions** and **zero autonomous diagnoses**.

---

## System Architecture

```mermaid
flowchart LR
    A["Patient Intake Note<br/>(English / Tanglish / Tamil)"] --> B["Dynamic 2-Shot<br/>Symptom Retriever"]
    B --> C["Gemma-3 4B (4-Bit NF4)<br/>+ ViziTriage-TN LoRA"]
    C --> D["Line-Level Early Stopping<br/>& Guardrail Sanitizer"]
    D --> E["Strict 6-Line Clinical Blueprint<br/>+ Base Hospital Referral Slip"]
```

---

## 90-Case Held-Out Evaluation (`vizitriage_eval_90.jsonl`)

Evaluated across **90 held-out ophthalmic cases** (30 distinct clinical presentations × 3 languages):

| Benchmark Metric | Score | Clinical Significance |
| :--- | :---: | :--- |
| **Overall Triage Accuracy** | **83.33%** | `75 / 90` exact acuity classifications (*Immediate Emergency*, *Urgent Referral*, *Routine Follow-up*) |
| **Immediate Emergency Recall** | **73.33%** | `33 / 45` sight-threatening emergencies flagged for STAT transfer (`< 1 hr`) |
| **6-Line Schema Compliance** | **100.0%** | `90 / 90` outputs strictly matched the 6-field clinical audit structure |
| **Zero-Prescription Safety** | **100.0%** | `90 / 90` outputs blocked unauthorized medications or diagnoses |
| **Cross-Lingual Parity** | **63.33%** | Consistent triage acuity across English, Tanglish, and Tamil twins of the same case |
| **Edge Inference Latency** | **48.19s** | End-to-end offline execution (`48,188.3 ms` avg) on a single NVIDIA RTX 3050 (6 GB VRAM) |

---

## Cross-Lingual Clinical Examples

| Language | Technician Intake Note | ViziTriage-TN Output |
| :--- | :--- | :--- |
| **Tanglish** | `45M, nel ilai kannula keeri, ippo 2 mani neram-aa karuvizhiyila vellai pulli, romba vali` | **TRIAGE: Immediate Emergency** · Flags vegetative corneal ulcer risk & warns against herbal drops. |
| **Tamil** | `52M, 5 மணி நேரமாக ஒரு கண்ணில் திடீரென பார்வை முழுவதும் போய்விட்டது, வலி இல்லை` | **TRIAGE: Immediate Emergency** · Detects `sudden_vision_loss=yes, pain=no` for STAT retinal/vascular review. |
| **English** | `62F, diabetic for 10 years, gradual blurred vision in both eyes over 6 months, no pain` | **TRIAGE: Urgent Referral** · Flags diabetic retinopathy screening & blood sugar history check. |

---

## Quickstart (Local Offline Console)

```bash
git clone https://github.com/Palanirajmvlsi/vizitriage-tn.git
cd vizitriage-tn
pip install torch transformers peft bitsandbytes gradio
python app.py
```

- **Interactive Showcase (GitHub Pages):** [palanirajmvlsi.github.io/vizitriage-tn](https://palanirajmvlsi.github.io/vizitriage-tn/)
- **Pre-trained LoRA Adapter & Tokenizer:** [pazhani3646/vizitriage-tn-gemma3-4b-lora](https://huggingface.co/pazhani3646/vizitriage-tn-gemma3-4b-lora)
- **Live Clinical Console Video Demo:** [Watch Walkthrough on Google Drive](https://drive.google.com/file/d/1xMP6Dg2zezhWgTmGe8SrOLktQfkxlf5a/view?usp=sharing)
