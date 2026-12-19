# PetVision | Multi-Task Pet Classification & Multimodal AI

**Grade A final-year project** — a hybrid computer-vision and multimodal-AI system that identifies pets and verifies its own predictions instead of acting as a black box.

**My role:** Team Coordinator & ML/AI Engineer

## Highlights

- **MobileNetV2 multi-task CNN** predicting four attributes from a single image: **species, breed, size, and coat**.
- Trained on a **balanced 50K-image training subset** curated from **146K raw images**.
- **95.2% species-recognition accuracy**.
- **Weighted focal loss** to handle severe class imbalance across breeds.
- **Grad-CAM** visual explanations so users can see which image regions drove each prediction.
- **Biological-consistency guardrails**: a deterministic logic layer cross-references CNN predictions against a breed-attribute knowledge base and flags biologically inconsistent combinations.
- **Streamlit app** with a diagnostic-style interface for uploading photos and reviewing results.
- **Pixtral-12B structured JSON prompting**: a multimodal LLM verification layer that returns schema-constrained JSON, cross-checking the CNN output.
- The LLM layer **improved breed accuracy from 49.34% to 56.37%**.
- Inference improved from a local **Llama 3.2 Vision** setup at **2-3 min/image** to **Pixtral cloud at about 10 sec/image**.

## How It Works

1. **Perception (CNN):** MobileNetV2 multi-task model extracts species, breed, size, and coat predictions, with Grad-CAM heatmaps.
2. **Logic (Guardrails):** Predictions are validated against biological constraints (e.g. species-breed-size consistency) before being shown.
3. **Cognition (Multimodal LLM):** Pixtral-12B receives the image plus CNN results and returns structured JSON verification and health-oriented observations.

## Tech Stack

- Python
- TensorFlow / Keras (MobileNetV2 multi-task learning)
- OpenCV, Grad-CAM (explainable AI)
- Mistral AI Pixtral-12B (multimodal LLM, structured JSON prompting)
- Streamlit
- Pandas, NumPy

## Contributors

- **WONG Ho Yin** — Team Coordinator & ML/AI Engineer (Logic Guardrails)
- **LEE Cheuk Man** — CNN Architecture
- **KWOK Chung Yi** — Data Engineering
- **CHEUNG Man Ho** — Frontend & UI

## Recognition

🏆 **Grade A final-year project**, selected for [HKMU Best Projects (Yearly Selected 2025-2026)](https://www.hkmu.edu.hk/st/computing/fyp/best-projects/).
