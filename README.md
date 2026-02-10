# VizyCam Bird Detection System — Edge AI on Raspberry Pi 5

## 📘 Overview

This repository contains a **Master’s-level engineering course project** focused on the
design, documentation, and evaluation of an **edge-based bird detection system** using
the **Raspberry Pi 5** and the **Vizy smart camera platform**.

The system performs **on-device (edge) inference** using a lightweight deep learning
model and is intended for **autonomous wildlife monitoring** in environments with
limited connectivity. The repository emphasizes **system design decisions, engineering
trade-offs, robustness, explainability, and sustainability**, supported by a
comprehensive LaTeX report.

---

## 🔍 Problem Description

Automated wildlife monitoring poses challenges related to long-term deployment,
energy efficiency, privacy, and unreliable network connectivity. Cloud-based solutions
often introduce latency, recurring costs, and data protection concerns, while manual
monitoring is labor-intensive and difficult to scale.

This project addresses these challenges by designing an **embedded edge-AI system**
that performs bird detection directly on the device. By avoiding cloud dependency,
the system enables **low-latency, privacy-preserving, and offline-capable operation**,
making it suitable for ecological monitoring scenarios.

---

## 🎯 Project Objectives

- Design an **embedded computer vision system** for bird detection  
- Perform **real-time inference on the edge device**  
- Avoid reliance on cloud infrastructure  
- Use **lightweight neural network architectures** suitable for constrained hardware  
- Analyze **robustness, explainability, and energy efficiency**  
- Document the system with **engineering and academic rigor**  

---

## 🧠 System Characteristics

- Edge-based AI inference (offline-capable)
- MobileNetV2-based lightweight CNN
- Optional hardware acceleration (AI-HAT)
- Offline data logging for analysis and validation
- Designed for long-term ecological monitoring

---

## 🗂️ Repository Structure

ML26-06-Vizy-CAM/
│
├── Assembly/ # Hardware assembly and integration documentation
├── AssumptionOfLiability/ # Cost analysis, component sourcing, and liability notes
├── Code/ # Source code for the bird detection system
│ └── BirdDetectionVizyCam/
│
├── Manual/ # User and operation manual (LaTeX)
├── MLbib/ # Bibliography (BibTeX references)
├── Poster/ # Academic poster
├── Presentations/ # Project presentation slides
├── ProjectManagement/ # Planning, milestones, and project organization
├── report/ # Full technical report (LaTeX)
│ └── data/
│ └── dataset.zip # Dataset used for training and evaluation
│
├── VizyVisionAI/ # Additional reference documentation
├── author.xlsx # Contributor and project metadata
└── README.md # Project overview (this file)


---

## 📁 Folder Descriptions (with Links)

- [`Assembly/`](Assembly/)  
  Hardware assembly instructions, including Raspberry Pi, camera, and accelerator
  integration.

- [`AssumptionOfLiability/`](AssumptionOfLiability/)  
  Cost breakdown, component sourcing, and liability-related documentation.

- [`Code/`](Code/)  
  Python source code implementing the embedded bird detection pipeline.

- [`Manual/`](Manual/)  
  User manual describing system setup, operation, and usage guidelines.

- [`MLbib/`](MLbib/)  
  BibTeX bibliography containing all academic references cited in the report.

- [`Poster/`](Poster/)  
  Visual summary of the project suitable for exhibitions or quick overview.

- [`Presentations/`](Presentations/)  
  Slide decks summarizing technical, architectural, and conceptual aspects.

- [`ProjectManagement/`](ProjectManagement/)  
  Project planning documents, timelines, and organizational material.

- [`report/`](report/)  
  Complete LaTeX report including:
  - Hardware evaluation
  - Imaging system and optics
  - MobileNetV2 architecture
  - Explainable AI (XAI)
  - Edge vs Cloud trade-offs
  - Energy efficiency and sustainability
  - Failure modes and robustness

- [`VizyVisionAI/`](VizyVisionAI/)  
  Additional reference material and external documentation related to the Vizy
  platform.

---

## 📄 Key Files

- `report/VizyCam_Report_2025.tex`  
  Main LaTeX entry point for the full technical report.

- `Code/BirdDetectionVizyCam/ModelArchitecture/Mobilenetv2.py`  
  Python implementation of the MobileNetV2-based embedded inference pipeline.

- `author.xlsx`  
  Contributor and administrative project information.

---

## ⚙️ Usage Notes

This repository is primarily **documentation-driven** and intended for:
- academic evaluation
- system understanding
- reproducibility of engineering decisions

Execution of the system requires:
- Raspberry Pi 5
- Vizy smart camera (IMX477-based)
- Optional AI-HAT accelerator
- Adequate power supply and active cooling

Model training is performed **offline**, while deployment focuses on **on-device
inference**.

---

## 🎓 Academic Context

This project was developed as part of a **Master’s-level engineering course project**.
It follows best practices in:
- embedded systems design
- edge AI and TinyML
- explainable and responsible AI
- energy-aware and sustainable computing

---

## 👥 Contributors

- **Daanyaal Parvaize**  
- **Ayush Plawat**

---

## 📚 References

All academic references, datasets, and technical sources are listed in the
[`MLbib/`](MLbib/) directory and cited throughout the LaTeX report.

---

## 📄 License & Disclaimer

This repository is part of the **Wings Hub ML academic initiative**.  
All materials are provided for **educational and research purposes only**.
