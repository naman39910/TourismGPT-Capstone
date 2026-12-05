
# 🌍 TourismGPT – AI-Powered Travel Assistant

An intelligent travel chatbot built using **Microsoft Phi-3 Mini**, fine-tuned with **QLoRA**, and enhanced with **Retrieval-Augmented Generation (RAG)** to provide contextual travel recommendations, itinerary planning, budget estimates, destination comparisons, and travel assistance.

TourismGPT combines Large Language Models (LLMs), semantic search, and a travel knowledge base to deliver relevant and informative travel responses.

---

## 🚀 Project Overview

TourismGPT is an AI-powered conversational travel assistant designed to simplify travel planning.

The system uses a fine-tuned Phi-3 Mini language model combined with a FAISS-based vector database containing travel information extracted from Wikivoyage.

### Key Features

- 🤖 AI Travel Assistant using Phi-3 Mini
- 🗺️ Personalized Itinerary Planning
- 💰 Travel Budget Estimation
- 🏨 Hotel Booking Assistance
- 🌍 Destination Comparison
- 🔄 Cancellation & Refund Support
- 🛡️ Local Customs & Travel Safety
- 🔎 RAG-based Knowledge Retrieval
- 💬 Interactive Gradio Chat Interface

---

## 🏗️ System Architecture

```text
                   USER QUERY
                       |
                       ▼
              GRADIO CHAT INTERFACE
                       |
                       ▼
                USER QUERY INPUT
                       |
                       ▼
              FAISS VECTOR SEARCH
                       |
                       ▼
           TOP-3 RELEVANT DOCUMENT CHUNKS
                       |
                       ▼
             RETRIEVED RAG CONTEXT
                       |
                       ▼
              FINE-TUNED PHI-3 MINI
                       |
               QLoRA ADAPTER + CONTEXT
                       |
                       ▼
                RESPONSE GENERATION
                       |
                       ▼
                TRAVEL ASSISTANT
                       |
                       ▼
                  USER RESPONSE
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Base LLM | Microsoft Phi-3 Mini 4K Instruct |
| Fine-Tuning | QLoRA |
| Fine-Tuning Framework | Unsloth |
| Model Optimization | 4-bit Quantization |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Retrieval | Semantic Search |
| Interface | Gradio |
| Development Environment | Google Colab |
| GPU | NVIDIA T4 |

---

## 🧠 Model Fine-Tuning

The project uses **Phi-3 Mini 4K Instruct**, a lightweight language model with approximately 3.85 billion parameters.

QLoRA fine-tuning was implemented using Unsloth to adapt the model for travel-related conversations.

### Fine-Tuning Configuration

| Parameter | Configuration |
|---|---|
| Base Model | microsoft/Phi-3-mini-4k-instruct |
| Fine-Tuning Method | QLoRA |
| LoRA Rank | 16 |
| LoRA Alpha | 16 |
| Quantization | 4-bit |
| Batch Size | 8 (2 × 4 gradient accumulation) |
| Training Steps | 300 |
| Learning Rate | 2e-4 |
| Scheduler | Cosine |
| Hardware | Google Colab T4 |

### Training Loss

| Training Step | Loss |
|---|---:|
| 25 | 1.729 |
| 50 | 1.067 |
| 75 | 0.793 |
| 300 | Converged |

---

## 📊 Dataset Description

The fine-tuning dataset combines travel-related information from multiple sources.

The documented final dataset contains approximately **2,220 instruction-output pairs** across six intent categories.

| Intent Category | Description |
|---|---|
| Itinerary Planning | Travel schedules and trip planning |
| Destination Comparison | Comparing travel destinations |
| Budget Estimation | Travel expenses and cost estimates |
| Hotel Booking Help | Hotel-related queries and assistance |
| Cancellation & Refund Support | Booking cancellation and refund queries |
| Local Customs & Safety | Cultural practices and travel safety |

### Dataset Sources

1. **TripAdvisor Hotel Reviews:** Hotel ratings, guest reviews and accommodation information.
2. **NLPC-UOM Travel Dataset 5000:** Travel questions covering planning, budgets and customs.
3. **Bitext Customer Support Dataset:** Customer support conversations adapted for travel-related assistance.

Training dataset:

`tourism_finetune.jsonl`

---

## 🔎 Retrieval-Augmented Generation (RAG)

RAG enhances the chatbot by retrieving relevant travel information before generating a response.

### Knowledge Base

- Source: English Wikivoyage XML Dump
- Approximately 5,000 articles
- 18,785 document chunks
- Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector Database: FAISS
- Similarity Search: Inner Product with normalized embeddings
- Retrieval: Top-3 relevant chunks

### RAG Workflow

1. User submits a travel-related question.
2. The question is converted into an embedding.
3. FAISS searches the travel knowledge base.
4. The most relevant document chunks are retrieved.
5. Retrieved information is combined with the user query.
6. Fine-tuned Phi-3 Mini generates the final response.

**Note:** The Wikivoyage dataset is not included in this repository because of its file size. It must be downloaded separately.

---

## 📁 Repository Structure

```text
TourismGPT-Capstone/
│
├── README.md
├── .gitignore
│
├── pipeline.py
│   └── Dataset preparation and processing
│
├── generate_ai_pairs.py
│   └── Additional AI-generated training pairs
│
├── tourism_finetune.jsonl
│   └── Fine-tuning dataset
│
├── finetune_phi3.ipynb
│   └── Phi-3 Mini QLoRA fine-tuning
│
├── rag_pipeline.ipynb
│   └── Wikivoyage processing and FAISS indexing
│
├── tourismgpt_ui.ipynb
│   └── Gradio chatbot interface
│
└── screenshots/
    └── Project screenshots
```

---

## ⚙️ Installation and Execution

The notebooks are designed primarily for Google Colab with GPU acceleration.

### Step 1: Clone the Repository

```bash
git clone https://github.com/naman39910/TourismGPT-Capstone.git

cd TourismGPT-Capstone
```

### Step 2: Install Dependencies

```bash
pip install datasets huggingface_hub pandas

pip install peft accelerate bitsandbytes

pip install sentence-transformers

pip install gradio
```

Install compatible Unsloth, TRL and FAISS versions as specified in the notebooks.

### Step 3: Prepare the Training Dataset

```bash
python pipeline.py
```

This processes the available datasets and generates:

```text
tourism_finetune.jsonl
```

To generate additional AI-based training pairs:

```bash
python generate_ai_pairs.py
```

Run this after the base dataset pipeline.

### Step 4: Fine-Tune Phi-3 Mini

1. Open `finetune_phi3.ipynb` in Google Colab.
2. Select a GPU runtime (T4).
3. Upload or mount the training dataset.
4. Execute the notebook cells.
5. Save the trained LoRA adapter to Google Drive.

### Step 5: Build the RAG Knowledge Base

Download the English Wikivoyage XML dump:

https://dumps.wikimedia.org/enwikivoyage/latest/enwikivoyage-latest-pages-articles.xml.bz2

Then:

1. Upload the XML dump to Google Drive.
2. Open `rag_pipeline.ipynb`.
3. Run the document extraction and preprocessing steps.
4. Generate embeddings.
5. Build and save the FAISS vector index.

### Step 6: Launch TourismGPT

1. Open `tourismgpt_ui.ipynb` in Google Colab.
2. Mount Google Drive.
3. Load the fine-tuned model adapter.
4. Load the FAISS vector index.
5. Run the Gradio application.

A Gradio share link will be generated for accessing the chatbot demo.

---

## 📸 Project Screenshots

Add your application screenshots to the `screenshots/` directory.

```markdown
![TourismGPT Interface](screenshots/tourismgpt_ui.png)

![Travel Assistant Demo](screenshots/tourismgpt_demo.png)

![Model Training](screenshots/model_training.png)
```

---

## 📈 Future Enhancements

- Integration with real-time flight and hotel APIs.
- Interactive maps and destination recommendations.
- Personalized travel recommendations.
- Multilingual travel assistance.
- Real-time weather integration.
- Improved response evaluation and hallucination detection.
- Cloud deployment using Docker and FastAPI.
- Conversation history and user authentication.

---

## ⚠️ Limitations

- Travel information depends on the available knowledge base and retrieved content.
- Hotel booking and refund responses are generated from fine-tuning data and are not connected to live booking platforms.
- RAG retrieval quality depends on semantic similarity.
- Generated travel recommendations should be verified against current official sources.
- The project is a prototype and does not execute actual travel bookings.

---

## 📚 References and Acknowledgements

- [Microsoft Phi-3 Mini](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
- [Unsloth](https://github.com/unslothai/unsloth)
- [Hugging Face](https://huggingface.co/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Gradio](https://www.gradio.app/)
- [Wikivoyage](https://en.wikivoyage.org/)
- [NLPC-UOM Travel Dataset](https://huggingface.co/datasets/NLPC-UOM/Travel-Dataset-5000)
- [Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

---

## 👨‍💻 Author

**Naman**

GitHub: [@naman39910](https://github.com/naman39910)

Project Repository:

https://github.com/naman39910/TourismGPT-Capstone

---

⭐ If you find this project interesting, consider giving the repository a star!

**TourismGPT – Making Travel Planning Smarter with Generative AI.**
