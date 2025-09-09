# Multilingual Document Intelligence System

This project is a powerful, web-based tool designed to analyze and interact with documents (PDFs and images). It leverages a suite of state-of-the-art machine learning models to provide text extraction, summarization, translation, text-to-speech, and question-answering capabilities in multiple languages.

## ✨ Features

* **Multi-Format Support:** Upload and process both **PDF** documents and **Image** files (`.png`, `.jpg`, `.jpeg`).
* **Intelligent Text Extraction:**
    * Uses `pdfplumber` for accurately extracting text from digital PDFs.
    * Employs **Optical Character Recognition (OCR)** via `pytesseract` and `OpenCV` for scanned documents and images.
* **AI-Powered Summarization:** Generates concise, abstractive summaries of long documents using optimized BART models. The logic is optimized to handle texts of any length by processing them in chunks.
* **Multilingual Translation:** Instantly translate the extracted text into multiple languages, including English, Hindi, Odia, French, and Spanish, powered by `deep_translator`.
* **Text-to-Speech (TTS):** 🔊 Listen to the translated text. This feature uses Google's TTS for most languages and a specialized `facebook/mms-tts-ory` model for high-quality Odia language audio.
* **Context-Aware Q&A:** Ask questions about your document in natural language. The system uses a sophisticated Retrieval-Augmented Generation (RAG) approach:
    1.  **Semantic Search:** It finds the most relevant passages in the document using `sentence-transformers` and a `FAISS` vector index.
    2.  **Answering:** It then feeds this context to a `distilbert-base-cased-distilled-squad` model to generate a precise answer.
* **Interactive Web UI:** A user-friendly and responsive interface built with **Gradio**.

## ⚙️ Technology Stack & Architecture

This application integrates several powerful libraries and pre-trained models to create a seamless workflow.

### Core Technologies

* **Web Framework:** `Gradio`
* **ML/NLP Backend:** `PyTorch`, `Hugging Face Transformers`
* **PDF Processing:** `pdfplumber`, `PyPDF2`
* **Image Processing & OCR:** `OpenCV`, `pytesseract`
* **Vector Search:** `FAISS (Facebook AI Similarity Search)`
* **Language Tools:** `nltk`, `langdetect`, `deep_translator`
* **Text-to-Speech:** `gTTS`, `scipy`

### Hugging Face Models Used

* **Summarization:** Multiple lightweight options with fallbacks:
  - [`facebook/bart-base`](https://huggingface.co/facebook/bart-base) - Primary model for high-quality abstractive summaries
  - [`sshleifer/distilbart-cnn-12-6`](https://huggingface.co/sshleifer/distilbart-cnn-12-6) - Fallback distilled model
  - [`google/pegasus-xsum`](https://huggingface.co/google/pegasus-xsum) - Alternative summarization model
  - [`t5-small`](https://huggingface.co/t5-small) - Lightweight T5 model

* **Question Answering:** [`distilbert-base-cased-distilled-squad`](https://huggingface.co/distilbert-base-cased-distilled-squad) - A lightweight and fast model fine-tuned for extractive question answering.

* **Sentence Embeddings:** [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) - A model that converts sentences into numerical vectors, capturing their semantic meaning. This is the backbone of our Q&A semantic search.

* **Odia TTS:** [`facebook/mms-tts-ory`](https://huggingface.co/facebook/mms-tts-ory) - Part of Meta's Massively Multilingual Speech project, providing high-quality text-to-speech for the Odia language.

### Workflow

1.  **File Upload:** The user uploads a PDF or image file via the Gradio interface.
2.  **Text Extraction:** The system detects the file type and uses either `pdfplumber` (for PDFs) or `pytesseract` (for images) to extract the raw text.
3.  **Core Analysis (in parallel):**
    * **Language Detection:** Automatically detects the language of extracted text using `langdetect`.
    * **Summarization:** The extracted text is passed to lightweight BART models to generate optimized summaries.
    * **Indexing:** The text is split into sentences, and each sentence is converted into a vector embedding using the Sentence Transformer model. These vectors are then stored in a FAISS index for fast similarity searches.
4.  **User Interaction:**
    * **Translation:** The user selects a target language. The extracted text is sent to the `GoogleTranslator` for translation.
    * **Text-to-Speech:** The translated text is converted into audio using appropriate TTS engines.
    * **Question Answering:** The user asks a question. The system converts the question into a vector embedding, searches the FAISS index to find the most relevant sentences (the context), and then passes the question and context to the DistilBERT model to find the answer.
5.  **Display:** All outputs (extracted text, summary, translation, audio, and answers) are displayed in the Gradio UI.

## 🚀 Setup and Installation

Follow these steps to run the project on your local machine.

### 1. Prerequisites

* **Python 3.8+**
* **Tesseract OCR Engine:** `pytesseract` is a Python wrapper for Google's Tesseract-OCR Engine. You must install the engine itself on your system.
    * **Windows:** Download and run the installer from the [Tesseract at UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) page. Make sure to add the Tesseract installation directory to your system's PATH.
    * **macOS:** `brew install tesseract`
    * **Linux (Debian/Ubuntu):** `sudo apt-get install tesseract-ocr`

### 2. Clone the Repository

```bash
git clone https://github.com/yourusername/multilingual-document-intelligence.git
cd multilingual-document-intelligence
```

### 3. Create a Virtual Environment

It's highly recommended to use a virtual environment to manage dependencies.

```bash
# Create the environment
python -m venv myenv

# Activate it
# On Windows
myenv\Scripts\activate

# On macOS/Linux
source myenv/bin/activate
```

### 4. Install Dependencies

Install all the necessary Python packages:

```bash
pip install gradio PyPDF2 opencv-python pytesseract langdetect deep-translator pdfplumber transformers sentence-transformers faiss-cpu nltk scipy gtts torch
```

**Note:** The first run will download several GB of model files from Hugging Face. This may take some time depending on your internet connection.

### 5. Run the Application

Once the installation is complete, launch the Gradio application:

```bash
python app_fixed.py
```

The application will start, and you can access it by opening the local URL (e.g., `http://127.0.0.1:7861`) displayed in your terminal. The browser should open automatically.

## 📄 How to Use

1.  **Upload:** Drag and drop or click to upload a PDF or image file.
2.  **Analyze:** The application will automatically:
    - Extract text from your document
    - Detect the language
    - Generate a concise summary
3.  **Translate:** 
    - Select a target language from the dropdown menu
    - Click the "🔄 Translate" button
4.  **Listen:** 
    - After translation, click the "🔊 Listen" button to hear the audio version
    - Supports high-quality Odia TTS along with other languages
5.  **Ask Questions:** 
    - Type a question about the document in the "Ask a question..." box
    - Click "❓ Get Answer" to get AI-powered responses based on document content


## 🏗️ Project Structure

```
multilingual-document-intelligence/
├── app_fixed.py              # Main application with optimized models
├── README.md                 # This file
├── requirements.txt          # Python dependencies (if created)
└── myenv/                   # Virtual environment (created during setup)
```


## 🙏 Acknowledgments

* **Hugging Face** for providing state-of-the-art pre-trained models
* **Meta AI** for the MMS-TTS models supporting multilingual speech
* **Google** for Tesseract OCR and translation services
* **Gradio** for the excellent web interface framework
* **Facebook Research** for FAISS vector search capabilities

## 📊 Performance Notes

* **First Run:** May take 10-30 minutes to download models (~2-3GB total)
* **Subsequent Runs:** Start in 30-60 seconds
* **Memory Usage:** ~2-4GB RAM depending on document size
* **Supported Languages:** 50+ languages for translation, optimized TTS for Odia
* **File Size Limits:** PDFs up to 50MB, images up to 10MB recommended

## 🚀 Future Enhancements

- [ ] Support for more document formats (DOCX, TXT)
- [ ] Batch processing capabilities
- [ ] Advanced summarization options
- [ ] Custom model fine-tuning interface
- [ ] API endpoints for integration
- [ ] Mobile-responsive design improvements
- [ ] Cloud deployment options

---

**Built with ❤️ using Python, PyTorch, and Hugging Face Transformers**
