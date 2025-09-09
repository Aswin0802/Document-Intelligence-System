import gradio as gr
import sys
import traceback
import os
import tempfile
import torch

print("Starting application...")
print(f"Python version: {sys.version}")
print(f"Current working directory: {os.getcwd()}")

# Import libraries with error handling
try:
    from PyPDF2 import PdfReader
    print("✓ PyPDF2 imported successfully")
except ImportError as e:
    print(f"✗ PyPDF2 import failed: {e}")
    sys.exit(1)

try:
    import cv2
    print("✓ OpenCV imported successfully")
except ImportError as e:
    print(f"✗ OpenCV import failed: {e}")
    sys.exit(1)

try:
    import pytesseract
    print("✓ pytesseract imported successfully")
except ImportError as e:
    print(f"✗ pytesseract import failed: {e}")
    sys.exit(1)

try:
    from langdetect import detect
    print("✓ langdetect imported successfully")
except ImportError as e:
    print(f"✗ langdetect import failed: {e}")
    sys.exit(1)

try:
    from deep_translator import GoogleTranslator
    print("✓ deep_translator imported successfully")
except ImportError as e:
    print(f"✗ deep_translator import failed: {e}")
    sys.exit(1)

try:
    import pdfplumber
    print("✓ pdfplumber imported successfully")
except ImportError as e:
    print(f"✗ pdfplumber import failed: {e}")
    sys.exit(1)

try:
    import nltk
    from nltk.tokenize import sent_tokenize
    print("✓ NLTK imported successfully")
except ImportError as e:
    print(f"✗ NLTK import failed: {e}")
    sys.exit(1)

try:
    import scipy.io.wavfile as wav
    print("✓ scipy imported successfully")
except ImportError as e:
    print(f"✗ scipy import failed: {e}")
    sys.exit(1)

# ---------- Initialize NLTK ----------
print("Downloading NLTK punkt...")
try:
    nltk.download("punkt", quiet=True)
    print("✓ NLTK punkt downloaded successfully")
except Exception as e:
    print(f"✗ NLTK punkt download failed: {e}")

# ---------- Load Heavy Models with Error Handling ----------
print("Loading models... This may take a while...")

# Load transformers models
try:
    from transformers import pipeline
    print("✓ transformers imported successfully")
    
    print("Loading BART summarization model...")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    print("✓ BART model loaded successfully")
except Exception as e:
    print(f"✗ BART model loading failed: {e}")
    summarizer = None

try:
    print("Loading DistilBERT QA model...")
    qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    print("✓ DistilBERT QA model loaded successfully")
except Exception as e:
    print(f"✗ DistilBERT QA model loading failed: {e}")
    qa_model = None

try:
    from sentence_transformers import SentenceTransformer
    print("Loading sentence transformer (this may take a few minutes)...")
    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    print("✓ Sentence transformer loaded successfully")
except Exception as e:
    print(f"✗ Sentence transformer loading failed: {e}")
    embedder = None

try:
    import faiss
    print("✓ FAISS imported successfully")
except ImportError as e:
    print(f"✗ FAISS import failed: {e}")
    faiss = None

# MMS-TTS model (optional - comment out if causing issues)
try:
    print("Loading MMS-TTS model...")
    mms_tts_pipeline = pipeline("text-to-speech", model="facebook/mms-tts-ory")
    print("✓ MMS-TTS model loaded successfully")
except Exception as e:
    print(f"✗ MMS-TTS model loading failed: {e}")
    print("Continuing without Odia TTS support...")
    mms_tts_pipeline = None

print("All models loaded. Starting application...")

# ---------- Helper Functions ----------

def extract_text_from_pdf(pdf_file):
    """Extract text from PDF using pdfplumber"""
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"PDF extraction error: {e}")
        return f"Error extracting PDF: {str(e)}"
    return text

def extract_text_from_image(img_path):
    """Extract text from image using OCR"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return "Error: Could not load image"
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        print(f"OCR error: {e}")
        return f"Error extracting text from image: {str(e)}"

def summarize_text(text, max_chunk=800):
    """Summarize text using BART model with optimized parameters"""
    if not summarizer:
        return "⚠️ Summarization model not available"
    
    if len(text.strip()) < 50:
        return "⚠️ Text too short for summarization."
    
    try:
        sentences = sent_tokenize(text)
        summaries, chunk = [], ""
        
        for sent in sentences:
            if len(chunk) + len(sent) < max_chunk:
                chunk += " " + sent
            else:
                if chunk.strip():
                    # Calculate optimal max_length (should be shorter than input)
                    input_length = len(chunk.split())
                    optimal_max_length = min(150, max(30, input_length // 3))  # 1/3 of input length
                    optimal_min_length = min(20, optimal_max_length // 2)
                    
                    summary = summarizer(
                        chunk, 
                        max_length=optimal_max_length,
                        min_length=optimal_min_length,
                        do_sample=False,
                        truncation=True
                    )
                    summaries.append(summary[0]["summary_text"])
                chunk = sent
        
        # Handle the last chunk
        if chunk.strip():
            input_length = len(chunk.split())
            optimal_max_length = min(150, max(30, input_length // 3))
            optimal_min_length = min(20, optimal_max_length // 2)
            
            summary = summarizer(
                chunk,
                max_length=optimal_max_length,
                min_length=optimal_min_length,
                do_sample=False,
                truncation=True
            )
            summaries.append(summary[0]["summary_text"])
        
        final_summary = " ".join(summaries)
        
        # If the combined summary is still too long, summarize it again
        if len(final_summary.split()) > 200:
            input_length = len(final_summary.split())
            optimal_max_length = min(150, max(50, input_length // 2))
            optimal_min_length = min(30, optimal_max_length // 2)
            
            final_summary = summarizer(
                final_summary,
                max_length=optimal_max_length,
                min_length=optimal_min_length,
                do_sample=False,
                truncation=True
            )[0]["summary_text"]
        
        return final_summary
        
    except Exception as e:
        print(f"Summarization error: {e}")
        return f"⚠️ Summarization failed: {str(e)}"

def translate_text(text, lang):
    """Translate text using Google Translator"""
    try:
        if not text.strip():
            return ""
        translator = GoogleTranslator(source="auto", target=lang)
        return translator.translate(text)
    except Exception as e:
        print(f"Translation error: {e}")
        return f"⚠️ Translation failed: {str(e)}"

def text_to_speech(text, lang="en"):
    """Convert text to speech"""
    if not text.strip():
        return None
    
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    
    try:
        if lang == "or" and mms_tts_pipeline:  # Odia uses Meta MMS-TTS-Ori
            audio_output = mms_tts_pipeline(text)
            wav.write(tmp_file.name, rate=audio_output["sampling_rate"], data=audio_output["audio"][0])
            return tmp_file.name
        else:  # Use gTTS for other languages
            try:
                import gtts
                tts = gtts.gTTS(text=text, lang=lang)
                mp3_file = tmp_file.name.replace(".wav", ".mp3")
                tts.save(mp3_file)
                return mp3_file
            except ImportError:
                return None
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def build_faiss_index(text):
    """Build FAISS index for similarity search"""
    if not embedder or not faiss:
        return None, None
    
    try:
        sentences = sent_tokenize(text)
        if not sentences:
            return None, None
        
        embeddings = embedder.encode(sentences)
        
        # Ensure embeddings are 2D
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
        
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings.astype('float32'))
        return index, sentences
    except Exception as e:
        print(f"FAISS index error: {e}")
        return None, None

def answer_question(question, index, sentences):
    """Answer questions using the document context"""
    if not qa_model or index is None or sentences is None:
        return "⚠️ Q&A functionality not available."
    
    try:
        q_emb = embedder.encode([question])
        D, I = index.search(q_emb.astype('float32'), k=min(3, len(sentences)))
        context = " ".join([sentences[i] for i in I[0] if i < len(sentences)])
        
        if not context.strip():
            return "⚠️ No relevant context found."
        
        answer = qa_model(question=question, context=context)
        return answer["answer"]
    except Exception as e:
        print(f"Q&A error: {e}")
        return f"⚠️ Question answering failed: {str(e)}"

# ---------- Main Processing ----------
document_cache = {}

def process_file(file_path):
    """Process uploaded file and extract information"""
    if not file_path:
        return None, None, None, None, None, None

    try:
        ext = os.path.splitext(file_path)[1].lower()
        text, summary, image = "", None, None

        if ext == ".pdf":
            text = extract_text_from_pdf(file_path)
            if text and len(text.strip()) > 50:
                summary = summarize_text(text)
        elif ext in [".png", ".jpg", ".jpeg"]:
            text = extract_text_from_image(file_path)
            image = file_path
        else:
            return "⚠️ Unsupported file format.", None, None, None, None, None

        # Detect language
        detected_lang = "unknown"
        if text and text.strip():
            try:
                detected_lang = detect(text)
            except:
                detected_lang = "unknown"

        # Build FAISS index
        index, sentences = None, None
        if file_path not in document_cache:
            index, sentences = build_faiss_index(text)
            if index is not None:
                document_cache[file_path] = (index, sentences)
        else:
            index, sentences = document_cache[file_path]

        return detected_lang, text, summary, image, index, sentences

    except Exception as e:
        error_msg = f"⚠️ Error processing file: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return error_msg, None, None, None, None, None

# UI Functions
def translate_text_ui(text, target_lang):
    if not text:
        return ""
    return translate_text(text, target_lang)

def text_to_speech_ui(text, lang="en"):
    if not text:
        return None
    return text_to_speech(text, lang)

def generate_answer_ui(question, index, sentences):
    if not question or index is None:
        return ""
    return answer_question(question, index, sentences)

# ---------- Gradio UI ----------
print("Creating Gradio interface...")

with gr.Blocks(title="Multilingual Document Intelligence") as demo:
    gr.Markdown("## 📑 Multilingual Document Intelligence System with TTS")
    gr.Markdown("Upload a PDF document or image to extract text, get summaries, translations, and ask questions!")

    with gr.Row():
        file_input = gr.File(label="Upload your Document or Image", file_types=[".pdf", ".png", ".jpg", ".jpeg"])

    with gr.Row():
        with gr.Column(scale=1):
            detected_lang = gr.Textbox(label="Detected Language", interactive=False)
        with gr.Column(scale=3):
            extracted_text = gr.Textbox(label="Extracted Text", interactive=False, lines=8, max_lines=10)

    with gr.Row():
        with gr.Column():
            summary_text = gr.Textbox(label="📄 Document Summary", interactive=False, lines=5)
        with gr.Column():
            uploaded_image = gr.Image(label="Uploaded Image", interactive=False)

    gr.Markdown("### Translation & Text-to-Speech")
    with gr.Row():
        with gr.Column():
            target_lang = gr.Dropdown(
                choices=[("English", "en"), ("Hindi", "hi"), ("Odia", "or"), ("French", "fr"), ("Spanish", "es")], 
                value="en", 
                label="Translate To:"
            )
            translate_btn = gr.Button("🔄 Translate", variant="primary")
        with gr.Column():
            translated_text = gr.Textbox(label="Translated Text", interactive=False, lines=5)
            tts_btn = gr.Button("🔊 Listen")
            tts_audio = gr.Audio(label="Audio Output", interactive=False)

    gr.Markdown("### Question & Answer")
    with gr.Row():
        question_input = gr.Textbox(
            label="Ask a question about the document...", 
            placeholder="What is the main topic of this document?",
            lines=2
        )
        answer_btn = gr.Button("❓ Get Answer", variant="primary")
    
    answer_output = gr.Textbox(label="Answer", interactive=False, lines=3)

    # Hidden states
    index_state = gr.State()
    sentences_state = gr.State()

    # Event handlers
    file_input.change(
        process_file,
        inputs=[file_input],
        outputs=[detected_lang, extracted_text, summary_text, uploaded_image, index_state, sentences_state]
    )

    translate_btn.click(
        translate_text_ui,
        inputs=[extracted_text, target_lang],
        outputs=translated_text
    )

    tts_btn.click(
        text_to_speech_ui,
        inputs=[translated_text, target_lang],
        outputs=tts_audio
    )

    answer_btn.click(
        generate_answer_ui,
        inputs=[question_input, index_state, sentences_state],
        outputs=answer_output
    )

if __name__ == "__main__":
    try:
        print("Launching Gradio interface...")
        # Try multiple ports in case 7860 is busy
        for port in range(7860, 7870):
            try:
                demo.launch(
                    server_name="127.0.0.1",
                    server_port=port,
                    share=False,
                    debug=True,
                    show_error=True,
                    inbrowser=True  # Automatically open browser
                )
                break
            except OSError as e:
                if "port" in str(e).lower():
                    print(f"Port {port} is busy, trying next port...")
                    continue
                else:
                    raise e
        else:
            print("Could not find an available port. Try closing other Gradio instances.")
    except Exception as e:
        print(f"Failed to launch Gradio: {e}")
        traceback.print_exc()