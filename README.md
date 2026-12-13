# 📚 StudyMate – AI-Powered Textbook Assistant

StudyMate is a simple AI-based learning assistant that helps students understand their textbooks without having to search through hundreds of pages manually.

Users can upload their textbooks in PDF or TXT format and ask questions based on the uploaded content. The application searches for relevant information and uses an AI language model to generate clear and understandable answers.

It also supports multiple languages, making it easier for students to learn in the language they are comfortable with.

## ✨ Features

- **Upload Textbooks:** Upload PDF and TXT files directly through the application.
- **Ask Questions:** Ask questions related to the uploaded study material.
- **AI-Powered Answers:** Get answers using a locally running Llama 3.2 model.
- **Multilingual Support:** Receive responses in English, Hindi, Marathi, and Hinglish.
- **Context-Based Search:** Finds relevant textbook content before generating an answer.
- **Source References:** View the original file name, page number, and retrieved textbook content.
- **Chat History:** Previous conversations are saved and can be accessed later.
- **Multiple Chat Sessions:** Start new conversations or switch between existing ones.
- **Duplicate File Detection:** Avoids processing the same textbook repeatedly within a chat.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Streamlit | User interface |
| Ollama | Running AI models locally |
| Llama 3.2 | Generating answers |
| nomic-embed-text-v2-moe | Generating text embeddings |
| ChromaDB | Storing and retrieving textbook vectors |
| SQLite | Managing chat history and document records |
| PyMuPDF | Extracting text from PDF files |

## ⚙️ How StudyMate Works

StudyMate uses **Retrieval-Augmented Generation (RAG)** to answer questions from uploaded textbooks.

The working process is:

1. The student uploads a PDF or TXT textbook.
2. The application extracts the text from the uploaded file.
3. The extracted content is divided into smaller sections called chunks.
4. Each chunk is converted into a numerical representation called an embedding using Ollama.
5. These embeddings and their corresponding text are stored in ChromaDB.
6. When a student asks a question, the application converts the question into an embedding.
7. ChromaDB searches for the most relevant textbook sections.
8. The retrieved content is passed to the Llama 3.2 model along with recent conversation history.
9. The model generates an answer in the language selected by the student.

This approach helps the application generate answers using the uploaded study material rather than relying entirely on the model's general knowledge.

## 📋 Requirements

Before running the project, make sure you have:

- Python 3.9 or above
- Ollama installed
- Required Python libraries
- Internet connection for the application images (optional)

You can download Ollama from:

https://ollama.com/

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

Move into the project directory:

```bash
cd StudyMate
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Required Libraries

```bash
pip install streamlit chromadb ollama pymupdf
```

### 4. Download the Ollama Models

Open your terminal and execute:

```bash
ollama pull llama3.2
```

Download the embedding model:

```bash
ollama pull nomic-embed-text-v2-moe
```

Make sure Ollama is running before starting the application.

### 5. Run the Application

If your main Python file is named `app.py`, execute:

```bash
streamlit run app.py
```

The application will open in your default browser.

## 📂 Project Structure

```text
StudyMate/
│
├── app.py
│
├── data/
│   ├── chat_history.db
│   └── chroma_db/
│
└── README.md
```

**Note:** The `data` directory and its database files are created automatically when the application runs for the first time.

## 💡 Why StudyMate?

Students often have large textbooks and study materials but finding the right information at the right time can be difficult.

StudyMate tries to make this process easier by allowing students to interact directly with their study material.

Instead of manually searching for a topic, students can simply upload their textbook and ask questions in their preferred language.

The main idea is to make textbook-based learning more interactive and accessible.

## ⚠️ Current Limitations

- Currently supports PDF and TXT files only.
- Scanned PDFs containing only images may not work because OCR is not implemented.
- Answer quality depends on the retrieved textbook content and the language model.
- Ollama and the required models must be installed locally.
- Model response speed depends on the computer's hardware.
- The application uses a limited amount of recent conversation history.

## 🔮 Future Improvements

Some improvements that could be added in future versions:

- Support for scanned PDFs using OCR.
- Better document management.
- More language options.
- Quiz and practice question generation.
- Text-to-speech functionality.
- Improved answer evaluation and feedback.

---

**StudyMate – Making textbook learning easier, one question at a time.**
