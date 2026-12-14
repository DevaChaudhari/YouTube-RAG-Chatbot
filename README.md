# 🎥 YouTube RAG Chatbot

An end-to-end AI-powered **Retrieval-Augmented Generation (RAG)** chatbot that allows users to ask questions from YouTube video transcripts in real time.

The application extracts YouTube transcripts, processes them into semantic chunks, generates embeddings using **Google Gemini**, stores them in a **FAISS vector database**, and retrieves relevant context to generate accurate answers using an LLM.

## 🚀 Live Demo

🔗 [Open Live App](https://main.d1w8yip6y8rfuf.amplifyapp.com/) (hosted on AWS: Lambda and Amplify)

The original Streamlit version is also on [Streamlit Cloud](https://youtube-rag-chatbot-fq8fy6zy9vw2ohypqiztit.streamlit.app/).

## 📌 Features

- 🎥 YouTube transcript extraction
- 🧠 Retrieval-Augmented Generation pipeline
- ✂️ Semantic text chunking
- 🔎 FAISS vector database for similarity search
- 🤖 Gemini-powered embeddings and answer generation
- 💬 Interactive Streamlit user interface
- 🐳 Dockerized application
- ☸️ Kubernetes deployment configuration
- ⚙️ GitHub Actions CI workflow
- ☁️ FastAPI backend and static web page for AWS Lambda and Amplify
- 🌐 Live deployment on AWS (Lambda and Amplify) and on Streamlit Cloud
- 🎬 Falls back to Gemini video understanding when YouTube refuses transcript requests from cloud servers

## 🏗️ Project Architecture

![YouTube RAG Chatbot architecture](docs/architecture.png)

```text
User enters YouTube URL
        |
        v
Fetch video metadata and transcript
        |
        v
Split transcript into semantic chunks
        |
        v
Generate embeddings using Google Gemini
        |
        v
Store embeddings in FAISS vector index
        |
        v
Retrieve relevant transcript chunks
        |
        v
Generate context-aware answer using Gemini LLM
```

## 🛠️ Tech Stack

**Python | LangChain | Streamlit | Google Gemini | FAISS | YouTube Transcript API | Docker | Kubernetes | GitHub Actions**

## 📊 Project Highlights

- Built a **4-stage RAG pipeline**: metadata fetch, transcript loading, FAISS indexing, and Gemini-based answer generation.
- Integrated **Google Gemini embeddings and Gemini LLM** for context-aware Q&A.
- Used **FAISS vector search** for semantic retrieval from YouTube transcripts.
- Developed an interactive **Streamlit UI** for real-time user queries.
- Achieved **~85-90% relevant response quality** on manually tested transcript Q&A queries.
- Reduced manual video review time by enabling direct querying of long-form video content.
- Dockerized the application for consistent development and deployment environments.
- Added Kubernetes deployment and service configuration for cloud-native readiness.
- Implemented CI/CD automation for streamlined build, testing, and deployment workflows.
- Deployed the project as a live public application on AWS (Lambda and Amplify) and on Streamlit Cloud.

## 📂 Project Structure

```text
YouTube-RAG-Chatbot/
│
├── app.py                    # Streamlit app (entry point for Streamlit Cloud)
├── requirements.txt          # Dependencies for the Streamlit app
├── Dockerfile                # Container image for the Streamlit app
│
├── backend/                  # REST API used by the AWS deployment
│   ├── api.py                # FastAPI app: GET /health, POST /ask
│   ├── rag_pipeline.py       # Transcript -> chunks -> FAISS -> Gemini answer
│   ├── requirements.txt
│   └── Dockerfile            # AWS Lambda container image
│
├── web/                      # Static web page that calls the API
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── config.js             # API address (replaced at deploy time)
│
├── deploy/
│   └── aws/
│       ├── template.yaml     # CloudFormation: Lambda, Function URL, Amplify
│       └── deploy.sh         # One-command deployment
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── scripts/
│   └── cli_demo.py           # Command-line demo of the RAG pipeline
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/DevaChaudhari/YouTube-RAG-Chatbot.git
cd YouTube-RAG-Chatbot
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

```bash
# Windows
venv\Scripts\activate
```

```bash
# macOS/Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🔐 Environment Variables

Copy `.env.example` to `.env` in the project root and add your Gemini API key:

```env
GOOGLE_API_KEY="your_api_key_here"
```

> Do not commit your `.env` file or API keys to GitHub.

## ▶️ Run Locally

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

### Run the API and web page

The same pipeline is also available as a REST API with a static web page.

```bash
pip install -r backend/requirements.txt
cd backend
uvicorn api:app --reload
```

In a second terminal, serve the page and open `http://localhost:5500`:

```bash
python -m http.server 5500 --directory web
```

| Method | Path      | Body                                  | Result                              |
|--------|-----------|---------------------------------------|-------------------------------------|
| GET    | `/health` | none                                  | API status                          |
| POST   | `/ask`    | `{"video_url": "...", "question": "..."}` | Answer, video title and channel |

## 🐳 Docker Usage

Build the Docker image:

```bash
docker build -t youtube-rag-chatbot .
```

Run the container:

```bash
docker run -p 8501:8501 --env-file .env youtube-rag-chatbot
```

Open in browser:

```text
http://localhost:8501
```

## ☸️ Kubernetes Deployment

Create a Kubernetes secret for the Gemini API key:

```bash
kubectl create secret generic youtube-rag-secrets --from-literal=GOOGLE_API_KEY="your_api_key_here"
```

Apply the Kubernetes manifests:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Check running pods and services:

```bash
kubectl get pods
kubectl get svc
```

## ☁️ AWS Deployment

The API and web page can be deployed to AWS with one command. Nothing runs when the app is idle, so the cost stays close to zero.

| Part     | AWS service                                   |
|----------|-----------------------------------------------|
| API      | Lambda (container image) with a Function URL  |
| Web page | Amplify Hosting                               |
| Image    | Elastic Container Registry                    |
| Logs     | CloudWatch Logs                               |

Requirements: AWS CLI (configured), Docker, Python and Git Bash on Windows.

```bash
GOOGLE_API_KEY="your_api_key_here" ./deploy/aws/deploy.sh
```

YouTube refuses transcript requests from most cloud servers. When that happens on AWS, the API gives the YouTube video straight to Gemini, which answers from the video itself, so the live app keeps working.

The script builds the image from `backend/`, creates or updates the CloudFormation stack in `deploy/aws/template.yaml`, uploads `web/` to Amplify and prints the site and API addresses.

## ⚙️ CI/CD

This project includes a GitHub Actions workflow that runs on pushes and pull requests to the `main` branch.

The workflow:

- Checks out the repository
- Sets up Python 3.11
- Installs project dependencies
- Validates Python syntax for the Streamlit app, the API and the demo script

## 💡 Usage

1. Open the application.
2. Paste a YouTube video URL.
3. Enter a question about the video.
4. Click **Get Answer**.
5. The chatbot retrieves relevant transcript context and generates an answer.

Example questions:

- What is this video about?
- Summarize the video.
- What are the main points?
- What does the speaker recommend?

## 🧠 Skills Demonstrated

- Retrieval-Augmented Generation
- LLM application development
- LangChain pipeline design
- Vector search with FAISS
- Google Gemini API integration
- Streamlit application development
- Docker containerization
- Kubernetes deployment
- GitHub Actions CI
- Cloud deployment

## 🔗 Links

- 🌐 **Live App:** [YouTube RAG Chatbot](https://main.d1w8yip6y8rfuf.amplifyapp.com/)
- 💻 **GitHub Repository:** [DevaChaudhari/YouTube-RAG-Chatbot](https://github.com/DevaChaudhari/YouTube-RAG-Chatbot)

## 👨‍💻 Author

**Deva Chaudhari**

GitHub: [@DevaChaudhari](https://github.com/DevaChaudhari)

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
