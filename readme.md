# Audio Transcription and Analysis Platform

## Project Overview
This repository contains a full-stack AI application designed to bridge the gap between raw audio data and actionable insights. The system automates the process of transcribing spoken English and utilizes a Large Language Model to perform logical summarization and key point extraction.

## Technical Architecture
The application follows a modular pipeline architecture. 

1. The ear. A local instance of OpenAI Whisper Tiny processes audio files using automatic speech recognition to generate high-accuracy text transcripts.

2. The brain. The resulting text is fed into a LangChain orchestrated pipeline. This data is transmitted to an IBM WatsonX cloud instance running the Meta Llama 3 11B model.

3. The interface. A web-based user interface developed with Gradio allows for seamless file uploads and real-time display of processed results.

## Core Technologies
1. Python
2. PyTorch
3. Hugging Face Transformers
4. OpenAI Whisper
5. Meta Llama 3 via IBM WatsonX
6. LangChain
7. Gradio

## Features
1. Local Audio Processing. Uses chunked audio processing to handle files efficiently without overloading system memory.

2. Contextual Summarization. Implements specialized prompt engineering to ensure the LLM provides structured bullet points rather than generic summaries.

3. Cloud Integration. Demonstrates the ability to securely connect local applications to enterprise-grade cloud AI services.

# Setup Instructions
1. Clone this repository.
2. Create a virtual environment and activate it.
3. Install dependencies using pip install -r requirements.txt.
4. Provide valid IBM WatsonX credentials in the configuration section of the script.
5. Run python3 speech_analyzer.py to launch the local web server.